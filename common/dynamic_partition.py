"""Per-round dynamic Non-IID data partitioning and transformation for Flower.

Architecture (see docs/dynamic_round_partitioning_plan.md):
1. RAM-resident base CIFAR-10 loader (loaded once into memory as float32 [0, 1] tensors).
2. List 1 — PARTITION_REGISTRY: index-level splitters returning {client_id: np.ndarray}.
3. List 2 — TRANSFORM_REGISTRY: vectorized client-level feature/label transforms returning
   (imgs_0_1_transformed, labels_transformed).
4. Deterministic round synchronization: round_seed = base_seed + server_round * 1009 so
   all clients in round `t` share the exact same (partition_name, transform_name) and
   disjoint index partition, while changing automatically on round `t + 1`.
5. Unified Output Contract: returns (trainloader, valloader, train_labels, round_meta)
   with every batch formatted as {"img": FloatTensor[B, 3, 32, 32], "label": LongTensor[B]}.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

CIFAR10_STD_NORM = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
CIFAR10_STATS_NORM = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))

# Caches: base dataset loaded ONCE; only the latest round's partition indices are cached
_BASE_TRAIN_CACHE: Optional[tuple[torch.Tensor, np.ndarray, np.ndarray]] = None
_BASE_TEST_CACHE: dict[bool, Dataset] = {}
_ROUND_INDEX_CACHE: dict[tuple[int, int, str, int], dict[int, np.ndarray]] = {}

PartitionFn = Callable[
    [np.ndarray, Optional[np.ndarray], int, int, dict[str, Any]],
    dict[int, np.ndarray],
]
TransformFn = Callable[
    [torch.Tensor, np.ndarray, int, int, int],
    tuple[torch.Tensor, np.ndarray],
]


class RoundDynamicDataset(Dataset):
    """Unified TensorDict dataset yielding ``{'img', 'label'}`` after dynamic transforms."""

    def __init__(
        self,
        images_0_1: torch.Tensor,
        labels: np.ndarray,
        norm_mean: tuple[float, float, float],
        norm_std: tuple[float, float, float],
        augment: bool = False,
    ) -> None:
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.augment = augment
        mean = torch.tensor(norm_mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(norm_std, dtype=torch.float32).view(3, 1, 1)
        if augment:
            self.images = images_0_1.clone()
            self.mean = mean
            self.std = std
        else:
            self.images = (images_0_1 - mean) / std
            self.mean = None
            self.std = None

    def __len__(self) -> int:
        return int(self.labels.size(0))

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        img = self.images[idx]
        if self.augment:
            padded = F.pad(img, (4, 4, 4, 4), mode="constant", value=0.0)
            top = int(torch.randint(0, 9, (1,)).item())
            left = int(torch.randint(0, 9, (1,)).item())
            img = padded[:, top : top + 32, left : left + 32]
            if bool(torch.rand(1).item() < 0.5):
                img = torch.flip(img, dims=[2])
            img = (img - self.mean) / self.std
        return {"img": img, "label": self.labels[idx]}


def _default_cache_file() -> Path:
    cache_dir = Path(__file__).resolve().parent.parent / "data"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "cifar10_tensor_cache.pt"


def _hf_to_uint8_nchw(hf_split) -> tuple[torch.Tensor, np.ndarray]:
    """Convert HuggingFace CIFAR-10 split into uint8 [N, 3, 32, 32] and int64 labels."""
    arr = np.stack([np.asarray(img, dtype=np.uint8) for img in hf_split["img"]], axis=0)
    imgs_u8 = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    labels = np.asarray(hf_split["label"], dtype=np.int64)
    return imgs_u8, labels


def _ensure_cifar10_cache() -> dict[str, Any]:
    cache_path = _default_cache_file()
    if cache_path.exists():
        return torch.load(cache_path, weights_only=False)
    ds_train = load_dataset("uoft-cs/cifar10", split="train")
    ds_test = load_dataset("uoft-cs/cifar10", split="test")
    tr_u8, tr_y = _hf_to_uint8_nchw(ds_train)
    te_u8, te_y = _hf_to_uint8_nchw(ds_test)
    payload = {"tr_u8": tr_u8, "tr_y": tr_y, "te_u8": te_u8, "te_y": te_y}
    torch.save(payload, cache_path)
    return payload


def _load_base_cifar10_train() -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Load CIFAR-10 train split into RAM once as (images[50000,3,32,32], labels[50000], feats[50000,12])."""
    global _BASE_TRAIN_CACHE
    if _BASE_TRAIN_CACHE is not None:
        return _BASE_TRAIN_CACHE

    payload = _ensure_cifar10_cache()
    imgs = payload["tr_u8"].float().div_(255.0)
    labels = np.asarray(payload["tr_y"], dtype=np.int64)

    # Lightweight 12-dim color/spatial descriptor per image for label-free FDS clustering
    mean_rgb = imgs.mean(dim=(2, 3))  # [N, 3]
    std_rgb = imgs.std(dim=(2, 3))  # [N, 3]
    top_rgb = imgs[:, :, :16, :].mean(dim=(2, 3))  # [N, 3]
    bot_rgb = imgs[:, :, 16:, :].mean(dim=(2, 3))  # [N, 3]
    feats = torch.cat([mean_rgb, std_rgb, top_rgb, bot_rgb], dim=1).numpy().astype(np.float32)

    _BASE_TRAIN_CACHE = (imgs, labels, feats)
    return _BASE_TRAIN_CACHE


def load_cifar10_test_fast(
    batch_size: int = 128, cifar_stats: bool = False
) -> DataLoader:
    """Fast RAM-cached centralized CIFAR-10 test DataLoader."""
    if cifar_stats not in _BASE_TEST_CACHE:
        payload = _ensure_cifar10_cache()
        imgs = payload["te_u8"].float().div_(255.0)
        labels = np.asarray(payload["te_y"], dtype=np.int64)
        norm_mean, norm_std = CIFAR10_STATS_NORM if cifar_stats else CIFAR10_STD_NORM
        _BASE_TEST_CACHE[cifar_stats] = RoundDynamicDataset(
            imgs, labels, norm_mean, norm_std, augment=False
        )
    return DataLoader(_BASE_TEST_CACHE[cifar_stats], batch_size=batch_size, shuffle=False)


# =============================================================================
# LIST 1: PARTITION_REGISTRY (Index-Level Splitters -> dict[int, np.ndarray])
# =============================================================================


def _part_balanced_iid(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    del feats, params
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y)).astype(np.int64)
    return {k: s.astype(np.int64) for k, s in enumerate(np.array_split(idx, K))}


def _part_inner_dirichlet(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    del feats
    alpha = float(params.get("alpha", 0.3))
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    C = len(classes)
    n = len(y)
    base, rem = divmod(n, K)
    target_sizes = [base + (1 if k < rem else 0) for k in range(K)]

    pools = {int(c): list(rng.permutation(np.where(y == c)[0])) for c in classes}
    q_mat = rng.dirichlet(np.full(C, alpha, dtype=np.float64), size=K)
    out: dict[int, list[int]] = {k: [] for k in range(K)}

    for k in rng.permutation(K):
        need = target_sizes[int(k)]
        probs = q_mat[int(k)].copy()
        while need > 0:
            avail = np.array([len(pools[int(c)]) > 0 for c in classes], dtype=bool)
            if not np.any(avail):
                break
            mp = probs * avail
            mp = avail.astype(np.float64) if mp.sum() <= 0 else mp
            mp /= mp.sum()
            desired = rng.multinomial(need, mp)
            taken = 0
            for ic, c in enumerate(classes):
                t = min(int(desired[ic]), len(pools[int(c)]))
                if t > 0:
                    out[int(k)].extend(pools[int(c)][:t])
                    del pools[int(c)][:t]
                    taken += t
            need -= taken
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}


def _part_classwise_dirichlet(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    del feats
    alpha = float(params.get("alpha", 0.25))
    min_size = int(params.get("min_size", 20))
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    alpha_vec = np.full(K, alpha, dtype=np.float64)

    best: dict[int, np.ndarray] = {}
    best_min = -1
    for _ in range(25):
        buckets: dict[int, list[int]] = {k: [] for k in range(K)}
        for c in classes:
            idx_c = rng.permutation(np.where(y == c)[0])
            counts = rng.multinomial(len(idx_c), rng.dirichlet(alpha_vec))
            cur = 0
            for k, cnt in enumerate(counts):
                if cnt > 0:
                    buckets[k].extend(idx_c[cur : cur + int(cnt)].tolist())
                    cur += int(cnt)
        cand = {k: np.asarray(v, dtype=np.int64) for k, v in buckets.items()}
        cur_min = min(len(v) for v in cand.values())
        if cur_min > best_min:
            best_min = cur_min
            best = cand
        if cur_min >= min_size:
            return cand
    return best


def _part_pathological_k2(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    del feats
    k_classes = int(params.get("classes_per_client", 2))
    rng = np.random.default_rng(seed)
    classes = rng.permutation(np.unique(y))
    C = len(classes)

    # First-deterministic assignment guarantees every class appears across clients
    client_classes: dict[int, list[int]] = {k: [] for k in range(K)}
    for k in range(K):
        for j in range(k_classes):
            client_classes[k].append(int(classes[(k + j) % C]))

    class_owners: dict[int, list[int]] = {int(c): [] for c in classes}
    for k, cls_list in client_classes.items():
        for c in cls_list:
            class_owners[c].append(k)

    out: dict[int, list[int]] = {k: [] for k in range(K)}
    for c in classes:
        owners = class_owners[int(c)]
        if not owners:
            continue
        idx_c = rng.permutation(np.where(y == c)[0])
        for owner, chunk in zip(owners, np.array_split(idx_c, len(owners))):
            out[owner].extend(chunk.tolist())
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}


def _part_majority_skew(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    """Scenario S3: 70% clients share the exact same 2 classes; 30% are balanced."""
    del feats, params
    rng = np.random.default_rng(seed)
    classes = rng.permutation(np.unique(y))
    maj_classes = {int(classes[0]), int(classes[1])}
    n_maj = max(1, int(round(0.7 * K)))
    maj_clients = list(range(n_maj))
    bal_clients = list(range(n_maj, K)) or [K - 1]

    out: dict[int, list[int]] = {k: [] for k in range(K)}
    for c in classes:
        idx_c = rng.permutation(np.where(y == c)[0])
        if int(c) in maj_classes:
            # 80% to majority skewed group, 20% to balanced group
            cut = int(0.8 * len(idx_c))
            for k, chunk in zip(maj_clients, np.array_split(idx_c[:cut], len(maj_clients))):
                out[k].extend(chunk.tolist())
            for k, chunk in zip(bal_clients, np.array_split(idx_c[cut:], len(bal_clients))):
                out[k].extend(chunk.tolist())
        else:
            for k, chunk in zip(bal_clients, np.array_split(idx_c, len(bal_clients))):
                out[k].extend(chunk.tolist())
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}


def _part_rare_class_isolated(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    """Scenario S4: 20% clients hold exclusive ownership of 2 rare classes (R_rare_max = 1)."""
    del feats, params
    rng = np.random.default_rng(seed)
    classes = rng.permutation(np.unique(y))
    rare_classes = [int(classes[0]), int(classes[1])]
    common_classes = [int(c) for c in classes[2:]]

    n_rare_clients = max(1, min(2, int(round(0.2 * K))))
    rare_clients = list(range(n_rare_clients))
    common_clients = list(range(n_rare_clients, K)) or [K - 1]

    out: dict[int, list[int]] = {k: [] for k in range(K)}
    for pos, rc in enumerate(rare_classes):
        idx_r = rng.permutation(np.where(y == rc)[0])
        # Keep 25% of rare class to make it truly rare and isolated
        idx_r = idx_r[: max(40, len(idx_r) // 4)]
        owner = rare_clients[pos % len(rare_clients)]
        out[owner].extend(idx_r.tolist())

    for cc in common_classes:
        idx_c = rng.permutation(np.where(y == cc)[0])
        for k, chunk in zip(common_clients, np.array_split(idx_c, len(common_clients))):
            out[k].extend(chunk.tolist())
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}


def _part_log_normal_quantity(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    del feats
    sigma = float(params.get("sigma", 0.85))
    min_samples = int(params.get("min_size", 50))
    rng = np.random.default_rng(seed)
    n = len(y)
    raw = rng.lognormal(0.0, sigma, size=K)
    probs = raw / raw.sum()

    rem_n = n - K * min_samples
    extra = np.floor(probs * rem_n).astype(np.int64)
    shortfall = int(rem_n - extra.sum())
    if shortfall > 0:
        extra[np.argsort(probs * rem_n - extra)[::-1][:shortfall]] += 1
    sizes = extra + min_samples

    idx = rng.permutation(n).astype(np.int64)
    out: dict[int, np.ndarray] = {}
    cur = 0
    for k, sz in enumerate(sizes):
        out[k] = idx[cur : cur + int(sz)]
        cur += int(sz)
    return out


def _part_coupled_qty_label(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    """Scenario S5: Power-law sizes where largest clients have the strongest label skew."""
    del feats, params
    rng = np.random.default_rng(seed)
    n = len(y)
    classes = np.unique(y)
    C = len(classes)

    raw_sz = np.arange(1, K + 1, dtype=np.float64) ** -0.9
    probs_sz = raw_sz / raw_sz.sum()
    min_sz = 100
    rem = n - K * min_sz
    extra = np.floor(probs_sz * rem).astype(np.int64)
    extra[0] += rem - int(extra.sum())
    target_sizes = extra + min_sz

    pools = {int(c): list(rng.permutation(np.where(y == c)[0])) for c in classes}
    out: dict[int, list[int]] = {k: [] for k in range(K)}

    # Largest client (k=0) gets smallest alpha (0.08); smallest client gets large alpha (2.0)
    alphas = np.geomspace(0.08, 2.0, K)
    for k in range(K):
        need = int(target_sizes[k])
        q = rng.dirichlet(np.full(C, float(alphas[k]), dtype=np.float64))
        while need > 0:
            avail = np.array([len(pools[int(c)]) > 0 for c in classes], dtype=bool)
            if not np.any(avail):
                break
            mp = q * avail
            mp = avail.astype(np.float64) if mp.sum() <= 0 else mp
            mp /= mp.sum()
            desired = rng.multinomial(need, mp)
            taken = 0
            for ic, c in enumerate(classes):
                t = min(int(desired[ic]), len(pools[int(c)]))
                if t > 0:
                    out[k].extend(pools[int(c)][:t])
                    del pools[int(c)][:t]
                    taken += t
            need -= taken
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}


def _part_fds_embedding(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    """Group 04 (FDS): Label-free clustering on image descriptors + Dirichlet split."""
    n_clusters = int(params.get("n_clusters", 6))
    alpha = float(params.get("alpha", 0.2))
    rng = np.random.default_rng(seed)

    if feats is None:
        return _part_balanced_iid(y, None, K, seed, params)

    Z = (feats - feats.mean(axis=0, keepdims=True)) / (feats.std(axis=0, keepdims=True) + 1e-8)
    # Fast mini-batch style K-Means on 12-dim descriptors (runs in ~15ms for 50k samples)
    centers = Z[rng.choice(len(Z), size=n_clusters, replace=False)].copy()
    sub = Z[rng.choice(len(Z), size=min(8000, len(Z)), replace=False)]
    for _ in range(15):
        dists = ((sub[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        lbls = np.argmin(dists, axis=1)
        for g in range(n_clusters):
            mask = lbls == g
            if np.any(mask):
                centers[g] = sub[mask].mean(axis=0)
    full_dists = ((Z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    cluster_ids = np.argmin(full_dists, axis=1)

    buckets: dict[int, list[int]] = {k: [] for k in range(K)}
    alpha_vec = np.full(K, alpha, dtype=np.float64)
    for g in range(n_clusters):
        idx_g = rng.permutation(np.where(cluster_ids == g)[0])
        if len(idx_g) == 0:
            continue
        counts = rng.multinomial(len(idx_g), rng.dirichlet(alpha_vec))
        cur = 0
        for k, cnt in enumerate(counts):
            if cnt > 0:
                buckets[k].extend(idx_g[cur : cur + int(cnt)].tolist())
                cur += int(cnt)
    return {k: np.asarray(v, dtype=np.int64) for k, v in buckets.items()}


def _part_dirichlet_sinkhorn(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    """Group 10: Optimal-Transport Sinkhorn-Knopp IPF (exact equal client sizes, zero order bias)."""
    del feats
    alpha = float(params.get("alpha", 0.2))
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    C = len(classes)
    n = len(y)

    pools = {int(c): rng.permutation(np.where(y == c)[0]) for c in classes}
    row_t = np.array([len(pools[int(c)]) for c in classes], dtype=np.int64)
    base, rem = divmod(n, K)
    col_t = np.array([base + (1 if k < rem else 0) for k in range(K)], dtype=np.int64)

    M = np.zeros((C, K), dtype=np.float64)
    for r in range(C):
        M[r] = rng.dirichlet(np.full(K, alpha)) * row_t[r]
    M = np.maximum(M, 1e-12)

    for _ in range(35):
        M *= (row_t / M.sum(axis=1))[:, None]
        M *= (col_t / M.sum(axis=0))[None, :]

    M_int = np.floor(M).astype(np.int64)
    r_def = row_t - M_int.sum(axis=1)
    c_def = col_t - M_int.sum(axis=0)
    for flat in np.argsort(M - M_int, axis=None)[::-1]:
        r, c = divmod(int(flat), K)
        if r_def[r] > 0 and c_def[c] > 0:
            M_int[r, c] += 1
            r_def[r] -= 1
            c_def[c] -= 1
    while r_def.sum() > 0:
        r = int(np.argmax(r_def))
        c = int(np.argmax(c_def))
        M_int[r, c] += 1
        r_def[r] -= 1
        c_def[c] -= 1

    out: dict[int, list[int]] = {k: [] for k in range(K)}
    for r, cls in enumerate(classes):
        pool = pools[int(cls)]
        cur = 0
        for k in range(K):
            cnt = int(M_int[r, k])
            if cnt > 0:
                out[k].extend(pool[cur : cur + cnt].tolist())
                cur += cnt
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}


def _part_left_tail_overfit(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    """Scenario M5: 20% clients hold only 40 samples of 1 single class (left-tail overfit)."""
    del feats, params
    rng = np.random.default_rng(seed)
    n_small = max(1, int(round(0.2 * K)))
    small_clients = set(range(n_small))
    base_parts = _part_inner_dirichlet(y, None, K, seed, {"alpha": 0.5})

    out: dict[int, np.ndarray] = {}
    for k, idx in base_parts.items():
        if k in small_clients:
            # Keep only 40 samples of the client's dominant class
            cls_counts = np.bincount(y[idx])
            dom = int(np.argmax(cls_counts))
            dom_idx = idx[y[idx] == dom]
            out[k] = dom_idx[: min(40, len(dom_idx))].astype(np.int64)
        else:
            out[k] = idx
    return out


PARTITION_REGISTRY: dict[str, PartitionFn] = {
    "balanced_iid": _part_balanced_iid,
    "inner_dirichlet": _part_inner_dirichlet,
    "classwise_dirichlet": _part_classwise_dirichlet,
    "pathological_k2": _part_pathological_k2,
    "majority_skew": _part_majority_skew,
    "rare_class_isolated": _part_rare_class_isolated,
    "log_normal_quantity": _part_log_normal_quantity,
    "coupled_qty_label": _part_coupled_qty_label,
    "fds_embedding": _part_fds_embedding,
    "dirichlet_sinkhorn": _part_dirichlet_sinkhorn,
    "left_tail_overfit": _part_left_tail_overfit,
}


# =============================================================================
# LIST 2: TRANSFORM_REGISTRY (Vectorized Client-Level Feature & Label Transforms)
# =============================================================================


def _tf_identity(
    imgs: torch.Tensor, labels: np.ndarray, cid: int, K: int, seed: int
) -> tuple[torch.Tensor, np.ndarray]:
    del cid, K, seed
    return imgs, labels


def _tf_gaussian_noise_graded(
    imgs: torch.Tensor, labels: np.ndarray, cid: int, K: int, seed: int
) -> tuple[torch.Tensor, np.ndarray]:
    sigma = 0.16 * ((cid + 1) / max(1, K))
    gen = torch.Generator().manual_seed(seed + cid * 37)
    noise = torch.randn(imgs.shape, generator=gen, dtype=imgs.dtype) * sigma
    return torch.clamp(imgs + noise, 0.0, 1.0), labels


def _tf_rotation_clusters(
    imgs: torch.Tensor, labels: np.ndarray, cid: int, K: int, seed: int
) -> tuple[torch.Tensor, np.ndarray]:
    del K, seed
    rot_k = cid % 4
    if rot_k == 0:
        return imgs, labels
    return torch.rot90(imgs, k=rot_k, dims=[2, 3]).contiguous(), labels


def _tf_brightness_contrast_shift(
    imgs: torch.Tensor, labels: np.ndarray, cid: int, K: int, seed: int
) -> tuple[torch.Tensor, np.ndarray]:
    del seed
    # Deterministic per-client domain brightness & contrast shift
    frac = (cid / max(1, K - 1)) - 0.5  # in [-0.5, +0.5]
    contrast = 1.0 + 0.5 * frac  # [0.75, 1.25]
    brightness = 0.25 * frac  # [-0.125, +0.125]
    shifted = (imgs - 0.5) * contrast + 0.5 + brightness
    return torch.clamp(shifted, 0.0, 1.0), labels


def _tf_cluster_label_swapping(
    imgs: torch.Tensor, labels: np.ndarray, cid: int, K: int, seed: int
) -> tuple[torch.Tensor, np.ndarray]:
    del K, seed
    # 30% of clients (cluster 1) swap 2 pairs of classes -> Concept Shift (M3)
    if cid % 3 != 2:
        return imgs, labels
    mod = labels.copy()
    swap_pairs = [(0, 1), (2, 3)]
    for a, b in swap_pairs:
        mask_a = labels == a
        mask_b = labels == b
        mod[mask_a] = b
        mod[mask_b] = a
    return imgs, mod


def _tf_heterogeneous_label_noise(
    imgs: torch.Tensor, labels: np.ndarray, cid: int, K: int, seed: int
) -> tuple[torch.Tensor, np.ndarray]:
    # 40% of clients receive 30% random label flips (FedNoisy / S7)
    if cid >= max(1, int(round(0.4 * K))):
        return imgs, labels
    rng = np.random.default_rng(seed + cid * 53)
    mod = labels.copy()
    n_flip = int(round(0.30 * len(mod)))
    if n_flip > 0:
        flip_idx = rng.choice(len(mod), size=n_flip, replace=False)
        for i in flip_idx:
            old = int(mod[i])
            new = int(rng.integers(0, 9))
            mod[i] = new if new < old else new + 1
    return imgs, mod


TRANSFORM_REGISTRY: dict[str, TransformFn] = {
    "identity": _tf_identity,
    "gaussian_noise_graded": _tf_gaussian_noise_graded,
    "rotation_clusters": _tf_rotation_clusters,
    "brightness_contrast_shift": _tf_brightness_contrast_shift,
    "cluster_label_swapping": _tf_cluster_label_swapping,
    "heterogeneous_label_noise": _tf_heterogeneous_label_noise,
}


# =============================================================================
# DETERMINISTIC PER-ROUND STRATEGY SELECTION & UNIFIED LOADER
# =============================================================================


def select_round_strategy(
    server_round: int,
    base_seed: int = 42,
    schedule_mode: str = "random",
    partition_pool: Optional[list[str]] = None,
    transform_pool: Optional[list[str]] = None,
) -> tuple[str, str, int]:
    """Deterministically pick (partition_name, transform_name, round_seed) for `server_round`.

    Every client calling this function with the same (server_round, base_seed) gets the
    EXACT same pair and seed -> 100% synchronized partitioning within round `t`.
    """
    p_list = partition_pool or list(PARTITION_REGISTRY.keys())
    t_list = transform_pool or list(TRANSFORM_REGISTRY.keys())
    round_seed = int(base_seed + server_round * 1009)
    rng = np.random.default_rng(round_seed)

    if schedule_mode == "cyclic":
        p_name = p_list[(server_round - 1) % len(p_list)]
        t_name = t_list[(server_round - 1) % len(t_list)]
    elif schedule_mode == "phased":
        if server_round <= 3:
            p_name, t_name = "balanced_iid", "identity"
        elif server_round <= 6:
            p_name, t_name = "inner_dirichlet", "brightness_contrast_shift"
        else:
            p_name, t_name = "classwise_dirichlet", "heterogeneous_label_noise"
    else:  # "random" (default)
        p_name = str(p_list[int(rng.integers(0, len(p_list)))])
        t_name = str(t_list[int(rng.integers(0, len(t_list)))])
        # Compatibility guard: keep left_tail_overfit clean so M5 stays diagnostic
        if p_name == "left_tail_overfit" and t_name in (
            "cluster_label_swapping",
            "heterogeneous_label_noise",
        ):
            t_name = "identity"

    return p_name, t_name, round_seed


def load_dynamic_cifar10_partition(
    partition_id: int,
    num_partitions: int,
    batch_size: int,
    server_round: int = 1,
    base_seed: int = 42,
    schedule_mode: str = "random",
    alpha: float = 0.3,
    test_size: float = 0.2,
    augment: bool = False,
    cifar_stats: bool = False,
    partition_name_override: Optional[str] = None,
    transform_name_override: Optional[str] = None,
) -> tuple[DataLoader, DataLoader, list[int], dict[str, Any]]:
    """Unified per-round dynamic CIFAR-10 loader compatible with all Flower ClientApps.

    Returns:
        trainloader, valloader, train_labels (post-transform), round_meta
    """
    imgs_all, y_all, feats_all = _load_base_cifar10_train()

    p_name, t_name, round_seed = select_round_strategy(
        server_round=server_round,
        base_seed=base_seed,
        schedule_mode=schedule_mode,
    )
    if partition_name_override is not None:
        p_name = partition_name_override
    if transform_name_override is not None:
        t_name = transform_name_override

    cache_key = (server_round, num_partitions, p_name, round_seed)
    if cache_key not in _ROUND_INDEX_CACHE:
        # Keep only the latest round in cache to prevent RAM growth across 100 rounds
        _ROUND_INDEX_CACHE.clear()
        part_fn = PARTITION_REGISTRY[p_name]
        _ROUND_INDEX_CACHE[cache_key] = part_fn(
            y_all, feats_all, num_partitions, round_seed, {"alpha": alpha}
        )

    client_indices = _ROUND_INDEX_CACHE[cache_key][partition_id]
    rng_split = np.random.default_rng(round_seed + partition_id * 17)
    perm_idx = rng_split.permutation(client_indices)

    n_val = max(1, int(round(len(perm_idx) * test_size)))
    if len(perm_idx) - n_val < 2:
        n_val = max(0, len(perm_idx) - 2)
    val_idx = perm_idx[:n_val]
    tr_idx = perm_idx[n_val:]

    # Apply client-level transform from List 2 on [0, 1] float tensors
    tf_fn = TRANSFORM_REGISTRY[t_name]
    tr_imgs, tr_lbls = tf_fn(
        imgs_all[tr_idx].clone(), y_all[tr_idx].copy(), partition_id, num_partitions, round_seed
    )
    val_imgs, val_lbls = tf_fn(
        imgs_all[val_idx].clone(), y_all[val_idx].copy(), partition_id, num_partitions, round_seed
    )

    use_stats = cifar_stats or augment
    norm_mean, norm_std = CIFAR10_STATS_NORM if use_stats else CIFAR10_STD_NORM
    train_ds = RoundDynamicDataset(tr_imgs, tr_lbls, norm_mean, norm_std, augment=augment)
    val_ds = RoundDynamicDataset(val_imgs, val_lbls, norm_mean, norm_std, augment=False)

    trainloader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    valloader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    round_meta = {
        "server_round": int(server_round),
        "partition_name": p_name,
        "transform_name": t_name,
        "round_seed": int(round_seed),
        "num_examples": int(len(train_ds)),
    }
    return trainloader, valloader, tr_lbls.tolist(), round_meta


def compute_partition_stats(count_mat: np.ndarray) -> dict[str, float]:
    """Compute Label HD, Quantity CV, mean normalized Entropy, and min/max client sizes."""
    sizes = count_mat.sum(axis=1).astype(np.float64)
    total = float(sizes.sum())
    global_p = count_mat.sum(axis=0).astype(np.float64) / max(1.0, total)
    num_classes = count_mat.shape[1]

    hds, ents = [], []
    for k in range(count_mat.shape[0]):
        if sizes[k] <= 0:
            continue
        pk = count_mat[k] / sizes[k]
        hd_k = float(np.sqrt(0.5 * np.sum((np.sqrt(np.clip(pk, 0, 1)) - np.sqrt(np.clip(global_p, 0, 1))) ** 2)))
        hds.append((sizes[k] / total) * hd_k)
        nz = pk[pk > 0]
        ents.append(float(-np.sum(nz * np.log(nz)) / np.log(num_classes)))

    return {
        "hd": float(np.sum(hds)),
        "cv": float(np.std(sizes) / (np.mean(sizes) + 1e-12)),
        "h_norm": float(np.mean(ents)) if ents else 0.0,
        "min_size": int(sizes.min()),
        "max_size": int(sizes.max()),
    }
