"""List 1: 11 Horizontal FL index-level data partitioners (PARTITION_LIST / PARTITION_REGISTRY)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from common.dynamic_data.contracts import PartitionFn


def part_balanced_iid(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    del feats, params
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y)).astype(np.int64)
    return {k: s.astype(np.int64) for k, s in enumerate(np.array_split(idx, K))}


def part_inner_dirichlet(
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


def part_classwise_dirichlet(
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


def part_pathological_k2(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    del feats
    rng = np.random.default_rng(seed)
    classes = rng.permutation(np.unique(y))
    C = len(classes)
    # 20% active classes per client: exact k_classes=2 on CIFAR-10 (C=10) and k_classes=20 on CIFAR-100 (C=100)
    default_k = 2 if C <= 10 else max(2, int(round(0.2 * C)))
    k_classes = int(params.get("classes_per_client", default_k))
    stride = 1 if C <= 10 else max(1, C // max(1, K))

    client_classes: dict[int, list[int]] = {k: [] for k in range(K)}
    for k in range(K):
        for j in range(k_classes):
            client_classes[k].append(int(classes[(k * stride + j) % C]))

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


def part_majority_skew(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    """Scenario S3: 70% clients share the exact same 20% classes (2 on CIFAR-10, 20 on CIFAR-100); 30% are balanced."""
    del feats, params
    rng = np.random.default_rng(seed)
    classes = rng.permutation(np.unique(y))
    n_maj_cls = 2 if len(classes) <= 10 else max(2, int(round(0.2 * len(classes))))
    maj_classes = {int(c) for c in classes[:n_maj_cls]}
    n_maj = max(1, int(round(0.7 * K)))
    maj_clients = list(range(n_maj))
    bal_clients = list(range(n_maj, K)) or [K - 1]

    out: dict[int, list[int]] = {k: [] for k in range(K)}
    for c in classes:
        idx_c = rng.permutation(np.where(y == c)[0])
        if int(c) in maj_classes:
            cut = int(0.8 * len(idx_c))
            for k, chunk in zip(maj_clients, np.array_split(idx_c[:cut], len(maj_clients))):
                out[k].extend(chunk.tolist())
            for k, chunk in zip(bal_clients, np.array_split(idx_c[cut:], len(bal_clients))):
                out[k].extend(chunk.tolist())
        else:
            for k, chunk in zip(bal_clients, np.array_split(idx_c, len(bal_clients))):
                out[k].extend(chunk.tolist())
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}


def part_rare_class_isolated(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    """Scenario S4: 20% clients hold exclusive ownership of 20% rare classes (2 on CIFAR-10, 20 on CIFAR-100)."""
    del feats, params
    rng = np.random.default_rng(seed)
    classes = rng.permutation(np.unique(y))
    n_rare_cls = 2 if len(classes) <= 10 else max(2, int(round(0.2 * len(classes))))
    rare_classes = [int(c) for c in classes[:n_rare_cls]]
    common_classes = [int(c) for c in classes[n_rare_cls:]]

    n_rare_clients = max(1, min(2, int(round(0.2 * K))))
    rare_clients = list(range(n_rare_clients))
    common_clients = list(range(n_rare_clients, K)) or [K - 1]

    out: dict[int, list[int]] = {k: [] for k in range(K)}
    for pos, rc in enumerate(rare_classes):
        idx_r = rng.permutation(np.where(y == rc)[0])
        idx_r = idx_r[: max(40, len(idx_r) // 4)]
        owner = rare_clients[pos % len(rare_clients)]
        out[owner].extend(idx_r.tolist())

    for cc in common_classes:
        idx_c = rng.permutation(np.where(y == cc)[0])
        for k, chunk in zip(common_clients, np.array_split(idx_c, len(common_clients))):
            out[k].extend(chunk.tolist())
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}


def part_log_normal_quantity(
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


def part_coupled_qty_label(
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


def part_fds_embedding(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    """Group 04 (FDS): Label-free clustering on image descriptors + Dirichlet split."""
    n_clusters = int(params.get("n_clusters", 6))
    alpha = float(params.get("alpha", 0.2))
    rng = np.random.default_rng(seed)

    if feats is None:
        return part_balanced_iid(y, None, K, seed, params)

    Z = (feats - feats.mean(axis=0, keepdims=True)) / (feats.std(axis=0, keepdims=True) + 1e-8)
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


def part_dirichlet_sinkhorn(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    """Group 10: Optimal-Transport Sinkhorn-Knopp IPF (exact equal client sizes)."""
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


def part_left_tail_overfit(
    y: np.ndarray, feats: Optional[np.ndarray], K: int, seed: int, params: dict[str, Any]
) -> dict[int, np.ndarray]:
    """Scenario M5: 20% clients hold only 40 samples of 1 single class."""
    del feats, params
    n_small = max(1, int(round(0.2 * K)))
    small_clients = set(range(n_small))
    base_parts = part_inner_dirichlet(y, None, K, seed, {"alpha": 0.5})

    out: dict[int, np.ndarray] = {}
    for k, idx in base_parts.items():
        if k in small_clients:
            cls_counts = np.bincount(y[idx])
            dom = int(np.argmax(cls_counts))
            dom_idx = idx[y[idx] == dom]
            out[k] = dom_idx[: min(40, len(dom_idx))].astype(np.int64)
        else:
            out[k] = idx
    return out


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
        hd_k = float(
            np.sqrt(0.5 * np.sum((np.sqrt(np.clip(pk, 0, 1)) - np.sqrt(np.clip(global_p, 0, 1))) ** 2))
        )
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


PARTITION_LIST: list[tuple[str, PartitionFn]] = [
    ("balanced_iid", part_balanced_iid),
    ("inner_dirichlet", part_inner_dirichlet),
    ("classwise_dirichlet", part_classwise_dirichlet),
    ("pathological_k2", part_pathological_k2),
    ("majority_skew", part_majority_skew),
    ("rare_class_isolated", part_rare_class_isolated),
    ("log_normal_quantity", part_log_normal_quantity),
    ("coupled_qty_label", part_coupled_qty_label),
    ("fds_embedding", part_fds_embedding),
    ("dirichlet_sinkhorn", part_dirichlet_sinkhorn),
    ("left_tail_overfit", part_left_tail_overfit),
]
PARTITION_REGISTRY: dict[str, PartitionFn] = dict(PARTITION_LIST)
