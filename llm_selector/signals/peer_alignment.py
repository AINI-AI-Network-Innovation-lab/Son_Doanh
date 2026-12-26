"""Cross-client peer alignment signals: `label_peer_align` (1B-5) and `feat_mmd_peer` (1C-7)."""

from __future__ import annotations

import numpy as np


def compute_peer_alignment_signals(
    q_sketches: np.ndarray,
    q_sketch_norms: np.ndarray,
    rff_sketches: np.ndarray,
    client_has_data: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-client `label_peer_align` and `feat_mmd_peer` across anonymized peer sketches."""
    k_clients = int(client_has_data.shape[0])
    label_align = np.zeros(k_clients, dtype=np.float64)
    feat_mmd = np.zeros(k_clients, dtype=np.float64)

    if k_clients <= 1:
        return label_align, feat_mmd

    for k in range(k_clients):
        if not client_has_data[k]:
            continue

        if q_sketch_norms[k] < 1e-6:
            label_align[k] = 0.0
        else:
            peer_cos: list[float] = []
            for j in range(k_clients):
                if j == k or not client_has_data[j]:
                    continue
                if q_sketch_norms[j] < 1e-6:
                    peer_cos.append(0.0)
                else:
                    cos_kj = float(
                        np.dot(q_sketches[k], q_sketches[j])
                        / (q_sketch_norms[k] * q_sketch_norms[j])
                    )
                    peer_cos.append(max(-1.0, min(1.0, cos_kj)))
            label_align[k] = float(np.mean(peer_cos)) if peer_cos else 0.0

        peer_mmd = [
            float(np.linalg.norm(rff_sketches[k] - rff_sketches[j]))
            for j in range(k_clients)
            if j != k and client_has_data[j]
        ]
        feat_mmd[k] = float(np.mean(peer_mmd)) if peer_mmd else 0.0

    return label_align, feat_mmd
