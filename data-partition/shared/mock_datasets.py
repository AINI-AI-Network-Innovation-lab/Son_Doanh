"""Lightweight CPU-friendly mock dataset generators for all 12 FL Non-IID demos."""

from __future__ import annotations

from typing import Dict, List, Tuple

import networkx as nx
import numpy as np


def make_classification_dataset(
    n_samples: int = 2000,
    n_features: int = 16,
    n_classes: int = 10,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate balanced synthetic classification dataset (X, y)."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 2.5, size=(n_classes, n_features))
    per_class = n_samples // n_classes
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    for c in range(n_classes):
        count = per_class + (1 if c < (n_samples % n_classes) else 0)
        xs.append(centers[c] + rng.normal(0.0, 1.0, size=(count, n_features)))
        ys.append(np.full(count, c, dtype=np.int64))
    X = np.vstack(xs).astype(np.float32)
    y = np.concatenate(ys)
    # Intentionally sorted by class so IID partitioners MUST shuffle properly!
    return X, y


def make_image_embedding_dataset(
    n_samples: int = 1500,
    n_classes: int = 10,
    n_domains: int = 5,
    emb_dim: int = 32,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate pretrained-like embeddings with distinct latent visual domains.

    Returns:
        embeddings: shape (n_samples, emb_dim)
        y: class labels in [0, n_classes)
        domain_ids: ground-truth latent domain IDs in [0, n_domains)
    """
    rng = np.random.default_rng(seed)
    domain_centers = rng.normal(0.0, 4.0, size=(n_domains, emb_dim // 2))
    class_centers = rng.normal(0.0, 2.0, size=(n_classes, emb_dim - emb_dim // 2))

    y = rng.integers(0, n_classes, size=n_samples, dtype=np.int64)
    domain_ids = rng.integers(0, n_domains, size=n_samples, dtype=np.int64)

    dom_part = domain_centers[domain_ids] + rng.normal(0.0, 0.7, size=(n_samples, emb_dim // 2))
    cls_part = class_centers[y] + rng.normal(0.0, 0.7, size=(n_samples, emb_dim - emb_dim // 2))
    embeddings = np.hstack([dom_part, cls_part]).astype(np.float32)
    return embeddings, y, domain_ids


def make_tabular_vfl_dataset(
    n_samples: int = 1500,
    n_features: int = 20,
    n_informative: int = 8,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Generate tabular dataset with heterogeneous feature importance for Vertical FL."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n_samples, n_features)).astype(np.float32)
    weights = np.zeros(n_features, dtype=np.float64)
    weights[:n_informative] = np.linspace(3.0, 0.6, n_informative)
    logits = X @ weights + rng.normal(0.0, 0.5, size=n_samples)
    y = (logits > np.median(logits)).astype(np.int64)
    feature_names = [f"feat_{i:02d}" for i in range(n_features)]
    return X, y, feature_names


def make_entity_keyed_dataset(
    n_entities: int = 10,
    n_classes: int = 6,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic hospital/user-keyed dataset with organic size & label skew.

    Returns:
        X: features (N, 12)
        y: labels (N,)
        entity_ids: natural hospital/user IDs (N,)
        covariate: continuous metadata (e.g. tumor volume) for FeTS++-style sub-splitting
    """
    rng = np.random.default_rng(seed)
    # Power-law-like hospital sizes (largest entity dominates, like FLamby)
    raw_sizes = np.round(350 * (np.arange(1, n_entities + 1) ** -0.85)).astype(int)
    raw_sizes = np.maximum(raw_sizes, 30)

    xs, ys, eids, covs = [], [], [], []
    for eid, size in enumerate(raw_sizes):
        probs = rng.dirichlet(np.full(n_classes, 0.5))
        y_e = rng.choice(n_classes, size=size, p=probs).astype(np.int64)
        shift = rng.normal(0.0, 1.2, size=(1, 12))
        x_e = rng.normal(0.0, 1.0, size=(size, 12)) + shift
        cov_e = rng.lognormal(mean=1.5 + 0.1 * eid, sigma=0.4, size=size)
        xs.append(x_e.astype(np.float32))
        ys.append(y_e)
        eids.append(np.full(size, eid, dtype=np.int64))
        covs.append(cov_e.astype(np.float32))

    return np.vstack(xs), np.concatenate(ys), np.concatenate(eids), np.concatenate(covs)


def make_community_graph_dataset(
    n_communities: int = 6,
    nodes_per_comm: int = 50,
    n_classes: int = 6,
    seed: int = 42,
) -> Tuple[nx.Graph, np.ndarray, np.ndarray]:
    """Generate a community-structured graph (SBM) with node features and labels."""
    rng = np.random.default_rng(seed)
    sizes = [nodes_per_comm] * n_communities
    p_in = 0.22
    p_out = 0.015
    probs = np.full((n_communities, n_communities), p_out)
    np.fill_diagonal(probs, p_in)

    G = nx.stochastic_block_model(sizes, probs, seed=seed)
    n_nodes = G.number_of_nodes()
    y = np.zeros(n_nodes, dtype=np.int64)
    X = np.zeros((n_nodes, 8), dtype=np.float32)

    for comm_id in range(n_communities):
        start = comm_id * nodes_per_comm
        end = start + nodes_per_comm
        dominant_class = comm_id % n_classes
        # 80% dominant class, 20% random other classes (high homophily)
        for u in range(start, end):
            if rng.random() < 0.8:
                y[u] = dominant_class
            else:
                y[u] = int(rng.integers(0, n_classes))
            X[u] = rng.normal(loc=float(y[u]), scale=0.8, size=8)

    return G, X, y
