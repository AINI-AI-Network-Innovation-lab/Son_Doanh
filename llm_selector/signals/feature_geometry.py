"""Branch 1C Geometry: Vendi diversity (1C-6) and 32-D DP-RFF kernel mean sketch for feat_mmd_peer (1C-7)."""

from __future__ import annotations

import math

import numpy as np
import torch

from llm_selector.signals.specs import (
    PUBLIC_20D_OFFSET_TUPLE,
    PUBLIC_20D_SCALE_TUPLE,
    PUBLIC_RFF_HALF_DIM,
    PUBLIC_RFF_SEED,
    PUBLIC_RFF_SIGMA,
)

_RFF_OMEGA_CACHE: dict[tuple[int, int, float, int], np.ndarray] = {}


def get_public_rff_omega(
    in_dim: int = 20,
    half_dim: int = PUBLIC_RFF_HALF_DIM,
    sigma: float = PUBLIC_RFF_SIGMA,
    public_seed: int = PUBLIC_RFF_SEED,
) -> np.ndarray:
    """Return cached public Gaussian RFF projection matrix `Omega in R^{in_dim x half_dim}`."""
    key = (int(in_dim), int(half_dim), float(sigma), int(public_seed))
    cached = _RFF_OMEGA_CACHE.get(key)
    if cached is not None:
        return cached
    rng = np.random.default_rng(int(public_seed))
    omega = rng.normal(0.0, float(sigma), size=(int(in_dim), int(half_dim))).astype(np.float64)
    _RFF_OMEGA_CACHE[key] = omega
    return omega


def compute_vendi_and_rff_sketch(
    raw20: torch.Tensor,
    omega_t: torch.Tensor,
    offset_t: torch.Tensor,
    scale_t: torch.Tensor,
) -> dict[str, object]:
    """Compute normalized Vendi diversity and 32-D unit-norm DP-RFF sketch from `[N, 20]` descriptors."""
    n_k = int(raw20.shape[0])
    phi = (raw20 - offset_t) * scale_t
    phi_unit = phi / (torch.norm(phi, dim=1, keepdim=True) + 1e-8)

    cov20 = (phi_unit.T @ phi_unit) / float(n_k)
    eigvals = torch.clamp(torch.linalg.eigvalsh(cov20), min=1e-12)
    eigvals = eigvals / eigvals.sum()
    vendi_div = float((-torch.sum(eigvals * torch.log(eigvals)) / math.log(20.0)).item())
    vendi_div = max(0.0, min(1.0, vendi_div))

    rff_norm_factor = 1.0 / math.sqrt(float(omega_t.shape[1]))
    proj = phi @ omega_t
    z_rff = torch.cat([torch.cos(proj), torch.sin(proj)], dim=1) * rff_norm_factor
    rff_sketch = z_rff.mean(dim=0).detach().cpu().numpy()

    return {
        "vendi_diversity": vendi_div,
        "rff_sketch": rff_sketch,
    }


def make_20d_scaling_tensors(exec_device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build float64 public offset and scale tensors for 20-D descriptor standardization."""
    offset_t = torch.tensor(
        PUBLIC_20D_OFFSET_TUPLE, dtype=torch.float64, device=exec_device
    ).unsqueeze(0)
    scale_t = torch.tensor(
        PUBLIC_20D_SCALE_TUPLE, dtype=torch.float64, device=exec_device
    ).unsqueeze(0)
    return offset_t, scale_t
