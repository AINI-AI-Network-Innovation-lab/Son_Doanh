"""Single-pass GPU/CPU image statistics: Branch 1A (log_n_eff, r_dup) and Branch 1C pixel moments + 20-D descriptor."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from llm_selector.signals.specs import LOG_N_EFF_REF


def compute_image_stats_and_raw20(
    imgs: torch.Tensor,
    exec_device: torch.device,
    chunk_size: int = 1024,
) -> dict[str, object]:
    """Compute 7 image signals in a single pass plus the `[N, 20]` float64 spatial-color-gradient descriptor.

    Returns dict with keys:
      `log_n_eff`, `r_dup`, `mu_luminance`, `sigma_contrast`, `r_clip_sat`,
      `r_hf_noise`, `edge_anisotropy`, `raw20`.
    """
    n_k = int(imgs.shape[0])
    _, c_ch, height, width = imgs.shape
    half_h = max(1, height // 2)
    half_w = max(1, width // 2)
    q_h = max(1, height // 4)
    q_w = max(1, width // 4)

    bit_weights_32 = (1 << torch.arange(32, device=exec_device, dtype=torch.int64)).unsqueeze(0)
    step = n_k if exec_device.type == "cuda" else max(256, int(chunk_size))

    hash_chunks: list[torch.Tensor] = []
    raw20_chunks: list[torch.Tensor] = []
    sum_x = 0.0
    sum_x2 = 0.0
    clip_count = 0
    sum_dx2 = 0.0
    sum_dy2 = 0.0

    for start in range(0, n_k, step):
        end = min(start + step, n_k)
        xb = imgs[start:end].to(device=exec_device, dtype=torch.float32, non_blocking=True)
        b_sz = int(xb.shape[0])

        if height == 32 and width == 32:
            x8 = F.avg_pool2d(xb, kernel_size=4, stride=4)
            tl = x8[:, :, :4, :4].mean(dim=(2, 3))
            tr = x8[:, :, :4, 4:].mean(dim=(2, 3))
            bl = x8[:, :, 4:, :4].mean(dim=(2, 3))
            br = x8[:, :, 4:, 4:].mean(dim=(2, 3))
            ctr = x8[:, :, 2:6, 2:6].mean(dim=(2, 3))
            mean_rgb = (tl + tr + bl + br) * 0.25
        else:
            x8 = F.adaptive_avg_pool2d(xb, (8, 8))
            tl = xb[:, :, :half_h, :half_w].mean(dim=(2, 3))
            tr = xb[:, :, :half_h, half_w:].mean(dim=(2, 3))
            bl = xb[:, :, half_h:, :half_w].mean(dim=(2, 3))
            br = xb[:, :, half_h:, half_w:].mean(dim=(2, 3))
            ctr = xb[:, :, q_h : height - q_h, q_w : width - q_w].mean(dim=(2, 3))
            mean_rgb = xb.mean(dim=(2, 3))

        gray8 = x8.mean(dim=1).reshape(b_sz, 64)
        bits = (gray8 > gray8.mean(dim=1, keepdim=True)).to(torch.int64)
        lo32 = (bits[:, :32] * bit_weights_32).sum(dim=1)
        hi32 = (bits[:, 32:] * bit_weights_32).sum(dim=1)
        hash_chunks.append(torch.bitwise_or(torch.bitwise_left_shift(hi32, 32), lo32))

        ex2_rgb = (xb * xb).mean(dim=(2, 3))
        std_rgb = torch.sqrt(torch.clamp(ex2_rgb - mean_rgb * mean_rgb, min=0.0))

        sum_x += float(mean_rgb.double().sum().item()) * float(height * width)
        sum_x2 += float(ex2_rgb.double().sum().item()) * float(height * width)
        clip_count += int(((xb <= 0.01) | (xb >= 0.99)).sum().item())

        if width > 1:
            dxb = xb[:, :, :, 1:] - xb[:, :, :, :-1]
            dx2_img = (dxb * dxb).mean(dim=(1, 2, 3))
            sum_dx2 += float(dx2_img.double().sum().item())
        else:
            dx2_img = torch.zeros(b_sz, device=exec_device, dtype=torch.float32)

        if height > 1:
            dyb = xb[:, :, 1:, :] - xb[:, :, :-1, :]
            dy2_img = (dyb * dyb).mean(dim=(1, 2, 3))
            sum_dy2 += float(dy2_img.double().sum().item())
        else:
            dy2_img = torch.zeros(b_sz, device=exec_device, dtype=torch.float32)

        rms_dx = torch.sqrt(dx2_img + 1e-8).unsqueeze(1)
        rms_dy = torch.sqrt(dy2_img + 1e-8).unsqueeze(1)
        if c_ch == 1:
            tl, tr, bl, br, ctr, std_rgb = (
                t.expand(-1, 3) for t in (tl, tr, bl, br, ctr, std_rgb)
            )
        elif c_ch != 3:
            tl, tr, bl, br, ctr, std_rgb = (
                t[:, :3] if c_ch > 3 else F.pad(t, (0, 3 - c_ch))
                for t in (tl, tr, bl, br, ctr, std_rgb)
            )

        raw20_b = torch.cat([tl, tr, bl, br, ctr, std_rgb, rms_dx, rms_dy], dim=1).to(
            torch.float64
        )
        raw20_chunks.append(raw20_b)

    all_hashes = torch.cat(hash_chunks, dim=0)
    n_unique = int(torch.unique(all_hashes).numel())
    r_dup = max(0.0, min(1.0, 1.0 - (float(n_unique) / float(n_k))))
    log_n_eff = math.log1p(float(n_unique)) / math.log1p(LOG_N_EFF_REF)

    total_pixels = float(n_k * c_ch * height * width)
    mu_lum = sum_x / total_pixels
    var_x = max(0.0, (sum_x2 / total_pixels) - (mu_lum * mu_lum))
    sigma_con = math.sqrt(var_x)
    r_clip = float(clip_count) / total_pixels

    edx2 = sum_dx2 / float(n_k)
    edy2 = sum_dy2 / float(n_k)
    r_hf = min(0.5 * (edx2 + edy2) / (var_x + 1e-8), 2.0)
    aniso = (edx2 - edy2) / (edx2 + edy2 + 1e-8)

    raw20 = torch.cat(raw20_chunks, dim=0)
    return {
        "log_n_eff": log_n_eff,
        "r_dup": r_dup,
        "mu_luminance": mu_lum,
        "sigma_contrast": sigma_con,
        "r_clip_sat": r_clip,
        "r_hf_noise": r_hf,
        "edge_anisotropy": aniso,
        "raw20": raw20,
    }
