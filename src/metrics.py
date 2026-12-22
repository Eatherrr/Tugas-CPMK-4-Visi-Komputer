"""Modul evaluasi kuantitatif untuk Track M (Matting & Compositing).

Metrik wajib sesuai panduan tugas:
1. SAD dan MSE alpha matte pada wilayah unknown (trimap == 128)
2. PSNR, SSIM, dan LPIPS citra komposit terhadap foto acuan
3. Selisih statistik warna Lab FG vs BG sebelum dan sesudah harmonization
"""

from __future__ import annotations

import platform
from typing import Any

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.harmonization import compute_lab_stats

_LPIPS_MODEL = None
_LPIPS_AVAILABLE: bool | None = None


def _get_lpips_model():
    global _LPIPS_MODEL, _LPIPS_AVAILABLE
    if _LPIPS_AVAILABLE is False:
        return None
    if _LPIPS_MODEL is not None:
        return _LPIPS_MODEL
    try:
        import lpips  # type: ignore
        import torch  # type: ignore

        _LPIPS_MODEL = lpips.LPIPS(net="alex")
        _LPIPS_MODEL.eval()
        _LPIPS_AVAILABLE = True
        return _LPIPS_MODEL
    except Exception:
        _LPIPS_AVAILABLE = False
        return None


def compute_matte_metrics(
    pred_alpha: np.ndarray,
    gt_alpha: np.ndarray,
    trimap: np.ndarray | None = None,
) -> dict[str, float]:
    """Menghitung SAD (skala per 1000 piksel) dan MSE pada wilayah unknown.

    Jika trimap tidak diberikan, evaluasi dilakukan pada seluruh piksel crop.
    """
    pred = pred_alpha.astype(np.float64)
    if pred.max() > 1.0:
        pred = pred / 255.0

    gt = gt_alpha.astype(np.float64)
    if gt.max() > 1.0:
        gt = gt / 255.0

    if trimap is not None:
        tri = trimap.astype(np.float64)
        if tri.max() > 1.0:
            tri = tri / 255.0
        unknown = (tri > 0.1) & (tri < 0.9)
    else:
        unknown = np.ones_like(gt, dtype=bool)

    n_unknown = int(np.sum(unknown))
    if n_unknown == 0:
        return {"sad": 0.0, "mse": 0.0, "unknown_pixels": 0}

    diff = pred[unknown] - gt[unknown]
    sad = float(np.sum(np.abs(diff)) / 1000.0)
    mse = float(np.mean(diff ** 2))
    return {"sad": sad, "mse": mse, "unknown_pixels": n_unknown}


def compute_composite_metrics(
    comp_rgb: np.ndarray,
    ref_rgb: np.ndarray,
) -> dict[str, float]:
    """Menghitung PSNR, SSIM, dan LPIPS antara citra komposit dan foto acuan."""
    if comp_rgb.shape != ref_rgb.shape:
        import cv2

        ref_rgb = cv2.resize(ref_rgb, (comp_rgb.shape[1], comp_rgb.shape[0]), interpolation=cv2.INTER_AREA)

    comp_u8 = comp_rgb.astype(np.uint8) if comp_rgb.max() > 1.0 else (comp_rgb * 255.0).astype(np.uint8)
    ref_u8 = ref_rgb.astype(np.uint8) if ref_rgb.max() > 1.0 else (ref_rgb * 255.0).astype(np.uint8)

    psnr = float(peak_signal_noise_ratio(ref_u8, comp_u8, data_range=255))
    ssim = float(structural_similarity(ref_u8, comp_u8, channel_axis=2, data_range=255))

    lpips_val = float("nan")
    model = _get_lpips_model()
    if model is not None:
        import torch  # type: ignore

        t_comp = torch.from_numpy(comp_u8).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
        t_ref = torch.from_numpy(ref_u8).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
        with torch.no_grad():
            lpips_val = float(model(t_comp, t_ref).item())

    return {"psnr": psnr, "ssim": ssim, "lpips": lpips_val}


def compute_lab_diff(
    fg_rgb: np.ndarray,
    bg_rgb: np.ndarray,
    alpha_canvas: np.ndarray,
) -> dict[str, float]:
    """Menghitung selisih statistik warna Lab (mean dan std) antara FG dan BG."""
    fg_mask = alpha_canvas > 0.5
    bg_mask = ~fg_mask

    mu_fg, std_fg = compute_lab_stats(fg_rgb, fg_mask)
    mu_bg, std_bg = compute_lab_stats(bg_rgb, bg_mask)

    d_mean = np.abs(mu_fg - mu_bg)
    d_std = np.abs(std_fg - std_bg)
    delta_e_mean = float(np.linalg.norm(mu_fg - mu_bg))

    return {
        "diff_mean_L": float(d_mean[0]),
        "diff_mean_a": float(d_mean[1]),
        "diff_mean_b": float(d_mean[2]),
        "diff_std_L": float(d_std[0]),
        "diff_std_a": float(d_std[1]),
        "diff_std_b": float(d_std[2]),
        "delta_e_mean": delta_e_mean,
    }


def get_device_info() -> dict[str, Any]:
    """Mengambil informasi perangkat lunak dan keras yang menjalankan eksperimen."""
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "processor": platform.processor() or "unknown",
        "python": platform.python_version(),
        "lpips_available": _get_lpips_model() is not None,
    }
    return info
