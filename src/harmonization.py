"""Modul color harmonization menggunakan pencocokan mean dan deviasi standar di ruang CIE Lab.

Mengikuti prinsip Reinhard et al. (2001):
    Lab_out = ((Lab_fg - mu_fg) / (std_fg + eps)) * std_bg + mu_bg
diterapkan hanya pada piksel foreground (berdasarkan alpha matte), dengan parameter
strength [0, 1] untuk mengontrol seberapa kuat penyesuaian warna diterapkan.
"""

from __future__ import annotations

import cv2
import numpy as np


def _to_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img.copy()
    if img.max() <= 1.0:
        return np.clip(img * 255.0, 0, 255).astype(np.uint8)
    return np.clip(img, 0, 255).astype(np.uint8)


def compute_lab_stats(
    img_rgb: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Menghitung mean dan deviasi standar per kanal (L, a, b) pada ruang CIE Lab."""
    img_u8 = _to_uint8(img_rgb)
    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB).astype(np.float64)

    if mask is not None:
        valid = mask > 0.5
        if np.any(valid):
            pixels = lab[valid]
        else:
            pixels = lab.reshape(-1, 3)
    else:
        pixels = lab.reshape(-1, 3)

    mean = np.mean(pixels, axis=0)
    std = np.std(pixels, axis=0)
    return mean, std


def harmonize_lab_mean_std(
    fg_canvas: np.ndarray,
    bg_rgb: np.ndarray,
    alpha_canvas: np.ndarray,
    strength: float = 1.0,
    local_bg_margin: int = 0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Menyesuaikan warna foreground agar mean dan std per kanal Lab cocok dengan background.

    Args:
        fg_canvas: Citra foreground pada kanvas (H, W, 3).
        bg_rgb: Citra background (H, W, 3).
        alpha_canvas: Alpha matte pada kanvas (H, W) di [0, 1].
        strength: Bobot pencampuran hasil harmonization dengan foreground asli [0.0, 1.0].
        local_bg_margin: Jika > 0, statistik BG dihitung dari area sekitar objek (margin piksel)
                         di luar mask FG. Jika 0, statistik BG dihitung dari seluruh BG.
        eps: Konstanta kecil agar tidak membagi dengan nol.

    Returns:
        Citra foreground terharmonisasi dalam format uint8 RGB.
    """
    fg_u8 = _to_uint8(fg_canvas)
    bg_u8 = _to_uint8(bg_rgb)

    fg_mask = alpha_canvas > 0.5
    if not np.any(fg_mask):
        return fg_u8

    if local_bg_margin > 0:
        ys, xs = np.nonzero(fg_mask)
        y1 = max(0, int(ys.min()) - local_bg_margin)
        y2 = min(bg_u8.shape[0], int(ys.max()) + local_bg_margin + 1)
        x1 = max(0, int(xs.min()) - local_bg_margin)
        x2 = min(bg_u8.shape[1], int(xs.max()) + local_bg_margin + 1)
        bg_mask = np.zeros(fg_mask.shape, dtype=bool)
        bg_mask[y1:y2, x1:x2] = True
        bg_mask = bg_mask & (~fg_mask)
        if not np.any(bg_mask):
            bg_mask = ~fg_mask
    else:
        bg_mask = ~fg_mask

    fg_lab = cv2.cvtColor(fg_u8, cv2.COLOR_RGB2LAB).astype(np.float64)
    mu_fg, std_fg = compute_lab_stats(fg_u8, fg_mask)
    mu_bg, std_bg = compute_lab_stats(bg_u8, bg_mask)

    # Terapkan transfer warna pada seluruh piksel yang memiliki alpha > 0
    active = alpha_canvas > 0.01
    matched_lab = fg_lab.copy()
    for ch in range(3):
        ratio = std_bg[ch] / (std_fg[ch] + eps)
        # Batasi rasio agar tidak terjadi ledakan kontras pada objek yang warnanya sangat homogen
        ratio = float(np.clip(ratio, 0.25, 4.0))
        transferred = (fg_lab[:, :, ch] - mu_fg[ch]) * ratio + mu_bg[ch]
        matched_lab[:, :, ch] = np.where(
            active,
            (1.0 - strength) * fg_lab[:, :, ch] + strength * transferred,
            fg_lab[:, :, ch],
        )

    matched_lab = np.clip(matched_lab, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(matched_lab, cv2.COLOR_LAB2RGB)
