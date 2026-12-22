"""Modul blending untuk Track M (NRP 5054241047, D2=4 -> 4 mod 3 = 1).

Metode yang diimplementasikan:
1. Baseline: Alpha blending dengan feathering (Gaussian blur pada alpha matte)
2. Pembanding wajib: Poisson blending menggunakan cv2.seamlessClone (cv2.NORMAL_CLONE)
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


def _to_float01(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8 or img.max() > 1.0:
        return np.clip(img.astype(np.float64) / 255.0, 0.0, 1.0)
    return np.clip(img.astype(np.float64), 0.0, 1.0)


def place_foreground_on_canvas(
    fg_rgb: np.ndarray,
    alpha: np.ndarray,
    bg_shape: tuple[int, int],
    scale: float = 1.0,
    center_xy: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Menyesuaikan ukuran dan posisi foreground serta alpha pada kanvas seukuran background.

    Args:
        fg_rgb: Citra foreground (H, W, 3).
        alpha: Alpha matte (H, W) di rentang [0, 1].
        bg_shape: (bg_h, bg_w).
        scale: Faktor skala relatif terhadap ukuran asli foreground.
        center_xy: (cx, cy) dalam koordinat piksel background. Jika None, diletakkan di tengah.

    Returns:
        (fg_canvas, alpha_canvas, bbox) dengan bbox = (x1, y1, x2, y2).
    """
    bg_h, bg_w = bg_shape
    fg_f = _to_float01(fg_rgb)
    alpha_f = np.clip(alpha.astype(np.float64), 0.0, 1.0)
    if alpha_f.max() > 1.0:
        alpha_f = alpha_f / 255.0

    # Potong dulu ke bounding box objek agar penempatan tidak terganggu margin kosong
    ys, xs = np.nonzero(alpha_f > 0.02)
    if len(ys) > 0:
        y_min, y_max = int(ys.min()), int(ys.max()) + 1
        x_min, x_max = int(xs.min()), int(xs.max()) + 1
        fg_crop = fg_f[y_min:y_max, x_min:x_max]
        alpha_crop = alpha_f[y_min:y_max, x_min:x_max]
    else:
        fg_crop = fg_f
        alpha_crop = alpha_f

    crop_h, crop_w = fg_crop.shape[:2]
    new_w = max(4, int(round(crop_w * scale)))
    new_h = max(4, int(round(crop_h * scale)))

    # Pastikan tidak melebihi ukuran kanvas background (sisakan sedikit margin agar seamlessClone aman)
    max_w = max(4, bg_w - 4)
    max_h = max(4, bg_h - 4)
    if new_w > max_w or new_h > max_h:
        fit_ratio = min(max_w / new_w, max_h / new_h)
        new_w = max(4, int(round(new_w * fit_ratio)))
        new_h = max(4, int(round(new_h * fit_ratio)))

    fg_resized = cv2.resize(fg_crop, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    alpha_resized = cv2.resize(alpha_crop, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)

    if center_xy is None:
        cx, cy = bg_w // 2, bg_h // 2
    else:
        cx, cy = int(round(center_xy[0])), int(round(center_xy[1]))

    x1 = int(np.clip(cx - new_w // 2, 2, max(2, bg_w - new_w - 2)))
    y1 = int(np.clip(cy - new_h // 2, 2, max(2, bg_h - new_h - 2)))
    x2 = x1 + new_w
    y2 = y1 + new_h

    fg_canvas = np.zeros((bg_h, bg_w, 3), dtype=np.float64)
    alpha_canvas = np.zeros((bg_h, bg_w), dtype=np.float64)

    fg_canvas[y1:y2, x1:x2] = fg_resized
    alpha_canvas[y1:y2, x1:x2] = np.clip(alpha_resized, 0.0, 1.0)

    return fg_canvas, alpha_canvas, (x1, y1, x2, y2)


def alpha_blend_feather(
    fg_canvas: np.ndarray,
    bg_rgb: np.ndarray,
    alpha_canvas: np.ndarray,
    feather_radius: int = 3,
) -> np.ndarray:
    """Baseline: persamaan compositing C = alpha * F + (1 - alpha) * B dengan feathering.

    Args:
        fg_canvas: Foreground pada kanvas seukuran BG (H, W, 3).
        bg_rgb: Background (H, W, 3).
        alpha_canvas: Alpha matte pada kanvas (H, W) di [0, 1].
        feather_radius: Radius Gaussian blur untuk melembutkan tepi alpha (0 = tanpa blur).

    Returns:
        Citra komposit uint8 RGB.
    """
    fg = _to_float01(fg_canvas)
    bg = _to_float01(bg_rgb)
    alpha = np.clip(alpha_canvas.astype(np.float64), 0.0, 1.0)

    if feather_radius > 0:
        ksize = 2 * int(feather_radius) + 1
        alpha_feathered = cv2.GaussianBlur(alpha, (ksize, ksize), sigmaX=0)
    else:
        alpha_feathered = alpha

    alpha_3 = alpha_feathered[:, :, None]
    comp = alpha_3 * fg + (1.0 - alpha_3) * bg
    return _to_uint8(comp)


def poisson_blend_normal_clone(
    fg_canvas: np.ndarray,
    bg_rgb: np.ndarray,
    alpha_canvas: np.ndarray,
    mask_threshold: float = 0.5,
    dilate_px: int = 2,
) -> np.ndarray:
    """Metode pembanding wajib: Poisson blending dengan cv2.NORMAL_CLONE.

    Mempertahankan gradien foreground sambil menyesuaikan nilai batas agar
    menyatu dengan iluminasi dan warna background.
    """
    fg_u8 = _to_uint8(fg_canvas)
    bg_u8 = _to_uint8(bg_rgb)

    mask = (alpha_canvas >= mask_threshold).astype(np.uint8) * 255
    if dilate_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        mask = cv2.dilate(mask, kernel, iterations=1)

    ys, xs = np.nonzero(mask > 0)
    if len(ys) == 0:
        return bg_u8.copy()

    # Crop ke bounding box mask agar pusat clone berada di tengah objek yang valid
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1

    # Pastikan mask tidak menyentuh tepi gambar karena seamlessClone butuh batas piksel BG
    bg_h, bg_w = bg_u8.shape[:2]
    y1 = max(1, y1)
    x1 = max(1, x1)
    y2 = min(bg_h - 1, y2)
    x2 = min(bg_w - 1, x2)

    if y2 <= y1 + 2 or x2 <= x1 + 2:
        return bg_u8.copy()

    src_crop = fg_u8[y1:y2, x1:x2]
    mask_crop = mask[y1:y2, x1:x2]

    center = ((x1 + x2) // 2, (y1 + y2) // 2)

    # cv2.seamlessClone memakai urutan BGR, tapi sifatnya per-channel sehingga RGB juga konsisten
    # Tetap konversi ke BGR lalu kembali ke RGB agar sesuai konvensi OpenCV
    src_bgr = cv2.cvtColor(src_crop, cv2.COLOR_RGB2BGR)
    bg_bgr = cv2.cvtColor(bg_u8, cv2.COLOR_RGB2BGR)

    blended_bgr = cv2.seamlessClone(src_bgr, bg_bgr, mask_crop, center, cv2.NORMAL_CLONE)
    return cv2.cvtColor(blended_bgr, cv2.COLOR_BGR2RGB)
