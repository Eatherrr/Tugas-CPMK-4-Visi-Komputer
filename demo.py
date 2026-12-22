"""Script CLI khusus Live Demo Unseen Input (K1, bobot 50%).

Menerima path citra foreground, background, dan trimap/mask baru langsung dari argumen
baris perintah, serta parameter yang mudah diubah saat demo di hadapan dosen:
  --feather-radius, --harmonize / --no-harmonize, --harmonize-strength,
  --eps, --dilate, --scale, --center-x, --center-y, --method

Contoh pemakaian saat demo:
  python demo.py --fg path/fg.jpg --bg path/bg.jpg --trimap path/trimap.png
  python demo.py --fg path/fg.jpg --bg path/bg.jpg --trimap path/mask.png --auto-trimap-band 12 --feather-radius 10
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.blending import (
    alpha_blend_feather,
    place_foreground_on_canvas,
    poisson_blend_normal_clone,
)
from src.harmonization import harmonize_lab_mean_std
from src.matting import estimate_alpha_closed_form, estimate_foreground
from src.metrics import compute_lab_diff
from src.visualize import (
    auto_pick_edge_zoom_box,
    save_comparison_grid,
    save_zoom_comparison,
)


def load_rgb(path: Path, max_dim: int | None = None) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        if max_dim is not None and max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            im = im.resize(
                (max(4, int(round(w * scale))), max(4, int(round(h * scale)))),
                Image.Resampling.LANCZOS,
            )
        return np.array(im)


def load_or_build_trimap(
    path: Path,
    target_shape: tuple[int, int],
    auto_band: int = 0,
) -> np.ndarray:
    """Membaca trimap (0/128/255). Jika input berupa mask biner (hanya 0 dan 255)
    dan auto_band > 0, otomatis membuat pita unknown selebar auto_band di sekitar tepi mask.
    """
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Tidak bisa membaca trimap/mask: {path}")
    if gray.shape[:2] != target_shape:
        gray = cv2.resize(gray, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)

    has_unknown = np.any((gray > 25) & (gray < 230))
    if not has_unknown and auto_band > 0:
        binary = (gray >= 128).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * auto_band + 1, 2 * auto_band + 1))
        fg_sure = cv2.erode(binary, kernel, iterations=1)
        bg_sure = 255 - cv2.dilate(binary, kernel, iterations=1)
        trimap = np.full_like(binary, 128, dtype=np.uint8)
        trimap[fg_sure > 127] = 255
        trimap[bg_sure > 127] = 0
        return trimap

    return gray


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Demo Track M - Matting & Compositing (NRP 5054241047)")
    parser.add_argument("--fg", required=True, help="Path citra foreground")
    parser.add_argument("--bg", required=True, help="Path citra background target")
    parser.add_argument("--trimap", required=True, help="Path trimap (0/128/255) atau mask biner (0/255)")
    parser.add_argument("--auto-trimap-band", type=int, default=10, help="Lebar pita unknown jika input berupa mask biner")
    parser.add_argument("--method", choices=["alpha", "poisson", "both"], default="both", help="Metode blending yang dijalankan")
    parser.add_argument("--feather-radius", type=int, default=3, help="Radius Gaussian blur feathering untuk alpha blending")
    parser.add_argument("--harmonize", dest="harmonize", action="store_true", default=True, help="Aktifkan harmonization Lab")
    parser.add_argument("--no-harmonize", dest="harmonize", action="store_false", help="Matikan harmonization Lab")
    parser.add_argument("--harmonize-strength", type=float, default=1.0, help="Kekuatan harmonization Lab [0.0..1.0]")
    parser.add_argument("--eps", type=float, default=1e-7, help="Regularisasi epsilon pada Closed-Form Matting")
    parser.add_argument("--dilate", type=int, default=2, help="Dilasi mask (piksel) untuk Poisson NORMAL_CLONE")
    parser.add_argument("--scale", type=float, default=1.0, help="Skala objek foreground")
    parser.add_argument("--center-x", type=float, default=None, help="Pusat X penempatan (piksel atau rasio 0..1)")
    parser.add_argument("--center-y", type=float, default=None, help="Pusat Y penempatan (piksel atau rasio 0..1)")
    parser.add_argument("--max-dim", type=int, default=800, help="Batas sisi terpanjang citra agar demo cepat")
    parser.add_argument("--output-dir", type=str, default="results/demo", help="Folder penyimpanan hasil demo")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fg_rgb = load_rgb(Path(args.fg), max_dim=args.max_dim)
    bg_rgb = load_rgb(Path(args.bg), max_dim=args.max_dim)
    trimap = load_or_build_trimap(Path(args.trimap), fg_rgb.shape[:2], auto_band=args.auto_trimap_band)

    t0 = time.perf_counter()
    alpha, backend = estimate_alpha_closed_form(fg_rgb, trimap, eps=args.eps)
    fg_est = estimate_foreground(fg_rgb, alpha)
    t_matting = time.perf_counter() - t0

    center_xy = None
    if args.center_x is not None and args.center_y is not None:
        cx = args.center_x * bg_rgb.shape[1] if 0.0 <= args.center_x <= 1.0 else args.center_x
        cy = args.center_y * bg_rgb.shape[0] if 0.0 <= args.center_y <= 1.0 else args.center_y
        center_xy = (cx, cy)

    fg_canvas, alpha_canvas, _ = place_foreground_on_canvas(
        fg_est, alpha, bg_rgb.shape[:2], scale=args.scale, center_xy=center_xy
    )

    lab_before = compute_lab_diff(fg_canvas, bg_rgb, alpha_canvas)
    if args.harmonize and args.harmonize_strength > 0.0:
        t_h0 = time.perf_counter()
        fg_ready = harmonize_lab_mean_std(
            fg_canvas, bg_rgb, alpha_canvas, strength=args.harmonize_strength
        )
        t_harm = time.perf_counter() - t_h0
        lab_after = compute_lab_diff(fg_ready, bg_rgb, alpha_canvas)
    else:
        fg_ready = fg_canvas
        t_harm = 0.0
        lab_after = lab_before

    panels = [
        ("Foreground", fg_rgb),
        ("Trimap", trimap),
        (f"Alpha ({backend})", (alpha * 255).astype(np.uint8)),
    ]
    zoom_panels = []

    if args.method in ("alpha", "both"):
        t_a0 = time.perf_counter()
        comp_a = alpha_blend_feather(fg_ready, bg_rgb, alpha_canvas, feather_radius=args.feather_radius)
        t_alpha = time.perf_counter() - t_a0
        cv2.imwrite(str(out_dir / "demo_alpha.png"), cv2.cvtColor(comp_a, cv2.COLOR_RGB2BGR))
        label_a = f"Alpha (r={args.feather_radius}, harm={args.harmonize_strength if args.harmonize else 0})"
        panels.append((label_a, comp_a))
        zoom_panels.append((label_a, comp_a))
        print(f"Waktu Alpha Blending   : {t_alpha:.3f} detik")

    if args.method in ("poisson", "both"):
        t_p0 = time.perf_counter()
        comp_p = poisson_blend_normal_clone(fg_ready, bg_rgb, alpha_canvas, dilate_px=args.dilate)
        t_poisson = time.perf_counter() - t_p0
        cv2.imwrite(str(out_dir / "demo_poisson.png"), cv2.cvtColor(comp_p, cv2.COLOR_RGB2BGR))
        label_p = f"Poisson NORMAL_CLONE (dil={args.dilate})"
        panels.append((label_p, comp_p))
        zoom_panels.append((label_p, comp_p))
        print(f"Waktu Poisson Blending : {t_poisson:.3f} detik")

    save_comparison_grid(panels, out_dir / "demo_grid.png", title="Live Demo Unseen Input - Track M", cols=3)
    if zoom_panels:
        zbox = auto_pick_edge_zoom_box(alpha_canvas, box_size=min(200, bg_rgb.shape[0] // 2, bg_rgb.shape[1] // 2))
        save_zoom_comparison(zoom_panels, zbox, out_dir / "demo_zoom.png", title="Zoom Wilayah Kritis (Live Demo)")

    print(f"Backend Matting        : {backend} (eps={args.eps:.1e}, waktu={t_matting:.3f} detik)")
    print(f"Waktu Harmonization    : {t_harm:.3f} detik (aktif={args.harmonize}, strength={args.harmonize_strength})")
    print(f"Delta-E Lab Sebelum    : {lab_before['delta_e_mean']:.2f}")
    print(f"Delta-E Lab Sesudah    : {lab_after['delta_e_mean']:.2f}")
    print(f"Hasil tersimpan di     : {out_dir.resolve()}")


if __name__ == "__main__":
    main()
