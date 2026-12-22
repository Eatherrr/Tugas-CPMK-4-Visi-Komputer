"""Script utama reproduksi seluruh eksperimen Track M (NRP 5054241047).

Satu perintah `python run_all.py` akan:
1. Mengecek kelengkapan data personal dan metadata EXIF di data/raw/
2. Menjalankan Closed-Form Matting, Alpha Blending (feathering), Poisson Blending
   (cv2.NORMAL_CLONE), dan Harmonization Lab untuk semua pasangan di data/manifest.json
3. Menghitung seluruh metrik kuantitatif (SAD/MSE matte, PSNR/SSIM/LPIPS komposit,
   selisih statistik warna Lab, dan waktu proses)
4. Menyimpan grid perbandingan, zoom wilayah kritis, grafik ablation, tabel CSV/MD,
   dan lembar survei acak untuk penilaian subyektif responden

Untuk menguji pipeline sebelum foto asli tersedia, jalankan:
    python run_all.py --smoke-test
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.blending import (
    alpha_blend_feather,
    place_foreground_on_canvas,
    poisson_blend_normal_clone,
)
from src.exif_check import check_raw_dataset
from src.harmonization import harmonize_lab_mean_std
from src.matting import estimate_alpha_closed_form, estimate_foreground
from src.metrics import (
    compute_composite_metrics,
    compute_lab_diff,
    compute_matte_metrics,
    get_device_info,
)
from src.visualize import (
    auto_pick_edge_zoom_box,
    export_blind_survey_pack,
    save_ablation_plot,
    save_comparison_grid,
    save_zoom_comparison,
)

SEED = 47
ROOT = Path(__file__).resolve().parent


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_rgb(path: Path, max_dim: int | None = None) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        if max_dim is not None and max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            new_w = max(4, int(round(w * scale)))
            new_h = max(4, int(round(h * scale)))
            im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        return np.array(im)


def load_gray(path: Path, target_shape: tuple[int, int] | None = None) -> np.ndarray:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Gagal membaca trimap/mask: {path}")
    if target_shape is not None and gray.shape[:2] != target_shape:
        gray = cv2.resize(gray, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    return gray


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def df_to_markdown(df: pd.DataFrame) -> str:
    """Konversi DataFrame ke tabel Markdown sederhana tanpa ketergantungan tabulate."""
    if df.empty:
        return "_Belum ada data._\n"
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                if np.isnan(v):
                    vals.append("N/A")
                elif str(c) == "eps" or (v != 0.0 and abs(v) < 1e-4):
                    vals.append(f"{v:.0e}")
                else:
                    vals.append(f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def run_case(
    case: dict[str, Any],
    base_dir: Path,
    out_dir: Path,
    max_dim: int = 800,
    feather_radius: int = 3,
    eps: float = 1e-7,
) -> dict[str, Any]:
    """Menjalankan seluruh metode Track M pada 1 pasangan FG-BG."""
    cid = case["id"]
    fg_path = base_dir / case["fg"]
    bg_path = base_dir / case["bg"]
    trimap_path = base_dir / case["trimap"]

    fg_rgb = load_rgb(fg_path, max_dim=max_dim)
    bg_rgb = load_rgb(bg_path, max_dim=max_dim)
    trimap = load_gray(trimap_path, target_shape=fg_rgb.shape[:2])

    # 1. Closed-Form Matting
    t0 = time.perf_counter()
    alpha, backend = estimate_alpha_closed_form(fg_rgb, trimap, eps=eps)
    fg_est = estimate_foreground(fg_rgb, alpha)
    t_matting = time.perf_counter() - t0

    # 2. Penempatan FG pada kanvas BG
    scale = float(case.get("scale", 1.0))
    center_xy = case.get("center_xy", None)
    if center_xy is not None:
        # Mendukung koordinat relatif [0..1] atau piksel absolut
        cx, cy = float(center_xy[0]), float(center_xy[1])
        if 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0:
            center_xy = (cx * bg_rgb.shape[1], cy * bg_rgb.shape[0])
        else:
            center_xy = (cx, cy)

    fg_canvas, alpha_canvas, bbox = place_foreground_on_canvas(
        fg_est, alpha, bg_rgb.shape[:2], scale=scale, center_xy=center_xy
    )

    # 3. Statistik warna Lab sebelum dan sesudah harmonization
    lab_before = compute_lab_diff(fg_canvas, bg_rgb, alpha_canvas)

    t1 = time.perf_counter()
    fg_harm = harmonize_lab_mean_std(fg_canvas, bg_rgb, alpha_canvas, strength=1.0)
    t_harm = time.perf_counter() - t1

    lab_after = compute_lab_diff(fg_harm, bg_rgb, alpha_canvas)

    # 4. Blending: Baseline (Alpha Feathering) vs Pembanding (Poisson NORMAL_CLONE)
    t2 = time.perf_counter()
    comp_alpha = alpha_blend_feather(fg_canvas, bg_rgb, alpha_canvas, feather_radius=feather_radius)
    t_alpha = time.perf_counter() - t2

    t3 = time.perf_counter()
    comp_alpha_harm = alpha_blend_feather(fg_harm, bg_rgb, alpha_canvas, feather_radius=feather_radius)
    t_alpha_harm = time.perf_counter() - t3

    t4 = time.perf_counter()
    comp_poisson = poisson_blend_normal_clone(fg_canvas, bg_rgb, alpha_canvas)
    t_poisson = time.perf_counter() - t4

    t5 = time.perf_counter()
    comp_poisson_harm = poisson_blend_normal_clone(fg_harm, bg_rgb, alpha_canvas)
    t_poisson_harm = time.perf_counter() - t5

    # Simpan gambar individual
    case_out = out_dir / "cases" / cid
    case_out.mkdir(parents=True, exist_ok=True)
    save_rgb(case_out / "alpha_matte.png", np.stack([(alpha * 255).astype(np.uint8)] * 3, axis=-1))
    save_rgb(case_out / "comp_alpha_feather.png", comp_alpha)
    save_rgb(case_out / "comp_alpha_harm.png", comp_alpha_harm)
    save_rgb(case_out / "comp_poisson_normal.png", comp_poisson)
    save_rgb(case_out / "comp_poisson_harm.png", comp_poisson_harm)

    # Cek foto acuan (ground truth di lokasi target)
    ref_rgb = None
    ref_metrics_rows = []
    if case.get("reference"):
        ref_path = base_dir / case["reference"]
        if ref_path.exists():
            ref_rgb = load_rgb(ref_path, max_dim=max_dim)
            for m_name, m_img in [
                ("alpha_feather", comp_alpha),
                ("alpha_feather_harm", comp_alpha_harm),
                ("poisson_normal", comp_poisson),
                ("poisson_normal_harm", comp_poisson_harm),
            ]:
                m = compute_composite_metrics(m_img, ref_rgb)
                ref_metrics_rows.append({"case_id": cid, "method": m_name, **m})

    # Simpan grid perbandingan berdampingan
    grid_panels = [
        ("Foreground Asli", fg_rgb),
        ("Background Target", bg_rgb),
        (f"Alpha Matte ({backend})", (alpha * 255).astype(np.uint8)),
        (f"Alpha Feather (r={feather_radius})", comp_alpha),
        ("Alpha + Harm Lab", comp_alpha_harm),
        ("Poisson NORMAL_CLONE", comp_poisson),
        ("Poisson + Harm Lab", comp_poisson_harm),
    ]
    if ref_rgb is not None:
        grid_panels.append(("Foto Acuan (GT)", ref_rgb))

    save_comparison_grid(
        grid_panels,
        out_dir / "figures" / f"grid_{cid}.png",
        title=f"Perbandingan Metode Track M - Kasus {cid}",
        cols=4 if len(grid_panels) >= 7 else 3,
    )

    # Potongan zoom di wilayah kritis
    zoom_box = case.get("zoom_box", None)
    if zoom_box is None:
        zoom_box = auto_pick_edge_zoom_box(alpha_canvas, box_size=min(200, bg_rgb.shape[0] // 2, bg_rgb.shape[1] // 2))
    else:
        zoom_box = tuple(int(v) for v in zoom_box)

    zoom_panels = [
        ("Alpha Feather", comp_alpha),
        ("Alpha + Harm", comp_alpha_harm),
        ("Poisson NORMAL_CLONE", comp_poisson),
        ("Poisson + Harm", comp_poisson_harm),
    ]
    if ref_rgb is not None:
        zoom_panels.append(("Acuan (GT)", ref_rgb))

    save_zoom_comparison(
        zoom_panels,
        zoom_box,
        out_dir / "figures" / f"zoom_{cid}.png",
        title=f"Zoom Wilayah Kritis - Kasus {cid}",
    )

    # Paket survei subyektif acak
    export_blind_survey_pack(
        case_id=cid,
        method_images={
            "alpha_feather": comp_alpha,
            "alpha_feather_harm": comp_alpha_harm,
            "poisson_normal": comp_poisson,
            "poisson_normal_harm": comp_poisson_harm,
        },
        output_dir=out_dir / "survey",
        seed=SEED + abs(hash(cid)) % 1000,
    )

    return {
        "case_id": cid,
        "tags": ",".join(case.get("tags", [])),
        "backend": backend,
        "time_matting_s": t_matting,
        "time_harm_s": t_harm,
        "time_alpha_s": t_alpha,
        "time_alpha_harm_s": t_alpha_harm,
        "time_poisson_s": t_poisson,
        "time_poisson_harm_s": t_poisson_harm,
        "lab_before": lab_before,
        "lab_after": lab_after,
        "ref_metrics": ref_metrics_rows,
        "fg_canvas": fg_canvas,
        "bg_rgb": bg_rgb,
        "alpha_canvas": alpha_canvas,
        "ref_rgb": ref_rgb,
    }


def run_ablation(
    case_res: dict[str, Any],
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Menjalankan ablation study pada >= 4 nilai parameter:
    1. harmonization_strength in [0.0, 0.25, 0.5, 0.75, 1.0]
    2. feather_radius in [0, 3, 7, 15, 25]
    """
    cid = case_res["case_id"]
    fg_canvas = case_res["fg_canvas"]
    bg_rgb = case_res["bg_rgb"]
    alpha_canvas = case_res["alpha_canvas"]
    ref_rgb = case_res["ref_rgb"]

    # Ablation 1: Kekuatan Harmonization Lab
    strengths = [0.0, 0.25, 0.5, 0.75, 1.0]
    harm_rows = []
    for s in strengths:
        fg_h = harmonize_lab_mean_std(fg_canvas, bg_rgb, alpha_canvas, strength=s)
        lab_d = compute_lab_diff(fg_h, bg_rgb, alpha_canvas)
        comp = alpha_blend_feather(fg_h, bg_rgb, alpha_canvas, feather_radius=3)
        row: dict[str, Any] = {
            "case_id": cid,
            "strength": s,
            "delta_e_mean": lab_d["delta_e_mean"],
            "diff_mean_L": lab_d["diff_mean_L"],
            "diff_std_L": lab_d["diff_std_L"],
        }
        if ref_rgb is not None:
            m = compute_composite_metrics(comp, ref_rgb)
            row.update(m)
        harm_rows.append(row)

    df_harm = pd.DataFrame(harm_rows)
    save_ablation_plot(
        x_values=strengths,
        series={
            "Delta-E Mean Lab": df_harm["delta_e_mean"].tolist(),
            "Selisih Mean L": df_harm["diff_mean_L"].tolist(),
        },
        xlabel="Kekuatan Harmonization (strength)",
        ylabel="Selisih Warna Lab (lebih rendah = lebih dekat ke BG)",
        title=f"Ablation Harmonization Strength - Kasus {cid}",
        output_path=out_dir / "figures" / f"ablation_harmonization_{cid}.png",
    )

    # Ablation 2: Radius Feathering pada Alpha Blending
    radii = [0, 3, 7, 15, 25]
    feather_rows = []
    fg_h1 = harmonize_lab_mean_std(fg_canvas, bg_rgb, alpha_canvas, strength=1.0)
    for r in radii:
        comp = alpha_blend_feather(fg_h1, bg_rgb, alpha_canvas, feather_radius=r)
        # Ukur juga ketajaman tepi (rata-rata magnitudo gradien di sekitar batas alpha)
        gray_comp = cv2.cvtColor(comp, cv2.COLOR_RGB2GRAY).astype(np.float64)
        gx = cv2.Sobel(gray_comp, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_comp, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.hypot(gx, gy)
        border_band = (alpha_canvas > 0.05) & (alpha_canvas < 0.95)
        edge_sharpness = float(np.mean(grad_mag[border_band])) if np.any(border_band) else float(np.mean(grad_mag))

        row_f: dict[str, Any] = {
            "case_id": cid,
            "feather_radius": r,
            "edge_gradient_mean": edge_sharpness,
        }
        if ref_rgb is not None:
            m = compute_composite_metrics(comp, ref_rgb)
            row_f.update(m)
        feather_rows.append(row_f)

    df_feather = pd.DataFrame(feather_rows)
    if ref_rgb is not None and "psnr" in df_feather.columns:
        save_ablation_plot(
            x_values=radii,
            series={"PSNR (dB)": df_feather["psnr"].tolist()},
            xlabel="Radius Feathering (piksel)",
            ylabel="PSNR terhadap Foto Acuan (dB)",
            title=f"Ablation Feather Radius (PSNR) - Kasus {cid}",
            output_path=out_dir / "figures" / f"ablation_feather_psnr_{cid}.png",
        )
    save_ablation_plot(
        x_values=radii,
        series={"Rata-rata Gradien Tepi": df_feather["edge_gradient_mean"].tolist()},
        xlabel="Radius Feathering (piksel)",
        ylabel="Magnitudo Gradien di Pita Tepi",
        title=f"Ablation Feather Radius (Ketajaman Tepi) - Kasus {cid}",
        output_path=out_dir / "figures" / f"ablation_feather_edge_{cid}.png",
    )

    return df_harm, df_feather


def run_gt_matte_eval(
    gt_items: list[dict[str, Any]],
    base_dir: Path,
    out_dir: Path,
) -> pd.DataFrame:
    """Evaluasi SAD dan MSE alpha matte pada crop 200x200 beranotasi manual (+ ablation eps)."""
    rows = []
    eps_list = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4]
    eps_ablation_rows = []

    for item in gt_items:
        gid = item["id"]
        img_rgb = load_rgb(base_dir / item["image"])
        trimap = load_gray(base_dir / item["trimap"], target_shape=img_rgb.shape[:2])
        gt_alpha = load_gray(base_dir / item["gt_alpha"], target_shape=img_rgb.shape[:2])

        pred_alpha, backend = estimate_alpha_closed_form(img_rgb, trimap, eps=1e-7)
        metrics = compute_matte_metrics(pred_alpha, gt_alpha, trimap)
        rows.append({"crop_id": gid, "backend": backend, "eps": 1e-7, **metrics})

        # Ablation eps untuk setiap crop GT
        for ep in eps_list:
            pa, _ = estimate_alpha_closed_form(img_rgb, trimap, eps=ep)
            mm = compute_matte_metrics(pa, gt_alpha, trimap)
            eps_ablation_rows.append({"crop_id": gid, "eps": f"{ep:.0e}", **mm})

    df_gt = pd.DataFrame(rows)
    if eps_ablation_rows:
        df_eps = pd.DataFrame(eps_ablation_rows)
        df_eps.to_csv(out_dir / "tables" / "ablation_matting_eps.csv", index=False)

        eps_labels = [f"{ep:.0e}" for ep in eps_list]
        sad_series: dict[str, list[float]] = {}
        for gid, grp in df_eps.groupby("crop_id", sort=False):
            sad_series[f"SAD {gid}"] = grp["sad"].tolist()
            save_ablation_plot(
                x_values=grp["eps"].tolist(),
                series={
                    "SAD (/1000 px)": grp["sad"].tolist(),
                    "MSE (x100)": [v * 100.0 for v in grp["mse"].tolist()],
                },
                xlabel="Regularisasi Closed-Form Matting (epsilon)",
                ylabel="Galat pada Wilayah Unknown",
                title=f"Ablation Epsilon Closed-Form Matting ({gid})",
                output_path=out_dir / "figures" / f"ablation_matting_eps_{gid}.png",
            )

        save_ablation_plot(
            x_values=eps_labels,
            series=sad_series,
            xlabel="Regularisasi Closed-Form Matting (epsilon)",
            ylabel="SAD (/1000 px) pada Wilayah Unknown",
            title="Ablation Epsilon Closed-Form Matting (Semua Crop GT)",
            output_path=out_dir / "figures" / "ablation_matting_eps.png",
        )

    return df_gt


def create_smoke_test_data(tmp_dir: Path) -> Path:
    """Membuat data sintetis sementara khusus untuk memverifikasi kode berjalan tanpa bug.

    Data ini disimpan di _smoke_test_tmp/ (diabaikan git) dan tidak dipakai untuk laporan.
    """
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    (tmp_dir / "raw").mkdir(parents=True)
    (tmp_dir / "trimaps").mkdir(parents=True)
    (tmp_dir / "gt_crops").mkdir(parents=True)
    (tmp_dir / "reference").mkdir(parents=True)

    # Buat FG sintetis (objek lingkaran hangat + tepi lembut di latar biru dingin)
    h, w = 240, 240
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(xx - w / 2, yy - h / 2)
    gt_alpha = np.clip((72.0 - dist) / 14.0, 0.0, 1.0)

    fg_color = np.zeros((h, w, 3), dtype=np.float64)
    fg_color[:, :, 0] = 225.0
    fg_color[:, :, 1] = 140.0 + 30.0 * np.sin(xx / 12.0)
    fg_color[:, :, 2] = 75.0

    orig_bg = np.zeros((h, w, 3), dtype=np.float64)
    orig_bg[:, :, 0] = 40.0
    orig_bg[:, :, 1] = 90.0
    orig_bg[:, :, 2] = 180.0

    fg_img = np.clip(gt_alpha[:, :, None] * fg_color + (1.0 - gt_alpha[:, :, None]) * orig_bg, 0, 255).astype(np.uint8)

    # Buat trimap (0 = BG, 128 = unknown, 255 = FG)
    trimap = np.full((h, w), 128, dtype=np.uint8)
    trimap[gt_alpha >= 0.99] = 255
    trimap[gt_alpha <= 0.01] = 0

    # Buat BG target dengan pencahayaan lebih gelap & kebiruan
    bg_h, bg_w = 320, 420
    by, bx = np.mgrid[0:bg_h, 0:bg_w]
    bg_img = np.zeros((bg_h, bg_w, 3), dtype=np.uint8)
    bg_img[:, :, 0] = np.clip(55 + 0.15 * bx, 0, 255).astype(np.uint8)
    bg_img[:, :, 1] = np.clip(95 + 0.12 * by, 0, 255).astype(np.uint8)
    bg_img[:, :, 2] = np.clip(120 + 0.10 * bx, 0, 255).astype(np.uint8)

    # Buat foto acuan sintetis (objek di BG target)
    fg_c, alpha_c, _ = place_foreground_on_canvas(fg_color / 255.0, gt_alpha, (bg_h, bg_w), scale=0.85, center_xy=(210, 160))
    ref_img = alpha_blend_feather(fg_c, bg_img, alpha_c, feather_radius=0)

    save_rgb(tmp_dir / "raw" / "fg_smoke.png", fg_img)
    save_rgb(tmp_dir / "raw" / "bg_smoke.png", bg_img)
    cv2.imwrite(str(tmp_dir / "trimaps" / "fg_smoke_trimap.png"), trimap)
    save_rgb(tmp_dir / "reference" / "ref_smoke.png", ref_img)

    # Crop GT 200x200
    cv2.imwrite(str(tmp_dir / "gt_crops" / "crop1_img.png"), cv2.cvtColor(fg_img[20:220, 20:220], cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(tmp_dir / "gt_crops" / "crop1_trimap.png"), trimap[20:220, 20:220])
    cv2.imwrite(str(tmp_dir / "gt_crops" / "crop1_gt.png"), (gt_alpha[20:220, 20:220] * 255).astype(np.uint8))

    manifest = {
        "cases": [
            {
                "id": "smoke_01",
                "fg": "raw/fg_smoke.png",
                "bg": "raw/bg_smoke.png",
                "trimap": "trimaps/fg_smoke_trimap.png",
                "reference": "reference/ref_smoke.png",
                "scale": 0.85,
                "center_xy": [0.5, 0.5],
                "tags": ["tepi_halus", "beda_cahaya"],
            }
        ],
        "gt_crops": [
            {
                "id": "smoke_crop_01",
                "image": "gt_crops/crop1_img.png",
                "trimap": "gt_crops/crop1_trimap.png",
                "gt_alpha": "gt_crops/crop1_gt.png",
            }
        ],
    }
    manifest_path = tmp_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduksi seluruh eksperimen Track M (NRP 5054241047).")
    parser.add_argument("--manifest", type=str, default=str(ROOT / "data" / "manifest.json"), help="Path ke manifest.json")
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "results"), help="Folder keluaran hasil")
    parser.add_argument("--max-dim", type=int, default=800, help="Batas sisi terpanjang citra untuk efisiensi memori")
    parser.add_argument("--feather-radius", type=int, default=3, help="Radius feathering baseline alpha blending")
    parser.add_argument("--eps", type=float, default=1e-7, help="Regularisasi epsilon Closed-Form Matting")
    parser.add_argument("--smoke-test", action="store_true", help="Uji pipeline dengan data sintetis sementara")
    args = parser.parse_args()

    set_seed(SEED)
    device_info = get_device_info()

    if args.smoke_test:
        tmp_dir = ROOT / "_smoke_test_tmp"
        manifest_path = create_smoke_test_data(tmp_dir)
        base_dir = tmp_dir
        out_dir = tmp_dir / "results"
        print("[SMOKE TEST] Menjalankan verifikasi pipeline dengan data sintetis sementara...")
    else:
        manifest_path = Path(args.manifest)
        base_dir = manifest_path.parent
        out_dir = Path(args.output_dir)

        # Cek kelengkapan data personal di data/raw/
        exif_report = check_raw_dataset(ROOT / "data" / "raw")
        (out_dir / "tables").mkdir(parents=True, exist_ok=True)
        if exif_report.get("exif_records"):
            pd.DataFrame(exif_report["exif_records"]).to_csv(
                out_dir / "tables" / "exif_report.csv", index=False
            )
        print(
            f"[DATA CHECK] Foto personal: {exif_report.get('personal_count', 0)}/10, "
            f"Frame NRP: {exif_report.get('nrp_frame_count', 0)}, "
            f"Status: {'LULUS' if exif_report['passed'] else 'BELUM LENGKAP'}"
        )

        if not manifest_path.exists():
            print(
                f"\nFile {manifest_path} belum ditemukan.\n"
                "Langkah berikutnya setelah mengambil 10 foto pribadi + frame NRP:\n"
                "1. Simpan foto asli (EXIF utuh) di data/raw/\n"
                "2. Buat trimap dengan: python tools/create_trimap.py --image data/raw/<foto>.jpg\n"
                "3. Salin data/manifest.example.json menjadi data/manifest.json lalu isi path fotomu\n"
                "4. Jalankan ulang: python run_all.py\n"
                "\nUntuk mengetes kode sekarang tanpa foto asli, jalankan:\n"
                "   python run_all.py --smoke-test"
            )
            return

    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    cases = manifest.get("cases", [])
    gt_crops = manifest.get("gt_crops", [])

    if not cases:
        print("Daftar 'cases' di manifest.json masih kosong.")
        return

    runtime_rows = []
    lab_rows = []
    comp_metric_rows = []
    first_case_res = None

    for case in cases:
        print(f"Memproses kasus: {case['id']} ...")
        res = run_case(
            case=case,
            base_dir=base_dir,
            out_dir=out_dir,
            max_dim=args.max_dim,
            feather_radius=args.feather_radius,
            eps=args.eps,
        )
        if first_case_res is None:
            first_case_res = res

        runtime_rows.append(
            {
                "case_id": res["case_id"],
                "tags": res["tags"],
                "backend": res["backend"],
                "matting_s": res["time_matting_s"],
                "harm_s": res["time_harm_s"],
                "alpha_s": res["time_alpha_s"],
                "poisson_s": res["time_poisson_s"],
            }
        )
        lab_rows.append(
            {
                "case_id": res["case_id"],
                "delta_e_before": res["lab_before"]["delta_e_mean"],
                "delta_e_after": res["lab_after"]["delta_e_mean"],
                "diff_mean_L_before": res["lab_before"]["diff_mean_L"],
                "diff_mean_L_after": res["lab_after"]["diff_mean_L"],
                "diff_std_L_before": res["lab_before"]["diff_std_L"],
                "diff_std_L_after": res["lab_after"]["diff_std_L"],
                "diff_mean_a_before": res["lab_before"]["diff_mean_a"],
                "diff_mean_a_after": res["lab_after"]["diff_mean_a"],
                "diff_mean_b_before": res["lab_before"]["diff_mean_b"],
                "diff_mean_b_after": res["lab_after"]["diff_mean_b"],
            }
        )
        comp_metric_rows.extend(res["ref_metrics"])

    # Simpan tabel ringkasan
    df_runtime = pd.DataFrame(runtime_rows)
    df_lab = pd.DataFrame(lab_rows)
    df_comp = pd.DataFrame(comp_metric_rows)

    df_runtime.to_csv(out_dir / "tables" / "runtime.csv", index=False)
    df_lab.to_csv(out_dir / "tables" / "lab_harmonization.csv", index=False)
    if not df_comp.empty:
        df_comp.to_csv(out_dir / "tables" / "composite_metrics.csv", index=False)

    # Ablation study pada kasus pertama (atau kasus yang punya foto acuan)
    ablation_target = first_case_res
    for c in cases:
        if c.get("reference") and first_case_res and first_case_res["ref_rgb"] is None:
            break
    if ablation_target is not None:
        df_ab_harm, df_ab_feather = run_ablation(ablation_target, out_dir)
        df_ab_harm.to_csv(out_dir / "tables" / "ablation_harmonization.csv", index=False)
        df_ab_feather.to_csv(out_dir / "tables" / "ablation_feather.csv", index=False)

    # Evaluasi alpha matte terhadap crop GT manual
    df_gt = pd.DataFrame()
    if gt_crops:
        df_gt = run_gt_matte_eval(gt_crops, base_dir, out_dir)
        df_gt.to_csv(out_dir / "tables" / "matte_metrics.csv", index=False)

    # Tulis ringkasan Markdown
    summary_md = [
        "# Ringkasan Hasil Eksperimen Track M (NRP 5054241047)\n",
        f"- Perangkat: {device_info['os']} ({device_info['processor']}), Python {device_info['python']}",
        f"- LPIPS aktif: {device_info['lpips_available']}",
        f"- Seed acak: {SEED}\n",
        "## 1. Waktu Proses per Citra (detik)\n",
        df_to_markdown(df_runtime),
        "## 2. Selisih Statistik Warna CIE Lab (Sebelum vs Sesudah Harmonization)\n",
        df_to_markdown(df_lab),
        "## 3. Metrik Citra Komposit terhadap Foto Acuan (PSNR, SSIM, LPIPS)\n",
        df_to_markdown(df_comp),
        "## 4. Evaluasi Alpha Matte pada Wilayah Unknown (SAD, MSE)\n",
        df_to_markdown(df_gt),
    ]
    with open(out_dir / "tables" / "summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(summary_md))

    print(f"\nSelesai. Semua tabel dan gambar tersimpan di: {out_dir}")


if __name__ == "__main__":
    main()
