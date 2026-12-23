"""Modul visualisasi hasil eksperimen Track M.

Menghasilkan:
1. Grid berdampingan: masukan, alpha matte, setiap metode, dan acuan (jika ada)
2. Potongan zoom pada wilayah kritis (tepi halus / batas objek)
3. Grafik ablation study (parameter vs metrik)
4. Paket gambar acak untuk penilaian subyektif oleh minimal 5 responden
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import cv2
import matplotlib
import numpy as np

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _ensure_rgb_u8(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        else:
            img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def save_comparison_grid(
    panels: Sequence[tuple[str, np.ndarray]],
    output_path: str | Path,
    title: str = "",
    cols: int = 3,
) -> None:
    """Menyimpan grid berdampingan dari daftar pasangan (judul, gambar)."""
    n = len(panels)
    if n == 0:
        return
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.4 * rows))
    axes_arr = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_arr):
        if idx < n:
            label, img = panels[idx]
            ax.imshow(_ensure_rgb_u8(img))
            ax.set_title(label, fontsize=11, fontweight="bold")
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def auto_pick_edge_zoom_box(
    alpha_canvas: np.ndarray,
    box_size: int = 200,
) -> tuple[int, int, int, int]:
    """Memilih kotak zoom otomatis di wilayah tepi objek (bagian dengan banyak nilai semi-transparan)."""
    h, w = alpha_canvas.shape
    half = box_size // 2

    # Cari area dengan kepadatan piksel semi-transparan tertinggi (0.05 < alpha < 0.95)
    edge_map = ((alpha_canvas > 0.05) & (alpha_canvas < 0.95)).astype(np.float32)
    if edge_map.sum() < 10:
        # Fallback ke gradien alpha
        gx = cv2.Sobel(alpha_canvas.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(alpha_canvas.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        edge_map = np.hypot(gx, gy)

    k = min(box_size, h, w)
    density = cv2.boxFilter(edge_map, ddepth=-1, ksize=(max(3, k // 2), max(3, k // 2)))
    cy, cx = np.unravel_index(int(np.argmax(density)), density.shape)

    x1 = int(np.clip(cx - half, 0, max(0, w - box_size)))
    y1 = int(np.clip(cy - half, 0, max(0, h - box_size)))
    x2 = min(w, x1 + box_size)
    y2 = min(h, y1 + box_size)
    return x1, y1, x2, y2


def save_zoom_comparison(
    panels: Sequence[tuple[str, np.ndarray]],
    zoom_box: tuple[int, int, int, int],
    output_path: str | Path,
    title: str = "Potongan Zoom Wilayah Kritis",
) -> None:
    """Menyimpan potongan zoom berdampingan pada kotak (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = zoom_box
    n = len(panels)
    if n == 0:
        return

    fig, axes = plt.subplots(2, n, figsize=(4.0 * n, 7.6))
    if n == 1:
        axes = axes.reshape(2, 1)

    for idx, (label, img) in enumerate(panels):
        rgb = _ensure_rgb_u8(img).copy()
        # Baris atas: gambar penuh dengan kotak merah menandai area zoom
        marked = rgb.copy()
        cv2.rectangle(marked, (x1, y1), (x2, y2), (255, 40, 40), 3)
        axes[0, idx].imshow(marked)
        axes[0, idx].set_title(label, fontsize=11, fontweight="bold")
        axes[0, idx].axis("off")

        # Baris bawah: crop zoom
        crop = rgb[y1:y2, x1:x2]
        axes[1, idx].imshow(crop)
        axes[1, idx].set_title(f"Zoom ({x2 - x1}x{y2 - y1})", fontsize=10)
        axes[1, idx].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_ablation_plot(
    x_values: Sequence[float | str],
    series: dict[str, Sequence[float]],
    xlabel: str,
    ylabel: str,
    title: str,
    output_path: str | Path,
) -> None:
    """Menyimpan grafik garis untuk ablation study."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    x_idx = np.arange(len(x_values))

    for name, ys in series.items():
        ax.plot(x_idx, ys, marker="o", linewidth=2.2, markersize=7, label=name)
        for xi, yi in zip(x_idx, ys):
            if np.isfinite(yi):
                ax.annotate(
                    f"{yi:.2f}",
                    (xi, yi),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=8.5,
                )

    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(v) for v in x_values])
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(frameon=True)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def export_blind_survey_pack(
    case_id: str,
    method_images: dict[str, np.ndarray],
    output_dir: str | Path,
    seed: int = 47,
) -> dict[str, str]:
    """Membuat gambar dengan urutan acak (A, B, C, ...) untuk survei subyektif >= 5 responden.

    Menyimpan lembar perbandingan tanpa nama metode dan file kunci jawaban JSON terpisah.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    methods = list(method_images.keys())
    order = rng.permutation(len(methods))
    labels = [chr(ord("A") + i) for i in range(len(methods))]

    answer_key: dict[str, str] = {}
    panels: list[tuple[str, np.ndarray]] = []
    for lbl, idx in zip(labels, order):
        m_name = methods[int(idx)]
        answer_key[lbl] = m_name
        panels.append((f"Opsi {lbl}", method_images[m_name]))

    save_comparison_grid(
        panels=panels,
        output_path=out / f"survey_{case_id}.png",
        title=f"Pilih hasil paling realistis (Kasus {case_id})",
        cols=min(4, len(panels)),
    )

    with open(out / f"survey_{case_id}_key.json", "w", encoding="utf-8") as f:
        json.dump(answer_key, f, indent=2)

    return answer_key
