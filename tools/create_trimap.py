"""Alat bantu interaktif (OpenCV) untuk membuat trimap manual sendiri.

Nilai trimap:
  255 (Putih)   = Foreground pasti (FG)
  128 (Abu-abu) = Unknown (area tepi rambut/bulu/daun/transisi)
  0   (Hitam)   = Background pasti (BG)

Kontrol keyboard saat jendela terbuka:
  1 : Kuas Foreground (Putih / 255)
  2 : Kuas Unknown    (Abu-abu / 128)
  3 : Kuas Background (Hitam / 0)
  + / = : Perbesar ukuran kuas
  - : Perkecil ukuran kuas
  u : Undo goresan terakhir
  s : Simpan trimap ke path output
  q / ESC : Keluar

Contoh:
  python tools/create_trimap.py --image data/raw/fg_01.jpg --output data/trimaps/fg_01_trimap.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Pembuat trimap manual interaktif")
    parser.add_argument("--image", required=True, help="Path foto foreground asli")
    parser.add_argument("--output", default=None, help="Path simpan trimap PNG")
    parser.add_argument("--max-display", type=int, default=900, help="Batas tampilan jendela agar muat di layar")
    args = parser.parse_args()

    img_path = Path(args.image)
    out_path = Path(args.output) if args.output else Path("data/trimaps") / f"{img_path.stem}_trimap.png"

    orig = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if orig is None:
        raise FileNotFoundError(f"Gagal membuka gambar: {img_path}")

    orig_h, orig_w = orig.shape[:2]
    scale = min(1.0, args.max_display / max(orig_h, orig_w))
    disp_w = int(round(orig_w * scale))
    disp_h = int(round(orig_h * scale))
    disp_img = cv2.resize(orig, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

    # Mulai dari kanvas background (0) agar tinggal mewarnai objek dan tepinya
    trimap = np.zeros((disp_h, disp_w), dtype=np.uint8)
    history: list[np.ndarray] = []

    state = {"drawing": False, "label": 255, "radius": 16}

    def render() -> np.ndarray:
        overlay = disp_img.copy()
        color_mask = np.zeros_like(disp_img)
        color_mask[trimap == 255] = (60, 230, 60)    # Hijau = FG
        color_mask[trimap == 128] = (0, 220, 255)    # Kuning = Unknown
        painted = trimap > 0
        overlay[painted] = cv2.addWeighted(disp_img[painted], 0.55, color_mask[painted], 0.45, 0)

        mode_name = {255: "FG (1)", 128: "UNKNOWN (2)", 0: "BG (3)"}[state["label"]]
        cv2.putText(
            overlay,
            f"Mode: {mode_name} | Kuas: {state['radius']}px | [s] Simpan | [u] Undo | [q] Keluar",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return overlay

    def on_mouse(event: int, x: int, y: int, flags: int, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            history.append(trimap.copy())
            if len(history) > 20:
                history.pop(0)
            state["drawing"] = True
            cv2.circle(trimap, (x, y), state["radius"], state["label"], -1)
        elif event == cv2.EVENT_MOUSEMOVE and state["drawing"]:
            cv2.circle(trimap, (x, y), state["radius"], state["label"], -1)
        elif event == cv2.EVENT_LBUTTONUP:
            state["drawing"] = False

    win_name = "Trimap Editor (Track M)"
    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, on_mouse)

    while True:
        cv2.imshow(win_name, render())
        key = cv2.waitKey(20) & 0xFF
        if key == ord("1"):
            state["label"] = 255
        elif key == ord("2"):
            state["label"] = 128
        elif key == ord("3"):
            state["label"] = 0
        elif key in (ord("+"), ord("=")):
            state["radius"] = min(100, state["radius"] + 4)
        elif key == ord("-"):
            state["radius"] = max(2, state["radius"] - 4)
        elif key == ord("u") and history:
            trimap[:] = history.pop()
        elif key == ord("s"):
            out_path.parent.mkdir(parents=True, exist_ok=True)
            full_trimap = cv2.resize(trimap, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(out_path), full_trimap)
            print(f"Trimap tersimpan ke: {out_path.resolve()}")
        elif key in (ord("q"), 27):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
