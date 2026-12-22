"""Pengecekan kelengkapan data personal di data/raw/.

Memverifikasi ketentuan tugas:
1. Minimal 10 foto asli yang dipotret sendiri
2. Tiap foto punya 1 frame pendamping NRP (berakhiran _nrp)
3. File menyimpan metadata EXIF yang utuh (tidak terhapus aplikasi pesan)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import ExifTags, Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".webp", ".tif", ".tiff"}


def inspect_exif(image_path: Path) -> dict[str, Any]:
    """Membaca metadata EXIF utama dari sebuah file citra."""
    info: dict[str, Any] = {
        "file": image_path.name,
        "has_exif": False,
        "make": "",
        "model": "",
        "datetime": "",
        "width": 0,
        "height": 0,
    }
    try:
        with Image.open(image_path) as img:
            info["width"], info["height"] = img.size
            exif = img.getexif()
            if exif and len(exif) > 0:
                info["has_exif"] = True
                tag_map = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.items()}
                info["make"] = str(tag_map.get("Make", "")).strip()
                info["model"] = str(tag_map.get("Model", "")).strip()
                info["datetime"] = str(tag_map.get("DateTimeOriginal", tag_map.get("DateTime", ""))).strip()
    except Exception as exc:
        info["error"] = str(exc)
    return info


def check_raw_dataset(raw_dir: str | Path) -> dict[str, Any]:
    """Memeriksa jumlah foto personal, keberadaan frame NRP, dan EXIF utuh."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        return {
            "exists": False,
            "personal_photos": [],
            "nrp_frames": [],
            "external_photos": [],
            "missing_nrp_for": [],
            "missing_exif": [],
            "passed": False,
        }

    all_files = sorted(
        p for p in raw_path.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )

    personal = []
    nrp_frames = []
    external = []

    for p in all_files:
        stem = p.stem.lower()
        if stem.startswith("ext_"):
            external.append(p)
        elif stem.endswith("_nrp"):
            nrp_frames.append(p)
        else:
            personal.append(p)

    nrp_bases = {p.stem[:-4].lower() for p in nrp_frames}
    missing_nrp = [p.name for p in personal if p.stem.lower() not in nrp_bases]

    exif_records = [inspect_exif(p) for p in personal + nrp_frames]
    missing_exif = [rec["file"] for rec in exif_records if not rec["has_exif"]]

    passed = (len(personal) >= 10) and (len(missing_nrp) == 0) and (len(missing_exif) == 0)

    return {
        "exists": True,
        "personal_count": len(personal),
        "nrp_frame_count": len(nrp_frames),
        "external_count": len(external),
        "missing_nrp_for": missing_nrp,
        "missing_exif": missing_exif,
        "exif_records": exif_records,
        "passed": passed,
    }


if __name__ == "__main__":
    report = check_raw_dataset(Path(__file__).resolve().parent.parent / "data" / "raw")
    print(f"Jumlah foto personal : {report.get('personal_count', 0)} (minimal 10)")
    print(f"Jumlah frame NRP     : {report.get('nrp_frame_count', 0)}")
    print(f"Jumlah data eksternal: {report.get('external_count', 0)}")
    if report.get("missing_nrp_for"):
        print("Belum ada frame _nrp :", ", ".join(report["missing_nrp_for"]))
    if report.get("missing_exif"):
        print("EXIF kosong/hilang   :", ", ".join(report["missing_exif"]))
    print(f"Status kelengkapan   : {'LULUS' if report['passed'] else 'BELUM LENGKAP'}")
