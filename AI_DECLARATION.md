# AI Usage Declaration

- Nama: Marvel Mahanara
- NRP: 5054241047
- Track: Track M (Matting & Compositing)

## Daftar Penggunaan AI

| Alat | Tujuan | Prompt Utama | Bagian dari AI | Yang Anda Ubah |
| --- | --- | --- | --- | --- |
| Gemini (Antigravity) | Pahami konteks tugas, rubrik Track M, dan alur materi | "Bantu aku memahami konteks tugas CPMK-4 Visi Komputer Track M, syarat 10 pasang foto (NRP, tanggal, EXIF, GT), dan alur Closed-Form Matting, Lab harmonization, Poisson blending, serta metrik PSNR/SSIM/LPIPS." | Merangkum syarat dataset 10 pasang foto, alur metode, dan metrik evaluasi | Menyesuaikan rencana foto dan urutan kerja dengan kondisi alat di kos |
| Gemini (Antigravity) | Membantu menyusun struktur kode pipeline, skrip evaluasi, dan debugging | "Kerjakan kerangka pipeline Track M, run_all.py, demo.py, lalu aktifkan LPIPS dan perbaiki format eps serta ablation kedua crop GT." | Modul di `src/`, `tools/create_trimap.py`, `run_all.py`, dan `demo.py` | Menguji ulang foto acuan, mengecek pergeseran kamera `kasus_01`, memilih backend stabil `scipy_cf` saat `pymatting` hang di Numba JIT, dan menyelaraskan konfigurasi `data/manifest.json` |

## Contoh Saran AI yang Salah atau Kurang Tepat

1. **Saran AI yang salah atau kurang tepat**: AI sempat menyarankan memakai *beanie* rajut sebagai objek utama untuk foto acuan Ground Truth (`kasus_01`), padahal kain yang lentur mudah berubah lipatan dan siluetnya setiap kali ditaruh ulang sehingga sulit dicocokkan piksel per piksel terhadap foto *foreground*.
2. **Cara mendeteksi**: Membandingkan bentuk fisik objek saat persiapan foto acuan, karena siluet kain rajut gampang bergeser dibanding benda kaku, padahal evaluasi PSNR/SSIM butuh bentuk dan posisi yang konsisten.
3. **Cara memperbaiki**: Mengganti objek acuan Ground Truth menjadi satu benda kaku (**mug kuning**, `foto_09_ref_mug_di_meja.jpg`) supaya siluet dan skalanya lebih stabil saat dibandingkan dengan hasil komposit.