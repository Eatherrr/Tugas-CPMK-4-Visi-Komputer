# AI Usage Declaration

- Nama: Marvel Mahanara
- NRP: 5054241047
- Track: Track M (Matting & Compositing)

## Daftar Penggunaan AI

| Alat | Tujuan | Prompt Utama | Bagian dari AI | Yang Anda Ubah |
| --- | --- | --- | --- | --- |
| Gemini | Pahami konteks tugas, rubrik Track M, dan alur materi | "Bantu aku memahami konteks tugas CPMK-4 Visi Komputer Track M, syarat 10 pasang foto (NRP, tanggal, EXIF, GT), dan alur Closed-Form Matting, Lab harmonization, Poisson blending, serta metrik PSNR/SSIM/LPIPS." | Merangkum syarat dataset 10 pasang foto, alur metode, dan metrik evaluasi | Menyesuaikan rencana foto dan urutan kerja dengan kondisi alat di kos |
| Gemini | Cek kelayakan foto foreground, background, dan pasangan GT | "Kalo pake tisu gmn", "What if foto dinding pake flash hp", "Sudut kamar?", "Texture", "Yg 10, 1 benda aja kh" | Memberi masukan soal pemisahan tepi halus (tisu 1-lapis), variasi pencahayaan, potensi color bleeding, dan keselarasan kamera untuk GT | Memilih sendiri objek/spot di kos dan foto ulang bagian yang kurang bersih (tisu ke meja kayu, mug ke tembok putih, dinding hangat dirapikan, serta foto ulang pasangan GT) |
| AI Coding Assistant | Bantu debugging pipeline, aktivasi LPIPS, dan rapikan output tabel | "Diagnosa kasus_01 (BG vs REF), aktifkan torch/lpips, perbaiki format kolom eps di summary.md, tambah crop_02_tisu di ablation eps, lalu run ulang run_all.py" | Membantu setup LPIPS, perbaikan format ilmiah `eps`, penambahan `crop_02_tisu` ke ablation, dan pembaruan `README.md` | Mengecek langsung hasil angka/gambar di `results/`, mengatur parameter dataset sendiri, dan mengisi `HIPOTESIS.md`, `AI_DECLARATION.md`, serta survei responden secara terpisah |

## Contoh Saran AI yang Salah atau Kurang Tepat

1. **Saran AI yang salah atau kurang tepat**: AI sempat menyarankan memakai *beanie* rajut sebagai objek utama untuk foto acuan Ground Truth (`kasus_01`), padahal kain yang lentur mudah berubah lipatan dan siluetnya setiap kali ditaruh ulang sehingga sulit dicocokkan piksel per piksel terhadap foto *foreground*.
2. **Cara mendeteksi**: Membandingkan bentuk fisik objek saat persiapan foto acuan, karena siluet kain rajut gampang bergeser dibanding benda kaku, padahal evaluasi PSNR/SSIM butuh bentuk dan posisi yang konsisten.
3. **Cara memperbaiki**: Mengganti objek acuan Ground Truth menjadi satu benda kaku (**mug kuning**, `foto_09_ref_mug_di_meja.jpg`) supaya siluet dan skalanya lebih stabil saat dibandingkan dengan hasil komposit.