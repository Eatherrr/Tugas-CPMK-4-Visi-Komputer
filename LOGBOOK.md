# Logbook Pengerjaan Tugas CPMK 4

- Nama: Marvel Mahanara
- NRP: 5054241047
- Track: Track M (Matting & Compositing)

| Tanggal | Apa yang Dicoba | Hasil Singkat | Keputusan Berikutnya |
| --- | --- | --- | --- |
| 2026-12-22 | Menghitung penugasan dari 3 digit terakhir NRP (047), merancang struktur proyek, menulis hipotesis awal, dan membangun pipeline kode (`matting.py`, `blending.py`, `harmonization.py`, `metrics.py`, `visualize.py`, `run_all.py`, `demo.py`, `create_trimap.py`). | Seluruh modul selesai dibuat dan diverifikasi lewat `--smoke-test` dengan data sintetis sementara. Semua keluaran (grid, zoom, grafik ablation, tabel metrik) berhasil terbentuk tanpa error. | Mengambil minimal 10 foto asli beserta frame NRP (dengan EXIF utuh), termasuk minimal 2 foto tepi halus, 2 pasang beda pencahayaan, dan 1 foto acuan di lokasi target. |
| 2026-12-23 | Mengumpulkan 10 foto asli beserta 10 frame NRP (beanie rajut, sapu lidi, tisu sobek, mug kuning, botol bening, 4 latar berbeda pencahayaan, dan 1 foto acuan mug di meja), memverifikasi EXIF, membuat trimap serta 2 crop GT 200x200, lalu menjalankan `python run_all.py`. | Pengecekan EXIF lulus (10/10 foto personal, 10/10 frame NRP, Xiaomi REDMI Note 15 Pro 5G). Seluruh 5 kasus eksperimen, 3 ablation study, tabel metrik, grid, zoom, kolase, dan paket survei responden berhasil dihasilkan. | Mengambil ulang 4 foto meja & acuan mug agar orientasi sejajar, mengaktifkan LPIPS, dan memperluas ablation `eps` ke kedua crop GT. |
| 2026-12-23 | Memperbarui 4 foto `kasus_01` (BG + GT landscape sejajar), mengaktifkan metrik LPIPS (`torch` + `lpips`), mengunci backend matting ke `scipy_cf`, memperbaiki format notasi ilmiah `eps` serta ablation `crop_02_tisu_200x200`, lalu melengkapi perbandingan hipotesis vs hasil, analisis 3 kasus gagal, dan deklarasi AI. | `LPIPS aktif: True` terisi di semua tabel, `ablation_matting_eps.csv` mencakup kedua crop GT, dan seluruh dokumen repo (`README.md`, `HIPOTESIS.md`, `LOGBOOK.md`, `AI_DECLARATION.md`) selesai dirapikan. | Merekap voting minimal 5 responden dari `results/survey/`, menyusun slide presentasi `IF_PPT_Template_1` (.pptx & .pdf), dan merekam video demo maksimal 8 menit. |
