# Tugas CPMK 4 Visi Komputer (EA234503)

- Nama: Marvel Mahanara
- NRP: 5054241047
- Mata Kuliah: EA234503 Visi Komputer, Departemen Teknik Informatika ITS

## 1. Perhitungan Penugasan Berbasis NRP

Dari 3 digit terakhir NRP **5054241047**, didapat `D3 = 0`, `D2 = 4`, `D1 = 7`.

| Digit | Nilai | Aturan | Hasil Penugasan |
| --- | --- | --- | --- |
| D1 | 7 | Ganjil | **Track M: Matting & Compositing** |
| D2 | 4 | 4 mod 3 = 1 | Metode blending kedua: **Poisson blending (`cv2.NORMAL_CLONE`)** |
| D3 | 0 | 0 mod 2 = 0 | Variasi matting: **Closed-Form Matting (Levin et al. 2008, backend default `scipy_cf` dengan opsi `pymatting`) memakai trimap buatan sendiri** |

Ringkasan metode yang dikerjakan di repo ini:
1. Ekstraksi alpha matte dengan Closed-Form Matting (backend aktif `scipy_cf` berbasis Matting Laplacian `scipy.sparse`) memakai trimap manual.
2. Baseline compositing: Alpha blending dengan feathering (`C = alpha * F + (1 - alpha) * B`).
3. Metode pembanding wajib: Poisson blending menggunakan `cv2.seamlessClone` mode `cv2.NORMAL_CLONE`.
4. Color harmonization: pencocokan mean dan deviasi standar per kanal di ruang warna CIE Lab.

## 2. Struktur Repositori

```text
.
├── data/
│   ├── raw/                  # Minimal 10 foto asli + frame pendamping _nrp (EXIF utuh)
│   ├── trimaps/              # Trimap buatan sendiri (0=BG, 128=Unknown, 255=FG)
│   ├── gt_crops/             # Minimal 2 crop 200x200 beranotasi manual untuk SAD & MSE
│   ├── reference/            # Minimal 1 foto acuan (objek dipotret langsung di lokasi target)
│   └── manifest.example.json # Contoh daftar pasangan eksperimen
├── src/
│   ├── matting.py            # Closed-Form Matting (default scipy_cf berbasis scipy.sparse, opsi pymatting)
│   ├── blending.py           # Alpha blending (feathering) dan Poisson NORMAL_CLONE
│   ├── harmonization.py      # Pencocokan mean & std per kanal CIE Lab
│   ├── metrics.py            # SAD, MSE, PSNR, SSIM, LPIPS, selisih Lab, runtime
│   ├── visualize.py          # Grid perbandingan, zoom tepi, grafik ablation, paket survei
│   └── exif_check.py         # Cek jumlah foto, pasangan frame NRP, dan EXIF
├── tools/
│   └── create_trimap.py      # Tool kuas interaktif (OpenCV) untuk gambar trimap sendiri
├── run_all.py                # Satu perintah untuk mereproduksi semua tabel dan gambar
├── demo.ipynb                # Notebook interaktif untuk live demo dan video demo
├── HIPOTESIS.md              # Hipotesis sebelum eksperimen (dan tempat perbandingan hasil)
├── LOGBOOK.md                # Catatan progres pengerjaan
├── AI_DECLARATION.md         # Deklarasi penggunaan AI
└── requirements.txt          # Daftar pustaka Python
```

## 3. Instalasi

Disarankan memakai virtual environment Python 3.10+.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Catatan: `torch` dan `lpips` dipakai untuk menghitung metrik LPIPS. Kalau belum terpasang, pipeline tetap berjalan dan kolom LPIPS akan ditandai `N/A`.

## 4. Cara Menjalankan

### A. Menjalankan seluruh eksperimen (Reproducibility)

1. Taruh minimal 10 foto asli beserta frame NRP pendamping di `data/raw/` (lihat `data/raw/README.md`).
2. Buat trimap manual untuk tiap foto foreground:
   ```bash
   python tools/create_trimap.py --image data/raw/foto_01_fg_rambut.jpg --output data/trimaps/foto_01_fg_rambut_trimap.png
   ```
3. Salin `data/manifest.example.json` menjadi `data/manifest.json` lalu sesuaikan nama file fotonya.
4. Jalankan satu perintah untuk menghasilkan semua tabel, grid, potongan zoom, grafik ablation, dan paket survei responden:
   ```bash
   python run_all.py
   ```
   Semua hasil keluar di folder `results/`.

Untuk mengecek kode berjalan normal sebelum foto asli dimasukkan, bisa jalankan uji cepat dengan data sintetis sementara (disimpan di `_smoke_test_tmp/` dan tidak ikut ter-commit):
```bash
python run_all.py --smoke-test
```

### B. Cek kelengkapan data personal & EXIF

```bash
python -m src.exif_check
```

### C. Live Demo Unseen Input

Demo dijalankan secara interaktif lewat notebook **`demo.ipynb`**. Di Cell Konfigurasi, kamu bisa langsung isi path `FG_PATH`, `BG_PATH`, `TRIMAP_PATH` atau set `USE_FILE_PICKER = True` untuk memilih 3 file foto dan mask lewat File Explorer, lalu **Run All** agar semua hasil tampil langsung inline.

Parameter yang bisa langsung diubah saat demo di `demo.ipynb`:
- `FEATHER_RADIUS`: radius Gaussian blur pada alpha matte (piksel)
- `HARMONIZE` dan `HARMONIZE_STRENGTH`: aktifkan dan atur kekuatan harmonization Lab (0.0 sampai 1.0)
- `EPS`: nilai regularisasi Closed-Form Matting (default `1e-7`)
- `DILATE_PX`: pelebaran mask Poisson dalam piksel (default `2`)
- `AUTO_TRIMAP_BAND`: otomatis membuat pita unknown kalau input dari dosen berupa mask biner 0/255

## 5. Pernyataan Izin Foto dan Catatan Pengambilan Data

- [x] Seluruh foto di `data/raw/` dipotret sendiri di lingkungan pribadi menggunakan Xiaomi REDMI Note 15 Pro 5G dengan metadata EXIF utuh.
- [x] Tidak terdapat orang lain di dalam seluruh foto (semua foto berupa objek benda pribadi dan latar ruangan).
- Catatan waktu pemotretan: sesi pengambilan foto berlangsung dalam satu rangkaian dari malam 22 Desember 2026 hingga dini hari 23 Desember 2026, sehingga beberapa frame pendamping yang dipotret lewat tengah malam masih memakai kertas bertanggal 22/12/2026 sesuai awal sesi.
