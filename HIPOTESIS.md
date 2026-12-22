# Hipotesis Eksperimen (Track M: Matting & Compositing)

- Nama: Marvel Mahanara
- NRP: 5054241047
- Tanggal ditulis: 22 Desember 2026 (sebelum pengambilan data dan sebelum eksperimen dijalankan)

## 1. Prediksi Perbandingan Metode Blending

1. **Kasus tepi halus (rambut, daun, bulu, atau kain tipis)**
   - Prediksi: **Alpha blending dengan alpha matte dari Closed-Form Matting** akan lebih unggul secara visual dibanding Poisson blending (`cv2.NORMAL_CLONE`).
   - Alasannya: Closed-Form Matting menghasilkan nilai alpha kontinu di rentang 0 sampai 1, sehingga detail helai tipis yang semi-transparan masih bisa dipertahankan. Sebaliknya, `cv2.seamlessClone` memakai mask biner (0 atau 255). Bagian tepi yang berlubang kecil atau semi-transparan mau tidak mau ikut masuk ke dalam mask biner atau justru terpotong, sehingga rentan muncul halo atau warna background lama yang ikut terbawa.

2. **Kasus perbedaan pencahayaan nyata (indoor ke outdoor, siang ke malam)**
   - Prediksi: **Poisson blending (`cv2.NORMAL_CLONE`)** akan menyatu lebih mulus di sekitar batas potongan dibanding alpha blending biasa tanpa harmonization, tetapi rawan mengalami color bleeding apabila warna background target terlalu kuat (misalnya langit biru pekat atau lampu malam kekuningan) karena penyelesaian persamaan Poisson memaksa nilai batas mengikuti piksel background dan menyebarkannya ke dalam objek.
   - Prediksi untuk **Alpha blending + Harmonization CIE Lab**: penambahan pencocokan mean dan deviasi standar di ruang Lab akan menurunkan selisih warna global (Delta-E) antara foreground dan background secara drastis tanpa merusak tepi halus hasil matting. Namun, karena statistik dihitung secara global pada seluruh foreground, objek dengan warna dominan tertentu bisa ikut berubah rona kalau background punya warna sangat kontras.

## 2. Prediksi Pengaruh Parameter (Ablation)

1. **Radius feathering (`feather_radius`) pada Alpha Blending**
   - Nilai `0` akan mempertahankan ketajaman tepi paling baik, tapi kalau trimap atau alpha matte sedikit kasar, batas tempelan akan terlihat seperti potongan stiker.
   - Nilai kecil (`3` sampai `7`) kemungkinan memberi kompromi paling pas antara halus dan tajam.
   - Nilai besar (`15` sampai `25`) akan membuat tepi objek tampak kabur dan menimbulkan efek ghosting (background tembus ke bagian tepi objek).

2. **Kekuatan harmonization (`strength`) di ruang Lab**
   - Menaikkan `strength` dari `0.0` ke `1.0` akan menurunkan selisih mean dan std Lab (Delta-E) secara monoton menuju nol.
   - Meski begitu, secara persepsi visual dan LPIPS/PSNR terhadap foto acuan, nilai `1.0` belum tentu selalu paling natural. Nilai menengah (`0.5` sampai `0.75`) kemungkinan terasa lebih wajar karena masih mempertahankan warna asli objek sambil tetap beradaptasi dengan pencahayaan baru.

3. **Regularisasi `eps` pada Closed-Form Matting**
   - Nilai `eps` yang terlalu kecil (`1e-8`) berisiko membuat matriks kovarians lokal kurang stabil di area warna polos, sedangkan `eps` yang terlalu besar (`1e-4`) akan melemahkan asumsi color line sehingga alpha matte menjadi terlalu halus/kabur dan nilai SAD serta MSE di wilayah unknown meningkat. Nilai sekitar `1e-7` hingga `1e-6` diprediksi memberi SAD dan MSE paling rendah.

## 3. Perbandingan Hipotesis vs Hasil

- **Ringkasan hasil pada kasus tepi halus:**
  - Di 2 crop GT 200x200 (Closed-Form Matting `scipy_cf`, `eps = 1e-07`), error di area unknown tergolong rendah: `crop_01_beanie` dapat **SAD 0,4850 / MSE 0,0608**, sedangkan `crop_02_tisu` dapat **SAD 0,2899 / MSE 0,0022**.
  - Secara visual, alpha kontinu jauh lebih rapi buat jaga serat beanie (`kasus_02`), celah sapu lidi (`kasus_03`), dan tepi tisu 1-lapis (`kasus_04`) dibanding `NORMAL_CLONE` yang pakai mask biner.
  - Tahap matting paling makan waktu (**2,43–3,11 detik/foto**, paling lama di `kasus_04` 3,11 detik), jauh lebih lama dibanding harmonization (0,10–0,15 detik), alpha blending (0,05–0,08 detik), dan Poisson (0,02–0,05 detik).

- **Ringkasan hasil pada kasus beda pencahayaan:**
  - Lab harmonization menurunkan selisih warna (Delta-E) jauh banget di semua kasus beda cahaya:
    - `kasus_02` (beanie -> dinding hangat): Delta-E **68,32 -> 2,41** (`diff_mean_L` 66,73 -> 2,14).
    - `kasus_03` (sapu lidi -> sudut gelap): Delta-E **89,64 -> 2,22** (`diff_mean_L` 88,28 -> 1,96).
    - `kasus_05` (botol -> dinding hangat): Delta-E **47,42 -> 2,12** (`diff_mean_L` 37,39 -> 0,11).
  - Di `kasus_01` (dibanding foto GT), metode tanpa harmonization justru sedikit unggul di semua metrik: **`poisson_normal` (PSNR 16,46 dB / SSIM 0,6987 / LPIPS 0,4051)** dan **`alpha_feather` (16,35 dB / 0,6974 / 0,4081)**, dibanding versi harmonization penuh (`16,08–16,09 dB / SSIM ~0,69 / LPIPS 0,4088–0,4111`).

- **Evaluasi ketepatan hipotesis:**
  - **Sesuai:** Alpha kontinu lebih rapi di tepi halus. Di ablation `strength` (`kasus_01`), makin tinggi `strength` (0,0 -> 1,0), Delta-E turun dari **48,26 -> 2,88**, tapi PSNR ikut turun (**16,35 -> 16,09 dB**). Menariknya, **LPIPS paling bagus (terendah) ada di `strength = 0,25` (0,4075) dan `0,50` (0,4077)**, lalu memburuk lagi di `1,0` (0,4111), cocok dengan prediksi bahwa kekuatan menengah terasa lebih natural.
  - **Sesuai sebagian (ablation `eps`):** Di `crop_01_beanie`, `1e-07` memang paling rendah SAD-nya (**0,4850**). Tapi di `crop_02_tisu`, SAD justru paling rendah di **`1e-05` (0,2029 / MSE 0,0011)**, sedikit lebih besar dari perkiraan awal (`1e-07`–`1e-06`), kemungkinan karena tekstur tisu lebih seragam dan halus.
  - **Meleset (ablation `feather_radius` & skor GT):** Di `kasus_01`, `edge_gradient_mean` malah naik dari **129,61 (`r=0`)** ke puncak **146,15 (`r=15`)** lalu `144,19` (`r=25`), bukan turun terus seperti prediksi, karena pita tepi yang melebar ikut kena batas kontras meja/jendela (PSNR & LPIPS sendiri hampir flat di ~16,09 dB / ~0,410). Skor PSNR `kasus_01` juga mentok di ~16 dB karena beda *auto-exposure*/geseran tipis antar jepretan meja kosong dan GT, plus komposit tidak punya bayangan di bawah mug.

- **Analisis 3 kasus gagal:**
  1. **Botol bening (`kasus_05` ke dinding hangat):** Plastik bening mantulin tembok putih aslinya, jadi asumsi *color line* gagal. Badan botol hasil matting jadi agak keruh/bawa sisa warna putih, dan pas di-harmonize warna botol sama tutupnya ikut kusam. *Usulan perbaikan:* tandai bagian badan botol yang tembus pandang sebagai area unknown atau pakai pendekatan *refractive/transparent matting* serta gunakan Poisson blending untuk mempertahankan gradien pantulan plastik.
  2. **Warna mug ketarik & tanpa bayangan (`kasus_01` mug kuning ke meja jendela):** `strength = 1,0` narik `diff_mean_b` dari **45,68 -> 0,21**, bikin warna kuning mug malah pucat/kecokelatan kayak meja. Karena tidak ada bayangan kontak di bawah mug seperti di foto GT, mug kelihatan agak ngambang. *Usulan perbaikan:* turunkan `strength` ke kisaran `0,25` sampai `0,50` (atau hanya cocokkan kanal luminans `L` tanpa memaksa kanal warna `a, b`), serta tambahkan bayangan kontak (*contact shadow*) di dasar mug.
  3. **Color bleeding & kontras kurang natural (`kasus_04` tisu ke motif koi & `kasus_03` sapu lidi ke sudut gelap):** Di `kasus_04`, `NORMAL_CLONE` bikin warna merah koi bocor ke tisu putih karena syarat batas Dirichlet memaksa tepi mengikuti warna latar merah. Di `kasus_03`, beda terang terlalu ekstrem (`diff_mean_L` 88,28), jadi celah lidi menyisakan halo tipis dan harmonization global bikin selisih kontras (`diff_std_L`) malah naik dari **1,13 -> 4,04** (pola sama di `kasus_02`: 3,45 -> 6,93). *Usulan perbaikan:* pakai alpha blending berbasis alpha matte untuk tepi tipis di atas latar berwarna pekat, dan batasi rasio skala deviasi standar (*clamping* lebih ketat) pada harmonization Lab supaya kontras objek tidak ikut berubah ekstrem.

