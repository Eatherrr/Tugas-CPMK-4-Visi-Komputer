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

