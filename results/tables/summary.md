# Ringkasan Hasil Eksperimen Track M (NRP 5054241047)

- Perangkat: Windows 10 (Intel64 Family 6 Model 154 Stepping 3, GenuineIntel), Python 3.10.11
- LPIPS aktif: True
- Seed acak: 47

## 1. Waktu Proses per Citra (detik)

| case_id | tags | backend | matting_s | harm_s | alpha_s | poisson_s |
| --- | --- | --- | --- | --- | --- | --- |
| kasus_01_mug_di_meja_ref | acuan_gt | scipy_cf | 2.5751 | 0.1022 | 0.0554 | 0.0222 |
| kasus_02_beanie_tepi_halus | tepi_halus,beda_cahaya | scipy_cf | 2.4803 | 0.1045 | 0.0574 | 0.0396 |
| kasus_03_sapulidi_tepi_halus | tepi_halus,beda_cahaya | scipy_cf | 2.4284 | 0.1058 | 0.0594 | 0.0483 |
| kasus_04_tisu_tepi_halus | tepi_halus | scipy_cf | 3.1097 | 0.1458 | 0.0787 | 0.0467 |
| kasus_05_botol_transparan | transparan,beda_cahaya | scipy_cf | 2.8050 | 0.1034 | 0.0541 | 0.0327 |

## 2. Selisih Statistik Warna CIE Lab (Sebelum vs Sesudah Harmonization)

| case_id | delta_e_before | delta_e_after | diff_mean_L_before | diff_mean_L_after | diff_std_L_before | diff_std_L_after | diff_mean_a_before | diff_mean_a_after | diff_mean_b_before | diff_mean_b_after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kasus_01_mug_di_meja_ref | 48.2456 | 2.8830 | 15.4901 | 2.8713 | 25.2236 | 6.6266 | 1.0133 | 0.1560 | 45.6801 | 0.2078 |
| kasus_02_beanie_tepi_halus | 68.3177 | 2.4088 | 66.7263 | 2.1388 | 3.4486 | 6.9250 | 2.3992 | 0.9319 | 14.4619 | 0.5997 |
| kasus_03_sapulidi_tepi_halus | 89.6376 | 2.2237 | 88.2765 | 1.9639 | 1.1307 | 4.0372 | 3.1696 | 0.6456 | 15.2355 | 0.8194 |
| kasus_04_tisu_tepi_halus | 41.3891 | 1.6596 | 30.8164 | 1.1723 | 31.3954 | 9.2099 | 18.2478 | 0.7959 | 20.7467 | 0.8641 |
| kasus_05_botol_transparan | 47.4181 | 2.1205 | 37.3897 | 0.1058 | 10.7893 | 1.0771 | 18.8031 | 0.5197 | 22.2920 | 2.0531 |

## 3. Metrik Citra Komposit terhadap Foto Acuan (PSNR, SSIM, LPIPS)

| case_id | method | psnr | ssim | lpips |
| --- | --- | --- | --- | --- |
| kasus_01_mug_di_meja_ref | alpha_feather | 16.3507 | 0.6974 | 0.4081 |
| kasus_01_mug_di_meja_ref | alpha_feather_harm | 16.0855 | 0.6919 | 0.4111 |
| kasus_01_mug_di_meja_ref | poisson_normal | 16.4614 | 0.6987 | 0.4051 |
| kasus_01_mug_di_meja_ref | poisson_normal_harm | 16.0847 | 0.6944 | 0.4088 |

## 4. Evaluasi Alpha Matte pada Wilayah Unknown (SAD, MSE)

| crop_id | backend | eps | sad | mse | unknown_pixels |
| --- | --- | --- | --- | --- | --- |
| crop_01_beanie_200x200 | scipy_cf | 1e-07 | 0.4850 | 0.0608 | 5743 |
| crop_02_tisu_200x200 | scipy_cf | 1e-07 | 0.2899 | 0.0022 | 10196 |
