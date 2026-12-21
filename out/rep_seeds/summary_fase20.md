Terbitan ditahan: 7 terbitan, 13 halaman segar, 592 baris kept, 21095 karakter.
Baris latih fine-tune: 649 (8 terbitan); validasi tidak berubah (7 terbitan B).

CER tanpa spasi, terbitan ditahan: resmi 6.26; fth 4.13 / 4.07 / 4.21; ftctrl 6.62 / 6.20 / 6.44; ft 3.59 / 3.66 / 3.40
CER tanpa spasi, terbitan H-latih: resmi 9.68; fth 6.89 / 6.74 / 7.15; ftctrl 9.73 / 9.31 / 10.09; ft 6.25 / 5.99 / 6.16
CER tanpa spasi, terbitan B: resmi 9.89; fth 7.57 / 7.56 / 7.67; ftctrl 9.96 / 9.61 / 9.98; ft 7.37 / 7.47 / 7.36

| selisih | per seed (poin) | rata-rata | SK 95% halaman | terbukti |
|---|---|---|---|---|
| fth - ftctrl, terbitan ditahan (utama) | -2.48 / -2.13 / -2.23 | -2.28 | [-2.62, -1.97] | ya |
| fth - ftctrl, terbitan H-latih | -2.84 / -2.57 / -2.94 | -2.79 | [-3.24, -2.33] | ya |
| fth - ftctrl, terbitan B (validasi) | -2.39 / -2.05 / -2.31 | -2.25 | [-2.71, -1.72] | ya |
| fth - fase9_ctrl, terbitan ditahan | -2.12 / -2.19 / -2.04 | -2.12 | [-2.47, -1.78] | ya |
| ft - ftctrl, terbitan ditahan (deskriptif: ft melihat terbitan itu) | -3.02 / -2.54 / -3.04 | -2.87 | [-3.30, -2.48] | ya |

Utama: SK hierarkis [-2.67, -1.92]; p permutasi 0.0006
CER halaman tanpa penyelaras, 14 halaman terbitan ditahan: resmi 13.40; fth 10.88 / 10.80 / 10.85; ftctrl 13.89 / 13.08 / 13.64; fth - ftctrl -2.69, SK halaman [-3.55, -2.04], SK terbitan [-3.38, -2.22], terbukti (halaman): ya
