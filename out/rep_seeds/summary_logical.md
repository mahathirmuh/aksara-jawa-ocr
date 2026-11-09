| model | cetak (s1/s2/s3) | tulisan tangan | semua |
|---|---|---|---|
| rep_logical | 14.92 / 15.71 / 16.16 | 32.27 / 32.10 / 31.68 | 23.77 / 24.08 / 24.08 |
| rep_full | 15.73 / 15.90 / 16.26 | 33.10 / 32.84 / 31.95 | 24.60 / 24.55 / 24.27 |

| selisih | per seed (poin) | rata-rata | SK 95% halaman | berbeda nyata |
|---|---|---|---|---|
| logical - full (cetak NusaAksara) | -0.81 / -0.19 / -0.10 | -0.37 | [-0.89, +0.10] | tidak |
SK hierarkis (seed x halaman): [-1.03, +0.29]
| logical - full (Kajawen, tanpa spasi) | +0.02 / +0.57 / +0.19 | +0.26 | [+0.07, +0.46] | ya |
Kajawen CER logical 10.33 / 10.59 / 10.38, full 10.30 / 10.01 / 10.18

| tanda | model | recall cetak (s1/s2/s3) | presisi cetak |
|---|---|---|---|
| taling (n=730) | rep_logical | 90.68 / 90.41 / 88.08 | 96.22 / 95.24 / 97.28 |
| taling (n=730) | rep_full | 92.74 / 93.29 / 91.78 | 87.81 / 88.79 / 90.66 |
| tarung (n=285) | rep_logical | 92.63 / 89.82 / 86.67 | 97.42 / 97.34 / 98.02 |
| tarung (n=285) | rep_full | 83.51 / 82.46 / 83.86 | 97.54 / 100.00 / 98.76 |
| dirga mure (n=0) | rep_logical | -- / -- / -- | -- / -- / -- |
| dirga mure (n=0) | rep_full | -- / -- / -- | -- / -- / -- |

rep_base: langkah terakhir 1500, val terbaik 0.43%

rep_base_logical: langkah terakhir 1750, val terbaik 0.28%
