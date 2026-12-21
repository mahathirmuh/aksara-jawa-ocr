# Sampel transkripsi buta dengan draf penyelaras sebagai label pengganti (fase 19, analisis sementara)

BUKAN hasil transkripsi buta: tidak ada pembaca yang mengisi lembar. Label = draf penyelaras (potongan transkripsi Wikisource).
Draf lapis yang ditolak sering salah, jadi CER mutlak di bawah ini bukan taksiran mutu model; yang dibaca selisih berpasangan.

90 potongan ({'rejected': 60, 'kept': 30}), populasi {'rejected': 881, 'kept': 1758}; dinilai 75 potongan berdraf ({'rejected': 45, 'kept': 30}; status {'free_boundary': 37, 'kept': 30, 'non_javanese': 7, 'tall': 1}), 2459 karakter; tanpa draf 15.

| kelompok | baris | resmi | ft (seed 1/2/3) | ftctrl (seed 1/2/3) |
|---|---|---|---|---|
| weighted, all strata | 75 | 13.55 | 9.56 / 9.58 / 9.78 | 13.44 / 13.07 / 13.10 |
| kept | 30 | 10.54 | 6.59 / 6.79 / 6.89 | 10.33 / 10.03 / 10.03 |
| rejected | 45 | 21.60 | 17.53 / 17.05 / 17.53 | 21.74 / 21.20 / 21.33 |

| selisih | per seed (poin) | rata-rata | SK halaman | SK terbitan | SK hierarkis | kriteria tiga seed |
|---|---|---|---|---|---|---|
| ft - ftctrl (weighted, all strata) | -3.87 / -3.49 / -3.32 | -3.56 | [-4.40, -2.59] | [-4.37, -2.53] | [-4.50, -2.46] | ya |
| ft - ftctrl (kept) | -3.75 / -3.24 / -3.14 | -3.38 | [-4.38, -2.14] | [-4.19, -2.18] | [-4.52, -1.99] | ya |
| ft - ftctrl (rejected) | -4.21 / -4.14 / -3.80 | -4.05 | [-5.82, -2.25] | [-5.81, -2.17] | [-5.85, -2.25] | ya |
