# Fase 19: analisis untuk review round 2 (dari berkas rilis, tanpa model)

## (a) Subset emas: model resmi, fine-tune, kontrol pada label yang sama

132 potongan, 127 baris teks, 122 berlabel emas (tanpa label: 5, semuanya ditolak saringan: 5). Sumber label: {'aligner label confirmed by the reader': 107, 'reader': 15}.

| kelompok | baris | halaman | karakter | resmi | ft (seed 1/2/3) | ftctrl (seed 1/2/3) |
|---|---|---|---|---|---|---|
| all | 122 | 41 | 4078 | 9.49 | 6.60 / 6.13 / 6.06 (rata-rata 6.26) | 10.23 / 9.47 / 9.96 (rata-rata 9.88) |
| kept | 88 | 36 | 2970 | 7.98 | 5.62 / 5.39 / 5.15 (rata-rata 5.39) | 8.82 / 8.11 / 8.22 (rata-rata 8.38) |
| rejected | 34 | 22 | 1108 | 13.54 | 9.21 / 8.12 / 8.48 (rata-rata 8.60) | 13.99 / 13.09 / 14.62 (rata-rata 13.90) |

| selisih | per seed (poin) | rata-rata | SK 95% halaman | terbukti |
|---|---|---|---|---|
| ft - ftctrl (all) | -3.63 / -3.33 / -3.90 | -3.62 | [-4.60, -2.73] | ya |
| ftctrl - fase9_ctrl (all) | +0.74 / -0.02 / +0.47 | +0.39 | [+0.01, +0.79] | tidak |
| ft - fase9_ctrl (all) | -2.89 / -3.36 / -3.43 | -3.23 | [-4.14, -2.37] | ya |
| ft - ftctrl (kept) | -3.20 / -2.73 / -3.06 | -3.00 | [-3.84, -2.12] | ya |
| ft - ftctrl (rejected) | -4.78 / -4.96 / -6.14 | -5.29 | [-7.74, -3.20] | ya |

ft - ftctrl (all): SK terbitan [-4.35, -2.95] (22 terbitan), hierarkis [-4.67, -2.68], p permutasi 0.0001, 122 baris, 41 halaman.

ft - ftctrl (kept): SK terbitan [-3.64, -2.42] (21 terbitan), hierarkis [-3.90, -2.07], p permutasi 0.0001, 88 baris, 36 halaman.

ft - ftctrl (rejected): SK terbitan [-6.91, -3.85] (16 terbitan), hierarkis [-7.99, -3.00], p permutasi 0.0001, 34 baris, 22 halaman.

## (c) Kebocoran teks antara baris fine-tune dan set segar

Halaman: segar 44 (42 berbaris kept), ft_train 30, ft_val 14; halaman segar yang juga halaman dev: 0; bersebelahan dengan halaman ft_train: 10, dengan ft_val: 5.

| pasangan | baris | sama persis | 12-gram | ditemukan | porsi |
|---|---|---|---|---|---|
| fresh_in_ft_train | 1758 | 0 | 43111 | 1878 | 4.36% |
| fresh_in_ft_val | 1758 | 0 | 43111 | 1325 | 3.07% |
| ft_val_in_ft_train | 660 | 0 | 16958 | 743 | 4.38% |

Baris segar yang ditandai (sama persis, atau >= 50% 12-gramnya ada di ft_train): 9.

| selisih | per seed (poin) | rata-rata | SK 95% halaman | terbukti |
|---|---|---|---|---|
| ft - ftctrl (all) [1758 baris] | -3.03 / -2.67 / -3.20 | -2.97 | [-3.29, -2.64] | ya |
| ft - ftctrl (without flagged lines) [1749 baris] | -3.04 / -2.67 / -3.19 | -2.97 | [-3.29, -2.64] | ya |
| ft - ftctrl (pages not adjacent to ft_train) [1295 baris] | -3.04 / -2.75 / -3.23 | -3.01 | [-3.40, -2.59] | ya |
| ft - ftctrl (pages adjacent to ft_train) [463 baris] | -3.01 / -2.44 / -3.09 | -2.85 | [-3.28, -2.40] | ya |

## (d) Label salah: porsi sampel dan taksiran berbobot baris

| set | halaman | dinilai | baris kept | salah | porsi sampel | berbobot (SK halaman) | berbobot, Ragu dihitung salah (SK halaman) |
|---|---|---|---|---|---|---|---|
| fresh | 42 | 210 | 1758 | 4 | 1.90% | 1.76% [0.39; 3.66] | 5.97% [2.07; 10.93] |
| development | 44 | 88 | 1859 | 0 | 0.00% | 0.00% [0.00; 0.00] | 0.00% [0.00; 0.00] |
| both | 86 | 298 | 3617 | 4 | 1.34% | 0.86% [0.19; 1.77] | 2.90% [0.92; 5.39] |

## (e) Manifes potongan

fresh: 2639 potongan = 1758 baris kept + 13 berlabel tetapi ditolak saringan CER penyelaras (ada di labels_all.tsv) + 868 di luar berkas label (2409 potongan punya draf penyelaras di lines.jsonl); 44 halaman, 22 terbitan; status {'no_match': 230, 'free_boundary': 419, 'kept': 1758, 'non_javanese': 191, 'short': 1, 'tall': 25, 'aligner_cer': 13, 'digits': 2}; peran {'page-level scoring only': 868, 'test line (primary metric)': 1758, 'sensitivity only (aligner CER filter)': 13}.
dev: 2670 potongan = 1859 baris kept + 6 berlabel tetapi ditolak saringan CER penyelaras (ada di labels_all.tsv) + 805 di luar berkas label (2433 potongan punya draf penyelaras di lines.jsonl); 44 halaman, 22 terbitan; status {'no_match': 237, 'free_boundary': 379, 'kept': 1859, 'digits': 25, 'non_javanese': 162, 'aligner_cer': 6, 'tall': 2}; peran {'page-level scoring only': 805, 'fine-tuning line': 1199, 'validation line (checkpoint selection)': 660, 'sensitivity only (aligner CER filter)': 6}.

Berkas bacaan set segar: 7 model, masing-masing memuat setiap potongan tepat sekali: True.
