---
presentation:
  theme: white.css
  width: 1280
  height: 720
---

<!-- Cara pakai: buka di VS Code dengan ekstensi "Markdown Preview Enhanced", klik kanan pratinjau -> "Open in Browser" atau "Presentation mode".
     Urutan slide mengikuti bagian-bagian paper (docs/paper/main.tex). Tulisan di <!-- Catatan --> adalah naskah lisan, tidak tampil di slide. -->

<!-- slide -->

# Pengenalan Aksara Jawa Cetak dengan CRNN–CTC yang Dilatih Sepenuhnya dari Citra Sintetis

Dhayu Intan Nareswari · Mahathir Muhammad
Teknik Informatika, Institut Teknologi Sepuluh Nopember

<!-- Catatan: "Kami membuat sistem yang membaca satu baris aksara Jawa cetak dari gambar menjadi teks Unicode, dan modelnya tidak pernah melihat satu pun gambar nyata saat dilatih." Kalimat terakhir itulah inti paper ini. -->

<!-- slide -->

## Masalah

- Teks cetak beraksara Jawa (buku, majalah lama, papan nama) kebanyakan hanya ada sebagai **gambar**: tidak bisa dicari, disalin, atau dialihaksarakan.
- Data berlabel sangat sedikit: set baris cetak publik terbesar yang kami ketahui hanya **745 baris** (NusaAksara, ACL 2025).
- Terlalu sedikit untuk melatih model, padahal aksaranya rumit.

**Idenya:** teks cetak memang dihasilkan lewat font. Jadi kami **merender teks dengan font** dan melatih model dari hasilnya.

<!-- Catatan: pada aksara Latin, pendekatan data sintetis sudah terbukti (Jaderberg 2014, Gupta 2016). Yang belum jelas: apakah berhasil untuk aksara yang kompleks dan sedikit datanya, dan faktor apa yang menentukan. -->

<!-- slide -->

## Dua pertanyaan penelitian

1. Seberapa akurat model yang **hanya dilatih dari citra sintetis** membaca baris aksara Jawa cetak, pada data sintetis **dan** cetakan nyata?
2. Faktor apa yang paling **mengecilkan selisih** antara sintetis dan cetakan nyata?

**Kontribusi**

- Pipeline OCR tingkat baris yang menangani tanda pra-dasar (taling) lewat *urutan visual*.
- Pembangkit data sintetis dengan 10 font, 12 jenis kerusakan citra, dan acak jarak antar suku kata.
- Percobaan terkontrol (model kontrol + selang kepercayaan) untuk memisahkan efek tiap faktor.
- Laporan apa adanya, termasuk yang gagal dan batas evaluasinya.

<!-- slide -->

## Kenapa aksara Jawa sulit bagi OCR

| Sifat | Akibatnya |
|---|---|
| **Pasangan** menumpuk di bawah aksara, sampai 3 tingkat | butuh tinggi citra besar |
| **Sandhangan** di 4 sisi aksara dasar | satu kolom piksel bisa memuat 3 karakter |
| **Taling** digambar di **kiri**, tapi disimpan **sesudah** aksara di Unicode | urutan label ≠ urutan gambar, melanggar asumsi CTC |

Karena itu: **tidak ada pemotongan per karakter.** Model membaca seluruh baris sekaligus.

<!-- Catatan: ini alasan semua keputusan desain berikutnya. Tinggi citra 96 piksel (bukan 32 seperti tutorial CRNN Latin) karena tumpukan pasangan. -->

<!-- slide -->

## Metode: alur dari teks sampai keluaran

**Wikipedia text line → NFC + urutan visual → render font (10 font) → 12 kerusakan + jarak → CNN → BiLSTM → CTC → urutan logis**

| Tahap | Isi |
|---|---|
| Korpus | Wikipedia Jawa 20231101, 70.923 artikel, **1.034.357 baris** |
| Pembagian | 90/5/5 **per artikel**: 931.958 / 51.756 / 50.643 baris |
| Urutan visual | taling dan dirga mure dipindah ke awal suku kata; aturan diturunkan dari HarfBuzz, bukan ditulis tangan |
| Data latih | dirender saat pelatihan, **tidak pernah disimpan** |
| Model | CNN 7 lapis → BiLSTM 2×256 → CTC, **4.590.909 parameter**, 93 kelas |

(Gambar 1 di paper)

<!-- Catatan: tunjuk Gambar 1. Empat kotak pertama = pembuat data, empat terakhir = model. Yang dilatih hanya CNN, BiLSTM, dan CTC, lewat satu fungsi rugi CTC. -->

<!-- slide -->

## Urutan visual: kenapa perlu

- CTC menuntut urutan label mengikuti urutan **kiri ke kanan di gambar**.
- Taling (U+A9BA) dan dirga mure (U+A9BB) digambar di kiri, disimpan sesudah aksara.
- Solusi: **latih pada urutan visual**, lalu **kembalikan ke urutan logis saat dekode**.
- Penentuan tanda pra-dasar: HarfBuzz dijalankan di 3 font; yang berada di depan aksara dasar pada **mayoritas** kemunculan dianggap pra-dasar → hasilnya tepat dua tanda, masing-masing 100%.
- Uji bolak-balik teks ↔ kode: **1.034.357 dari 1.034.357 baris** lolos (G4).

<!-- Catatan: CER selalu dihitung pada urutan logis, supaya angka sebanding dengan hasil sistem lain. -->

<!-- slide -->

## Data sintetis: apa yang diacak

**Font (10):** Noto Sans Javanese, Tuladha Jejeg OT, dan 8 font tambahan. Font uji: Javanese Text (Microsoft).

**12 kerusakan citra** (tiap op peluang 0,5): buram, bising, miring, kontras, dan yang meniru pindaian: **potongan rapat**, **tebal-tipis goresan**, binarisasi, bintik.

**Jarak antar suku kata:** baris dirender per suku kata dengan celah tambahan acak 0–0,3 em per baris.

> Peringatan teknis: tanpa mesin tata letak Raqm, shaping OpenType gagal **senyap**: gambar keluar tanpa error, tapi pasangan tidak menumpuk. Kode meng-*assert* Raqm di awal.

<!-- Catatan: Tuladha Jejeg asli hanya punya tabel Graphite, jadi dirender tanpa error tapi tanpa pasangan. Dipakai versi OpenType-nya. -->

<!-- slide -->

## Pelatihan dan pengukuran

**Pelatihan**

- AdamW, jadwal satu siklus (puncak 1e-3), pemotongan gradien 5, batch 32.
- Bertahap: 6.298 langkah ≈ 201 ribu citra, dari **64.595 baris berbeda** (6,9% bagian latih).
- Laptop tanpa GPU NVIDIA (iGPU Intel lewat PyTorch XPU).

**Empat gerbang**

| | Data | Target |
|---|---|---|
| G1 | 10.000 baris sintetis bersih | CER < 2% |
| G2 | 10.000 baris sintetis rusak berat | CER < 5% |
| G3 | **745 baris cetak nyata** (hanya uji) | CER < 8% |
| G4 | bolak-balik tokenizer | 100% |

CER = (S + D + I) / N. Selisih antar model: **selang kepercayaan 95% bootstrap per halaman** dan **model kontrol** dengan langkah dan jadwal yang sama.

<!-- Catatan: bootstrap per halaman lebih konservatif daripada per baris, karena baris dalam satu halaman saling berkaitan. -->

<!-- slide -->

## Hasil utama (Tabel I)

| Gerbang | Data | Target | Hasil | |
|---|---|---:|---:|---|
| G1 | 10.000 sintetis bersih | < 2% | **0,27%** | tercapai |
| G2 | 10.000 sintetis rusak | < 5% | **1,20%** | tercapai |
| G3 | 745 cetak nyata | < 8% | **21,46%** | **belum** |
| G4 | bolak-balik tokenizer | 100% | **100%** | tercapai |

- Cetak nyata dengan margin 6%: 19,99%; tanpa spasi: 20,99%; baris persis benar: 5,6%.
- **Lulus uji sintetis tidak menjamin lulus cetakan nyata.**

<!-- Catatan: sampaikan jujur, tiga dari empat gerbang tercapai, tetapi gerbang yang paling bermakna (cetak nyata) belum. -->

<!-- slide -->

## Dari 66,6% ke 21,5% tanpa satu pun citra nyata (Tabel II, Gambar 2)

| Tahap | CER cetak nyata |
|---|---:|
| 2 font inti | 66,6% |
| + 8 font tambahan | 37,2% |
| pelatihan lanjutan (kontrol) | 32,2% |
| +1.500 langkah, tanpa acak jarak (kontrol) | 30,8% |
| +1.500 langkah, **dengan acak jarak** (model resmi) | **21,5%** |

<!-- Catatan: dua faktor terbesar: ragam font (−29 poin) dan acak jarak antar suku kata (−9,3 poin). Dua slide berikut menjelaskan satu per satu. -->

<!-- slide -->

## Temuan 1: ragam font paling menentukan

- Dua run dengan inisialisasi, augmentasi, jadwal, dan jumlah langkah yang sama; **beda hanya 8 font tambahan**.
- CER cetak nyata **66,6% → 37,2%** (≈ 29 poin). Langkah tambahan saja hanya sekitar 8 poin.

**Ablasi kerusakan citra** (12 run kumulatif, 600 langkah, satu seed)

- Kerusakan umum (buram, bising, miring) menurunkan CER sintetis berat 65,1% → 12,0%, tetapi hampir tidak menyentuh cetak nyata (kecuali kontras, −14,8).
- Yang bekerja di cetak nyata: **potongan rapat (−14,6)** dan **tebal-tipis goresan (−10,5)**.

<!-- Catatan: kerusakan generik membuat citra abu-abu buram; cetakan nyata hitam-putih tajam, tebal, berbintik. Karena itu yang meniru pindaian yang berguna. Batasan: ablasi kumulatif dan satu seed (rotate sendiri menggeser CER +12,8 poin), jadi presisinya terbatas. -->

<!-- slide -->

## Temuan 2: jarak antar suku kata

**Masalah:** cetakan nyata lebih renggang daripada font. Model membaca renggang antar-aksara sebagai **spasi kata**.

- Model tanpa acak jarak mengeluarkan **2.201 spasi**; jawaban benar hanya **110**.
- Dengan acak jarak: **145 spasi**.
- Melawan kontrolnya: CER **−9,29 poin** (SK 95% per halaman **[−11,92; −6,83]**).
- CER tanpa spasi **tidak berubah** (−0,28; [−0,81; +0,21]) → keuntungan datang dari spasi, bukan bentuk huruf.

<!-- Catatan: ini temuan yang paling bersih secara statistik: selang kepercayaannya tidak memuat nol dan jauh di atas derau antar-run (sekitar 2–3 poin). -->

<!-- slide -->

## Temuan 2: dosis–respons pada data sintetis (Tabel III)

Spasi palsu per 100 batas suku kata, baris tanpa spasi:

| Celah (em) | 0 | 0,1 | 0,2 | 0,3 | 0,45 | 0,6 |
|---|---:|---:|---:|---:|---:|---:|
| Kontrol | 0 | 15,3 | 84,3 | **92,5** | 94,2 | 87,6 |
| Acak jarak | 0 | 0 | 0 | **0** | 4,1 | 67,5 |

- Gejala di cetak nyata **bisa direproduksi** di sintetis, dan hilang karena perlakuan, bukan karena tambahan langkah.
- **Batas:** di luar rentang latih (0,6 em) gejala kembali. Cetakan yang lebih renggang butuh rentang yang lebih besar.

<!-- slide -->

## Hasil campuran dan negatif

**Aksara langka** (44 karakter, masing-masing hanya di 100 baris latih; model awal membaca 0 dari 495)
- Disisipkan ke teks latih: recall di cetak nyata **0 → 49,7%**, adeg-adeg pembuka 101 dari 112.
- Tetapi **presisi hanya 40,6%**, adeg-adeg palsu 3,5% baris, dan CER keseluruhan tidak berubah (21,18% vs 21,46%). Di sintetis presisinya 84–90%.
- Penyebabnya celah bentuk huruf, bukan sesuatu yang bisa disetel di sintetis. **Tidak dipakai di model resmi.**

**Model bahasa-visual umum (zero-shot)**
- Uji buta 50 baris: CER **91,0%**, tidak ada baris yang persis; CRNN saat itu 38,4%. Sejalan dengan paper NusaAksara.

<!-- slide -->

## Beam search + model bahasa karakter

- LM karakter n-gram orde 5 dari split latih; bobot (α, β) dipilih di data sintetis (dev), bukan di NusaAksara.
- Pada model resmi, cetak nyata **21,46% → 19,35%** (SK 95% per halaman [−2,74; −1,51]).
- 344 baris membaik, **176 memburuk** → koreksi berlebih tetap nyata.
- **Bukan angka gerbang resmi**: jalur resmi tetap greedy (21,46%).

<!-- Catatan: PERHATIAN. Teks paper (main.tex) saat ini masih menulis "belum dievaluasi pada model resmi" dan memuat angka checkpoint lama (37,25% → 33,83%). Hasil 19,35% ini sudah ada (out/beam/fase7_track_o5.json, dibuat 2026-10-12). Kalau slide ini dipakai, paper perlu disamakan atau disebut sebagai pembaruan. -->

<!-- slide -->

## Tahap lanjutan dalam alur aplikasi

| Tahap | Cara | Ukuran |
|---|---|---|
| 1. OCR | CRNN + CTC | CER 21,46% |
| 2. Alih aksara → Latin | aturan tetap | CER 7,1% vs alih aksara manusia |
| 3. Terjemahan Indonesia | NLLB-200 600M | dari alih aksara manusia: chrF **38,6**, BLEU 11,6 |
| 4. Tingkat tutur | leksikon penanda | ngoko / madya / krama |

- Dari keluaran OCR greedy model resmi: chrF **18,5**, BLEU 0,4. Teks dengan 1 dari 5 karakter salah masih terlalu rusak untuk diterjemahkan.
- Tiap tahap dilaporkan **dari label manusia dan dari keluaran OCR**, supaya galat OCR tidak tertukar dengan galat tahap lain.

<!-- Catatan: ini bagian pendukung, bukan kontribusi utama. Paper (main.tex) masih menulis chrF 36,2 / BLEU 10,5 dan 19,4; angka di slide ini sudah angka setelah batch ulang tanpa tanda "ê" (2026-10-12). -->

<!-- slide -->

## Keterbatasan (harus disampaikan)

- **Tidak ada validasi nyata.** 745 baris nyata hanya uji, tapi sudah dievaluasi ≥ 38 kali selama pengembangan → 21,46% kemungkinan sedikit terlalu bagus.
- **Data nyata sempit:** sebagian besar dari satu majalah; 94% dipotong rapat.
- **Font uji sekeluarga dengan font latih** (Javanese Text ≈ CarakanJawa) → G1/G2 sebagian mengukur generalisasi di dalam satu keluarga font.
- **Cacat data latih:** BasaJan dirender tanpa shaping di lingkungan latih (~10% baris); NewKramawirya punya dua label untuk satu gambar. Label tetap cocok dengan citra, tetapi tipografinya salah. Sengaja tidak diperbaiki supaya run tetap sebanding.
- **Satu seed per percobaan:** selisih < 2–3 poin tidak bisa dibedakan dari derau. Efek jarak (9,3 poin) jauh di atasnya.
- **Cakupan:** hanya cetak dan satu baris; bukan tulisan tangan, lontar, atau analisis tata letak.

<!-- slide -->

## Kesimpulan

- Model **4,6 juta parameter** yang dilatih **hanya dari teks yang dirender** membaca aksara Jawa sintetis dengan galat **< 2%**.
- Pada cetakan nyata galat turun **66,6% → 21,46%**; target 8% **belum tercapai**.
- Penurunan terbesar berasal dari **ragam font** (≈ 29 poin) dan **acak jarak antar suku kata** (9,3 poin, SK 95% 6,8–11,9), ditambah kerusakan citra yang meniru pindaian.
- Aksara langka memperbaiki recall tetapi tidak CER keseluruhan.
- **Berikutnya:** data cetak nyata dari banyak sumber untuk latih dan validasi, font yang lebih dekat ke cetakan, dan perlakuan lain untuk aksara langka.

<!-- Catatan: tutup dengan satu kalimat: "Selisih sintetis ke nyata sebagian besar adalah selisih tampilan, bukan bahasa, dan bagian itu bisa dipersempit lewat cara merender data." -->

<!-- slide -->

## Cadangan: kenapa CRNN + CTC, bukan metode lain

| Metode | Alasan tidak dipakai |
|---|---|
| Klasifikasi per karakter | butuh memotong karakter; tidak mungkin pada pasangan yang menumpuk |
| Attention / transformer (mis. TrOCR) | umumnya butuh data nyata jauh lebih banyak |
| VLM umum tanpa pelatihan khusus | uji buta 50 baris: CER 91,0% |

<!-- slide -->

## Cadangan: kemungkinan pertanyaan

**"Kenapa 21% tetap dianggap berhasil?"**
Target 8% tidak tercapai, dan kami menyatakannya. Nilai kerjanya: pembuktian bahwa celah bisa dipersempit 3× tanpa data nyata, serta pemetaan faktor mana yang berperan.

**"Apakah 21,46% bisa dipercaya?"**
Cenderung sedikit optimistis (≥ 38 evaluasi pada data uji yang sama). Karena itu kami melaporkan selisih lewat model kontrol dan SK per halaman, bukan hanya angka mutlak.

**"Kenapa 90/5/5, bukan 80/20?"**
Yang penting jumlah baris, bukan persennya: 5% sudah ≈ 50 ribu baris. Pembagian per artikel mencegah kalimat yang sama di dua bagian.

**"Kenapa tidak melatih dengan data nyata?"**
Data nyata hanya 745 baris dan sebagian besar satu majalah; memakainya untuk latih akan membocorkan gaya cetak ke uji. Itu juga alasan tidak ada validasi nyata.

**"Apa bedanya greedy dan beam + LM?"**
Greedy memilih simbol terkuat tiap posisi; beam mempertahankan 16 kandidat dan menilai ulang dengan LM karakter. Beam membantu rata-rata (−2,1 poin) tetapi merusak 176 baris, sehingga bukan angka resmi.
