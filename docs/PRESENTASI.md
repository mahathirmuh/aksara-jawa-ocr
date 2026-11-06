---
presentation:
  theme: white.css
  width: 1280
  height: 720
---

<!-- slide -->

# OCR Aksara Jawa Cetak

## CRNN + CTC yang dilatih dari data sintetis

ꦲꦏ꧀ꦱꦫ ꦗꦮ

Mahathir Muhammad
*(isi: NIM · program studi · mata kuliah · dosen)*

<!-- Catatan: satu kalimat pembuka. "Saya membuat sistem yang membaca satu baris aksara Jawa cetak dari gambar menjadi teks." -->

<!-- slide -->

## Latar belakang

- Teks cetak beraksara Jawa (buku, majalah lama, papan nama) umumnya hanya tersedia sebagai **gambar**.
- Gambar tidak bisa dicari, disalin, atau dialihaksarakan secara otomatis.
- Citra berlabel untuk melatih mesin sangat sedikit: data nyata yang tersedia di sini hanya **745 baris**.

![Contoh baris cetak nyata](../data/real/nusaaksara/images/Jawa_1_0.png)

Jawaban benarnya: label baris ini ada di `data/real/nusaaksara/labels.tsv` (baris `Jawa_1_0.png`). Teksnya tidak dimuat di sini karena data NusaAksara berlisensi non-komersial dan hanya untuk uji, jadi tidak ikut repo publik; gambarnya pun hanya tampil di salinan lokal.

<!-- Catatan: gambar di atas contoh masukan dari data uji; labelnya adalah keluaran yang diharapkan. -->

<!-- slide -->

## Kenapa aksara Jawa sulit dibaca mesin

- **Pasangan** menumpuk di bawah aksara sebelumnya, sampai tiga tingkat.
- **Sandhangan** menempel di atas, bawah, kiri, dan kanan aksara dasar.
- **Taling** digambar di kiri aksara, padahal disimpan sesudahnya di Unicode.

Akibatnya **satu kolom piksel bisa memuat tiga karakter**.
Cara "potong tiap huruf lalu kenali" tidak bisa dipakai.

<!-- Catatan: ini alasan utama pemilihan metode di slide berikutnya. -->

<!-- slide -->

## Rumusan masalah

1. Seberapa akurat model yang **hanya dilatih dari citra sintetis** membaca baris aksara Jawa cetak, pada data sintetis dan pada cetakan nyata?
2. Faktor apa yang paling **mempersempit selisih** antara data sintetis dan cetakan nyata?

<!-- slide -->

## Tujuan dan manfaat

**Tujuan**

- Membangun OCR: citra satu baris aksara Jawa cetak → teks Unicode aksara Jawa.
- Mengukur selisih data sintetis dan cetakan nyata, dan apa yang mengecilkannya.

**Manfaat**

- Teks beraksara Jawa bisa dicari, disalin, dan dibaca lewat alih aksara dan arti.
- Angka terukur dan percobaan terkontrol yang bisa dilanjutkan peneliti lain.

<!-- slide -->

## Batasan

- Hanya teks **cetak**.
- Hanya **satu baris** per citra.
- Tidak mencakup tulisan tangan, naskah lontar, atau pencarian baris pada foto halaman utuh.

<!-- slide -->

## Metode: CRNN + CTC

**Citra baris → CNN → BiLSTM → CTC → teks aksara Jawa**

| Bagian | Tugasnya |
|---|---|
| CNN | mengambil ciri visual dari piksel |
| BiLSTM | membaca konteks ke kiri dan ke kanan sepanjang baris |
| CTC | belajar dari "baris ini berbunyi X" tanpa tahu letak tiap karakter |

Arsitektur baku (Shi dkk. 2015; Graves dkk. 2006), dilatih dari nol, sekitar 4,6 juta parameter.

<!-- Catatan: tekankan "tanpa memotong per karakter". Model membaca seluruh baris sekaligus. -->

<!-- slide -->

## Yang disesuaikan untuk aksara Jawa

- **Tinggi citra 96 piksel**, bukan 32 seperti untuk huruf Latin, supaya tumpukan pasangan terbaca.
- **Urutan visual:** model dilatih pada urutan seperti yang terlihat, lalu hasilnya dikembalikan ke urutan Unicode. Aturannya diturunkan dari mesin tata huruf (HarfBuzz).
- **Data sintetis:** teks cetak memang dibuat dari font, jadi merender teks dengan font meniru proses aslinya. Labelnya pasti benar.

<!-- slide -->

## Dataset

| Dataset | Asal | Jumlah | Dipakai untuk |
|---|---|---|---|
| Korpus teks | Wikipedia bahasa Jawa (70.923 artikel) | **1.034.357 baris** | latih, validasi, uji sintetis |
| Font latih | 2 font inti + 8 font tambahan | 10 font | merender data latih |
| Font uji | Javanese Text | 1 font | merender data uji sintetis |
| Cetak nyata | NusaAksara (ACL 2025) | **745 baris** | hanya uji |

Citra latih tidak disimpan: tiap baris dirender saat pelatihan dengan font, ukuran, dan kerusakan yang diacak.

<!-- slide -->

## Pembagian data: 90 / 5 / 5

| Bagian | Baris | Gunanya |
|---|---:|---|
| Latih (90%) | 931.958 | bahan belajar model |
| Validasi (5%) | 51.756 | memilih model dan pengaturan selama pelatihan |
| Uji (5%) | 50.643 | angka yang dilaporkan |

- Dibagi **per artikel**: tidak ada kalimat yang sama di dua bagian.
- 5% sudah 50 ribu baris, cukup untuk angka yang stabil.
- Data cetak nyata tidak dibagi: semuanya untuk uji.

<!-- Catatan: kalau ditanya kenapa bukan 80/20: rasio itu untuk data ribuan contoh; di sini yang penting jumlah barisnya, bukan persennya. -->

<!-- slide -->

## Pelatihan dan cara mengukur

**Pelatihan**

- Bertahap, 6.298 langkah × 32 citra (sekitar 201 ribu citra).
- 12 jenis kerusakan citra: buram, bising, miring, potongan rapat, tebal-tipis goresan, dan lain-lain.
- Laptop tanpa kartu grafis NVIDIA.

**Ukuran: CER** (character error rate)

- Karakter salah, hilang, atau berlebih, dibagi jumlah karakter jawaban benar.
- Perbandingan model memakai model kontrol dan selang kepercayaan 95%.

<!-- slide -->

## Hasil

| Sasaran | Data | Target | Hasil | |
|---|---|---:|---:|---|
| G1 | 10.000 baris sintetis bersih | < 2% | **0,27%** | tercapai |
| G2 | 10.000 baris sintetis rusak berat | < 5% | **1,20%** | tercapai |
| G3 | 745 baris cetak nyata | < 8% | **21,46%** | belum |
| G4 | bolak-balik teks ↔ kode model | 100% | **100%** | tercapai |

<!-- Catatan: sampaikan apa adanya. Tiga dari empat sasaran tercapai; cetak nyata belum. -->

<!-- slide -->

## Galat pada cetak nyata, tahap demi tahap

| Tahap | CER cetak nyata |
|---|---:|
| 2 font inti | 66,6% |
| ditambah 8 font | 37,2% |
| pelatihan lanjutan | 32,2% |
| jarak antar suku kata diacak (model resmi) | **21,5%** |

Dari 66,6% ke 21,5% tanpa satu pun citra nyata di data latih.

<!-- slide -->

## Temuan utama

1. **Ragam font paling menentukan:** menambah 8 font menurunkan galat 29 poin.
2. **Jarak antar suku kata:** cetakan nyata lebih renggang dan terbaca sebagai spasi. Melatih dengan jarak acak menurunkan galat **9,3 poin** terhadap model kontrol (selang kepercayaan 95%: 6,8 sampai 11,9 poin).
3. **Sisa galat** sekarang adalah salah baca bentuk huruf cetak, bukan lagi spasi.

<!-- Catatan: untuk temuan 2, spasi yang dikeluarkan model turun dari 2.201 menjadi 145; jawaban benarnya 110. -->

<!-- slide -->

## Sintetis dan nyata memang berbeda

![Enam baris sintetis yang dirusak berat (atas) dan tiga potongan cetak nyata (bawah)](../out/heavy_vs_real.png)

<!-- Catatan: sintetis yang dirusak tampak abu-abu dan buram; cetakan nyata hitam-putih tajam, goresannya tebal, berbintik, dan rapat. Lulus uji sintetis tidak menjamin lulus uji nyata. -->

<!-- slide -->

## Alur lanjutan dan aplikasi

| Tahap | Cara | Ukuran |
|---|---|---|
| 1. OCR | CRNN + CTC | CER 21,46% |
| 2. Alih aksara ke Latin | aturan tetap | galat 7,1% terhadap alih aksara manusia |
| 3. Arti bahasa Indonesia | model terjemahan NLLB-200 | chrF 36,2 dari alih aksara manusia |
| 4. Tingkat tutur | daftar kata penanda | ngoko, madya, krama |

Semuanya ditampilkan di aplikasi web lokal, termasuk demo unggah potongan baris.

<!-- slide -->

## Keterbatasan

- Sasaran cetak nyata **belum tercapai**: 21,46% terhadap target 8%.
- Tidak ada data nyata untuk validasi, sehingga angka 21,46% sedikit terlalu bagus.
- Data nyata sebagian besar dari satu majalah dengan gaya cetak yang sama.
- Font uji sintetis ternyata sekeluarga dengan salah satu font latih.
- Tiap percobaan baru sekali jalan.
- Aksara langka (murda, swara) belum terbaca oleh model resmi.

<!-- slide -->

## Langkah berikutnya

- Menambah data cetak nyata dari sumber lain untuk latih dan validasi.
- Menambah font yang bentuknya lebih dekat ke cetakan.
- Menguji pencarian keluaran dengan model bahasa (beam + LM) pada model resmi.
- Mencari cara lain untuk aksara langka.

<!-- slide -->

## Kesimpulan

- Model yang dilatih **sepenuhnya dari data sintetis** membaca aksara Jawa sintetis dengan galat di bawah 2%.
- Pada cetakan nyata galatnya turun dari 66,6% menjadi **21,46%**, terutama lewat ragam font dan jarak antar suku kata.
- Target 8% belum tercapai; penghalang utamanya bentuk huruf cetak dan sedikitnya data nyata.

<!-- slide -->

## Cadangan: kenapa bukan metode lain

| Metode | Alasan tidak dipakai |
|---|---|
| Klasifikasi per karakter (CNN, SVM, k-NN) | butuh memotong tiap karakter, tidak mungkin pada pasangan yang menumpuk |
| Model attention (misalnya TrOCR) | dinilai butuh data nyata jauh lebih banyak |
| Model bahasa-visual umum tanpa pelatihan khusus | uji buta 50 baris nyata: CER 91,0%; CRNN saat itu 38,4% |

<!-- slide -->

## Cadangan: rincian model dan pelatihan

- CNN 7 lapis konvolusi; tinggi citra dipampatkan habis, lebar hanya diperkecil 4 kali.
- BiLSTM 2 lapis dua arah, 256 unit.
- 93 kelas keluaran: 91 aksara dan tanda, spasi, satu kelas kosong.
- AdamW, laju belajar satu siklus (puncak 1e-3, lalu 3e-4 sampai 5e-4 di tahap lanjutan), pemotongan gradien 5.
- Python 3.12, PyTorch; aplikasi web Laravel 12 dan PostgreSQL.
