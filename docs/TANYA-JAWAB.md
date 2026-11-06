# OCR Aksara Jawa: tanya-jawab proyek

Keadaan per 6 Oktober 2026. Angkanya sama dengan `README.md` dan `CLAUDE.md`; kalau model resmi berganti,
perbarui bagian 11.

## Ringkasan

Proyek ini membangun OCR untuk **satu baris teks aksara Jawa cetak**: masukannya citra potongan baris, keluarannya
teks Unicode aksara Jawa. Modelnya CRNN yang dilatih dengan CTC, **seluruhnya dari citra sintetis** (teks Wikipedia
bahasa Jawa yang dirender dengan font aksara Jawa), lalu diuji pada 745 baris cetak nyata. Di atas OCR ada alur
lanjutan (alih aksara ke Latin, arti bahasa Indonesia, tingkat tutur) yang ditampilkan lewat aplikasi web lokal.

| Pertanyaan | Jawaban singkat |
|---|---|
| Masukan dan keluaran | citra satu baris → teks Unicode aksara Jawa |
| Metode | CRNN (CNN + BiLSTM) dengan CTC, tanpa memotong per karakter |
| Data latih | 1.034.357 baris teks, dirender menjadi citra saat pelatihan |
| Data uji nyata | 745 baris cetak (NusaAksara) |
| Hasil (galat karakter) | 0,27% sintetis bersih · 1,20% sintetis rusak berat · 21,46% cetak nyata |
| Status | tiga dari empat sasaran tercapai; sasaran cetak nyata (< 8%) belum |

## 1. Masalah apa yang diselesaikan?

Teks cetak beraksara Jawa (buku, majalah lama, papan nama) umumnya hanya tersedia sebagai gambar, sehingga tidak
bisa dicari, disalin, atau dialihaksarakan secara otomatis.

Secara teknis aksara Jawa sulit dibaca mesin karena hurufnya tidak berjajar rapi satu per satu:

- **Pasangan** menumpuk di bawah aksara sebelumnya, sampai tiga tingkat.
- **Sandhangan** (tanda vokal dan lain-lain) menempel di atas, bawah, kiri, dan kanan aksara dasar.
- **Taling** digambar di kiri aksara, padahal di Unicode disimpan sesudahnya.

Akibatnya satu kolom piksel bisa memuat tiga karakter, dan cara lama "potong tiap huruf lalu kenali" tidak bisa
dipakai. Selain itu citra berlabel yang tersedia sangat sedikit: data nyata yang dipakai di sini hanya 745 baris.

## 2. Apa tujuannya?

- **Tujuan utama:** membangun sistem OCR yang menerima citra satu baris aksara Jawa cetak dan mengeluarkan teks
  Unicode aksara Jawa yang benar.
- **Tujuan turunan:**
  - mengukur seberapa jauh model yang hanya dilatih dari data sintetis bisa membaca cetakan nyata, dan apa saja
    yang mempersempit selisihnya;
  - menyambungkan hasil OCR ke alih aksara Latin, arti bahasa Indonesia, dan tingkat tutur, dengan ukuran
    keberhasilan sendiri untuk tiap tahap.

## 3. Apa manfaatnya?

- **Akses dan pelestarian:** teks beraksara Jawa yang tadinya hanya gambar bisa diubah menjadi teks yang bisa
  dicari, disalin, dan dibaca orang yang tidak hafal aksaranya (lewat alih aksara dan arti).
- **Penelitian:** memberi angka terukur tentang selisih data sintetis dan cetakan nyata untuk aksara Jawa, berikut
  percobaan terkontrol yang menunjukkan langkah mana yang menurunkan galat dan berapa besar (bagian 12).
- **Praktis:** kode pelatihan, alat ukur, dan aplikasi web bisa dipakai ulang untuk melanjutkan penelitian atau
  untuk aksara serumpun.

Catatan jujur: dengan galat 21% pada cetakan nyata, keluarannya belum layak dipakai tanpa dikoreksi manusia.

## 4. Apa sasaran terukurnya, dan sudah tercapai?

Ukurannya **CER** (character error rate): jumlah karakter yang salah, hilang, atau berlebih, dibagi jumlah karakter
jawaban yang benar. Makin kecil makin baik.

| Sasaran | Diukur pada | Target | Hasil | Status |
|---|---|---:|---:|---|
| G1 | 10.000 baris sintetis bersih | CER < 2% | 0,27% | tercapai |
| G2 | 10.000 baris sintetis yang dirusak berat (buram, miring, bising) | CER < 5% | 1,20% | tercapai |
| G3 | 745 baris cetak nyata | CER < 8% | 21,46% | **belum** |
| G4 | bolak-balik teks ↔ kode model pada 1.034.357 baris | 100% sama | 100% | tercapai |

## 5. Apa batasannya?

- Hanya teks **cetak** dan hanya **satu baris** per citra.
- Tidak mencakup tulisan tangan, naskah lontar, atau pencarian baris pada foto halaman utuh.

## 6. Pakai metode apa?

**CRNN + CTC**: pengenalan urutan tingkat baris tanpa segmentasi karakter. Ini arsitektur baku (Shi dkk. 2015;
Graves dkk. 2006), bukan metode baru. Model dilatih dari nol, bukan dari model pralatih.

| Bagian | Tugasnya |
|---|---|
| CNN (7 lapis konvolusi) | mengambil ciri visual dari piksel; tinggi citra dipampatkan habis, lebar hanya diperkecil 4 kali |
| BiLSTM (2 lapis, dua arah) | membaca konteks ke kiri dan ke kanan sepanjang baris |
| Lapisan keluaran | 93 kelas: 91 aksara dan tanda, spasi, dan satu kelas kosong |
| CTC | melatih model hanya dari "baris ini berbunyi X", tanpa perlu tahu letak tiap karakter |

Ukuran model sekitar 4,6 juta parameter. Saat membaca, keluaran diambil dengan cara paling sederhana (greedy).

Yang khas untuk aksara Jawa di proyek ini:

- **Tinggi citra 96 piksel**, bukan 32 seperti kebiasaan untuk huruf Latin, supaya tumpukan pasangan tetap terbaca.
- **Urutan visual:** CTC hanya bisa membaca dari kiri ke kanan, padahal taling digambar di kiri tetapi disimpan
  sesudah aksaranya. Model dilatih pada urutan seperti yang terlihat, lalu hasilnya dikembalikan ke urutan
  Unicode. Aturan pindahnya diturunkan dari mesin tata huruf (HarfBuzz), bukan ditulis dari ingatan.
- **Data sintetis:** teks cetak memang dihasilkan dari font, jadi merender teks dengan font meniru proses aslinya.
  Labelnya pasti benar dan jumlahnya tidak terbatas.

## 7. Kenapa tidak pakai metode lain?

| Metode | Alasan tidak dipakai |
|---|---|
| Klasifikasi per karakter (CNN, SVM, k-NN) | butuh memotong tiap karakter dulu, yang tidak mungkin pada pasangan yang menumpuk |
| Model attention (misalnya TrOCR) | dinilai butuh data nyata jauh lebih banyak; dicatat sebagai kandidat peningkatan |
| Model bahasa-visual umum tanpa pelatihan khusus | diuji buta pada 50 baris nyata: CER 91,0%, sedangkan CRNN proyek ini saat itu 38,4% |

## 8. Datasetnya dari mana, dan berapa banyak?

| Dataset | Asal | Jumlah | Dipakai untuk |
|---|---|---|---|
| Korpus teks | Wikipedia bahasa Jawa, salinan 1 November 2023 (70.923 artikel), dialihaksarakan dari Latin ke aksara Jawa | 1.034.357 baris | latih, validasi, uji sintetis |
| Font | 2 font inti (Noto Sans Javanese, Tuladha Jejeg OT) dan 8 font tambahan | 10 font | merender data latih |
| Font uji | Javanese Text (Microsoft) | 1 font | merender data uji sintetis |
| Cetak nyata | NusaAksara (ACL 2025): potongan baris pindaian buku cetak, ditranskripsi penutur asli | 745 baris | **hanya uji** (lisensi non-komersial) |
| Papan nama | Wikimedia Commons | 43 baris | belum dipakai; menunggu diperiksa pembaca aksara |

Cara korpus dibuat: teks artikel dipecah menjadi baris 20–79 karakter, dialihaksarakan, lalu disaring. Dari
1.158.012 baris kandidat, 95,82% lolos uji bolak-balik; sesudah baris kembar dibuang tersisa 1.034.357 baris.

**Citra latih tidak pernah disimpan.** Tiap baris teks dirender menjadi citra saat pelatihan, dengan font, ukuran,
dan kerusakan yang diacak.

### Pembagian data (90/5/5)

| Bagian | Baris | Porsi | Gunanya |
|---|---:|---:|---|
| Latih | 931.958 | 90,1% | bahan belajar model |
| Validasi | 51.756 | 5,0% | dicek selama pelatihan untuk memilih model dan pengaturan; model tidak belajar darinya |
| Uji | 50.643 | 4,9% | disimpan untuk angka yang dilaporkan (G1, G2) |

- Dibagi **per artikel**, sehingga tidak ada kalimat yang sama di dua bagian (kebocoran 0).
- Rasio 80/20 atau 70/15/15 cocok untuk data ribuan contoh. Di sini 5% sudah 50 ribu baris, lebih dari cukup untuk
  angka yang stabil.
- Data cetak nyata tidak dibagi: semuanya untuk uji.

## 9. Bagaimana modelnya dilatih?

- **Bertahap, tiap tahap melanjutkan model sebelumnya:** dasar dengan 2 font → ditambah 8 font dan kerusakan yang
  meniru pindaian → lanjutan → lanjutan dengan jarak antar suku kata yang diacak (model resmi).
- **Jumlah:** 6.298 langkah di lima tahap, tiap langkah 32 citra, jadi sekitar 201 ribu citra. Hitungannya langkah,
  bukan epoch, karena citra selalu dibuat baru. Tahap terakhir (model resmi, 1.500 langkah, 48.000 citra) memakai
  48.000 baris teks yang berbeda; seluruh rantai memakai sekitar 64.600 baris berbeda, 6,9% bagian latih, jadi
  bagian latih jauh dari habis.
- **Pengaturan:** AdamW, laju belajar naik-turun satu siklus (OneCycle, puncak 1e-3 di tahap dasar dan 3e-4 sampai
  5e-4 di tahap lanjutan), pemotongan gradien 5.
- **Kerusakan citra (augmentasi):** 12 jenis, antara lain buram, bising, miring, kontras, potongan rapat, tebal-tipis
  goresan, hitam-putih, dan bintik.
- **Perangkat:** laptop tanpa kartu grafis NVIDIA (Intel Core Ultra 7 165U, grafis bawaan lewat PyTorch XPU).

## 10. Bagaimana mengukurnya?

- CER dihitung per karakter pada urutan Unicode, sesudah teks dinormalkan (NFC).
- Angka resmi sintetis memakai 10.000 baris dari bagian uji; angka cetak nyata memakai seluruh 745 baris.
- Perbandingan dua model pada data nyata memakai selang kepercayaan 95% (bootstrap per halaman).
- Untuk percobaan penting dibuat **model kontrol** yang dilatih sama lamanya tanpa perlakuan, supaya pengaruh
  perlakuan terpisah dari pengaruh tambahan pelatihan.

## 11. Apa hasilnya?

Model resmi (`fase7_track`):

| Data | CER |
|---|---:|
| Sintetis bersih (G1) | 0,27% |
| Sintetis rusak berat (G2) | 1,20% |
| Cetak nyata (G3) | 21,46% |
| Cetak nyata, spasi diabaikan | 20,99% |

Perjalanan galat pada cetak nyata:

| Tahap | CER cetak nyata |
|---|---:|
| 2 font inti (`fase5_core`) | 66,6% |
| ditambah 8 font (`fase5_fonts`) | 37,2% |
| lanjutan (`fase6_ctrl`) | 32,2% |
| jarak antar suku kata diacak (`fase7_track`, resmi) | 21,5% |

## 12. Apa temuan utamanya?

1. **Ragam font paling menentukan.** Menambah 8 font menurunkan galat cetak nyata 29 poin (66,6% → 37,2%) dengan
   lama pelatihan dan kerusakan citra yang sama.
2. **Jarak antar suku kata.** Cetakan nyata lebih renggang daripada hasil render, dan model membacanya sebagai spasi
   kata. Melatih dengan jarak yang diacak menurunkan galat 9,3 poin terhadap model kontrol (30,75% → 21,46%; selang
   kepercayaan 95% dari −11,9 sampai −6,8). Spasi yang dikeluarkan turun dari 2.201 menjadi 145; jawaban benarnya 110.
3. **Kerusakan yang meniru pindaian lebih berguna daripada kerusakan umum.** Dalam uji satu per satu, potongan rapat
   menurunkan galat cetak nyata 14,6 poin dan tebal-tipis goresan 10,5 poin (sekali jalan, jadi angkanya kasar).
4. **Aksara langka (murda, swara, adeg-adeg).** Menyisipkannya ke data latih membuat aksara itu mulai terbaca (dari
   0% menjadi sekitar 50% pada baris nyata), tetapi model juga jadi sering mengeluarkannya di tempat yang salah.
   Hasil bersihnya tidak berubah (21,18%), jadi cara ini belum dipakai di model resmi.
5. **Sisa galat sekarang adalah salah baca bentuk huruf cetak**, bukan lagi spasi atau kerusakan citra.

## 13. Apa kelemahannya?

- **Sasaran cetak nyata belum tercapai:** 21,46% terhadap target 8%.
- **Tidak ada data nyata untuk validasi.** Semua 745 baris dipakai untuk uji, sehingga pemilihan model ikut melihat
  data uji dan angka 21,46% sedikit terlalu bagus.
- **Data nyata sempit.** Sebagian besar berasal dari satu majalah dengan gaya cetak yang sama, jadi belum mewakili
  cetakan lain.
- **Font uji sintetis bukan font yang benar-benar baru:** ternyata sekeluarga dengan salah satu font latih, jadi G1
  dan G2 tidak mengukur kemampuan membaca font asing.
- **Tiap percobaan hanya sekali jalan,** sehingga selisih kecil antarmodel (di bawah 2–3 poin) belum bisa dibedakan
  dari kebetulan.
- **Aksara langka belum terbaca** oleh model resmi: 0 dari 495 kemunculan pada data nyata.
- **Belum diperiksa pembaca aksara:** hasil render font (termasuk 8 font tambahan) baru lolos pemeriksaan otomatis.
  Ada cacat data latih yang sudah diketahui dan sengaja belum diperbaiki supaya percobaan tetap sebanding, antara
  lain satu font tambahan yang pasangannya tidak menumpuk di lingkungan pelatihan (sekitar 10% contoh).

## 14. Selain OCR, ada apa lagi?

Empat tahap, masing-masing diukur sendiri dan ditampilkan baik dari jawaban benar maupun dari keluaran OCR, supaya
kesalahan OCR tidak terbaca sebagai kesalahan tahap berikutnya.

| Tahap | Cara | Ukuran |
|---|---|---|
| 1. OCR | CRNN + CTC | CER 21,46% pada cetak nyata |
| 2. Alih aksara ke Latin | aturan tetap | galat 7,1% terhadap alih aksara manusia pada 745 baris |
| 3. Arti bahasa Indonesia | model terjemahan NLLB-200 (600 juta parameter), dijalankan lokal | dari alih aksara manusia: chrF 36,2 / BLEU 10,5; dari keluaran OCR model lama: chrF 19,4 / BLEU 1,0 |
| 4. Tingkat tutur | daftar kata penanda ngoko, madya, krama | pada 745 baris: tak tentu 328, ngoko 255, krama 155, madya 6, campur 1 |

Aplikasi web lokal (Laravel) menampilkan semuanya: Ringkasan, Perbandingan, Ablasi, Penjelajah baris, Kesalahan
aksara, Demo (unggah potongan baris), Kamus, dan Terjemahan.

## 15. Alat apa yang dipakai?

- **Model dan data:** Python 3.12, PyTorch, Pillow dengan RAQM/HarfBuzz untuk merender aksara.
- **Aplikasi web:** Laravel 12 dengan Livewire, PostgreSQL, layanan model lewat FastAPI.
- **Terjemahan:** NLLB-200-distilled-600M.

## 16. Rujukan

- Shi, Bai, Yao (2015). *An End-to-End Trainable Neural Network for Image-based Sequence Recognition and Its
  Application to Scene Text Recognition.* (CRNN)
- Graves, Fernández, Gomez, Schmidhuber (2006). *Connectionist Temporal Classification: Labelling Unsegmented
  Sequence Data with Recurrent Neural Networks.* (CTC)
- NusaAksara, ACL 2025. <https://aclanthology.org/2025.acl-long.1377/> (data uji cetak nyata)
- Wikipedia bahasa Jawa, salinan 1 November 2023, lisensi CC BY-SA (korpus teks)
