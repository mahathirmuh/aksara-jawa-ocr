# Penjelasan Paper untuk Presentasi ke Dosen

**Paper:** *Printed Javanese Script Recognition with a CRNN–CTC Model Trained Entirely on Synthetic Line Images*
**Sumber:** `docs/paper/main.tex` (versi 19 Oktober 2026, model resmi `fase9_ctrl`)

Dokumen ini ditulis sebagai naskah bicara mahasiswa kepada dosen. Teks dalam tanda kutip adalah kalimat yang bisa diucapkan langsung. Setiap bagian diikuti poin "kalau ditanya".

> **Cek dulu sebelum presentasi:** pastikan yang dikompilasi di Overleaf adalah `main1.tex` versi terbaru (G3 = 20,31%, ada tabel cetak/tulisan tangan dan NED), bukan `main.tex` lama (G3 = 21,46%, "745 real printed lines"). Dua versi itu angkanya berbeda.

---

## 0. Ringkasan satu menit

"Teks cetak beraksara Jawa hampir seluruhnya hanya ada sebagai gambar, dan data berlabelnya sangat sedikit. Kami membangun pengenal teks tingkat baris dengan model CRNN–CTC berukuran 4,6 juta parameter, dan melatihnya **sepenuhnya dari citra sintetis**: teks Wikipedia Jawa dirender dengan font lalu dirusak supaya mirip pindaian. Tidak ada satu pun citra nyata yang dipakai untuk melatih.

Pada 308 baris cetak nyata, model mencapai kesalahan karakter (CER) 12,34%, atau 10,77% dengan beam search dan model bahasa. Pada semua 745 baris nyata, termasuk 437 baris tulisan tangan, CER-nya 20,31%, belum mencapai target rencana kerja kami 8%. Percobaan terkontrol menunjukkan selisih sintetis ke nyata sebagian besar bisa ditutup dengan ragam font dan pengacakan jarak antar suku kata. Pada baris cetak yang sama, GPT, Claude, dan Tesseract salah 77 sampai 100 persen, sedangkan model kami sekitar 12 persen."

---

## 1. Latar belakang dan masalah (Introduction)

**Isi:**
- Aksara Jawa dipakai di buku, majalah lama, papan nama, dan naskah, tetapi umumnya hanya tersedia sebagai gambar, sehingga tidak bisa dicari, disalin, atau dialihaksarakan otomatis.
- Dua kesulitan:
  1. **Data berlabel langka.** Set publik terbesar yang kami ketahui hanya 745 baris (NusaAksara), dan hanya 308 yang cetak.
  2. **Aksara rumit.** Aksara Jawa adalah abugida: tanda-tanda mengelilingi huruf dasar dari empat sisi, jadi satu kolom piksel bisa memuat beberapa karakter.
- **Ide:** cetakan dihasilkan lewat font, jadi kita bisa merender teks dengan font dan melatih dari hasilnya. Pendekatan sintetis terbukti untuk teks pemandangan (Jaderberg 2014, Gupta 2016), tetapi belum jelas untuk aksara kompleks dengan data sedikit.

**Dua pertanyaan penelitian:**
1. Seberapa akurat model yang hanya dilatih dari citra sintetis membaca baris aksara Jawa cetak, pada data sintetis dan nyata?
2. Faktor apa yang paling mengecilkan selisih antara sintetis dan cetakan nyata?

**Kontribusi:**
1. Pipeline OCR tingkat baris yang menangani tanda pra-dasar (taling) dengan melatih pada urutan visual dan men-decode ke urutan logis, dengan aturan yang diturunkan dari mesin shaping, bukan ditulis tangan.
2. Generator data sintetis: sampai 10 font, 12 degradasi, augmentasi jarak antar suku kata, dan penulisan ulang ke ejaan baku.
3. Eksperimen terkontrol dengan selang kepercayaan bootstrap per halaman, dilaporkan terpisah untuk baris cetak dan tulisan tangan.
4. Perbandingan pada baris uji yang sama dengan VLM zero-shot, Tesseract, dan varian Transformer, memakai skala galat yang dibatasi 0–100%.
5. Laporan jujur tentang yang gagal dan keterbatasan evaluasi.

**Kalau ditanya "kenapa penting?":** "Aksara Jawa adalah warisan budaya yang hampir semua sumbernya terkunci dalam gambar. Pengenal yang bisa dilatih tanpa data berlabel mahal membuka jalan bagi digitalisasi."

---

## 2. Penelitian terkait (Related Work)

- **Tanpa segmentasi:** CRNN (Shi dkk., 2017) menumpuk CNN, BiLSTM, dan lapisan CTC; membaca satu baris tanpa memotong per karakter. Ini yang kami pakai.
- **Transformer** (misalnya TrOCR) kuat, tetapi umumnya dilatih dengan data nyata jauh lebih banyak dari yang ada untuk aksara ini. Kami mengujinya langsung di Bagian 8.
- **Data sintetis:** terbukti untuk teks pemandangan; kami menelaah bagian mana dari resep sintetis yang menentukan.
- **Aksara Jawa:** diatur di blok Unicode U+A980–U+A9DF. Sepengetahuan kami, riset OCR sebelumnya berfokus pada karakter tunggal atau klasifikasi berbasis segmentasi. NusaAksara (ACL 2025) adalah benchmark pertama yang menguji OCR tingkat baris untuk beberapa aksara Indonesia, dan melaporkan model multimodal umum buruk pada baris Jawa.

**Kalau ditanya "apa bedanya dengan NusaAksara?":** "Mereka menguji model yang sudah ada dan menunjukkan kegagalannya. Kami membangun dan melatih pengenal, lalu mengujinya pada data mereka."

> **Catatan jujur:** bagian ini di paper masih memuat TODO untuk menambah pustaka OCR aksara Jawa terdahulu. Jangan menyatakan "yang pertama" tanpa kualifikasi; pakai "sepengetahuan kami".

---

## 3. Mengapa aksara Jawa sulit bagi CTC

Empat sifat yang membentuk desain:

| Sifat | Arti | Akibat |
|---|---|---|
| **Pasangan bertumpuk** | Konsonan + pangkon + konsonan kedua digambar di bawah konsonan pertama; bisa sampai tiga tingkat. Pengecualian ha, sa, pa yang ditulis di samping. | Butuh ruang vertikal besar |
| **Tanda di empat sisi** | Atas, bawah, kanan, kanan-bawah | Satu kolom piksel memuat beberapa karakter |
| **Tanda pra-dasar** | *Taling* (U+A9BA) digambar di **kiri** huruf dasar tetapi disimpan **sesudahnya** di Unicode | Urutan Unicode melanggar sifat monoton CTC (kiri ke kanan) |
| **Tinggi** | Tumpukan butuh banyak tinggi | Tinggi 32 piksel (standar CRNN untuk Latin) tidak cukup |

**Keputusan desain:** tinggi citra 96 piksel; model membaca satu baris penuh.

---

## 4. Metode

### 4.1 Korpus dan tokenizer
- **Korpus:** Wikipedia Jawa (snapshot 2023-11-01, 70.923 artikel). Teks Latin dialihaksarakan dengan transliterator berbasis aturan yang kami tambal untuk cacat sistematis (konsonan akhir tanpa pangkon, digraf th/dh/ng/ny yang terpecah). Baris yang gagal bolak-balik lewat tokenizer dibuang.
- **Hasil:** 1.034.357 baris, dibagi **per artikel** menjadi latih/validasi/uji = 931.958 / 51.756 / 50.643 (sekitar 90/5/5), jadi tidak ada artikel yang muncul di dua bagian.
- **Tokenizer:** semua string dinormalkan NFC. Charset **92 simbol ditambah blank CTC = 93 kelas** (blank di indeks 0).
- **Urutan visual:** HarfBuzz dijalankan pada tiap suku kata dengan tiga font. Tanda dianggap pra-dasar bila pada mayoritas kemunculannya diletakkan sebelum huruf dasar. Hasilnya tepat dua tanda: taling dan *dirga mure* (U+A9BB), masing-masing 100%. Keduanya dipindah ke awal suku kata. Decode membalikkannya, dan CER selalu dihitung pada urutan logis.
- **Uji G4:** tokenizer bolak-balik pada seluruh 1.034.357 baris tanpa satu pun gagal.

### 4.2 Render sintetis (citra tidak pernah disimpan)
- Citra dibuat saat training berjalan, lalu dibuang. Render wajib memakai mesin tata letak Raqm; tanpa itu, pasangan tidak menumpuk **secara senyap**. Kode meng-assert Raqm saat mulai.
- **Font:** sepuluh font (Noto Sans Javanese, Tuladha Jejeg versi OpenType, dan delapan font tambahan). Tuladha Jejeg asli hanya punya tabel Graphite sehingga dirender tanpa pasangan; hanya versi OpenType yang dipakai.
- **Dua cacat font** ditemukan terlambat: BasaJan dirender tanpa shaping di lingkungan training, dan NewKramawirya menggambar *pada lungsi* sesudah pangkon dengan glyph *pada lingsa* (satu gambar, dua kemungkinan label). Tahap terakhir membuang font pertama dan merender baris terdampak dengan font lain, jadi memakai **sembilan font**.
- **Font uji:** Javanese Text (Microsoft), tidak dipakai merender data latih.
- **Degradasi:** dua belas operasi, masing-masing berpeluang 0,5: blur, noise, rotasi, kontras, dan operasi peniru pindaian (potong rapat, ketebalan goresan, binarisasi, speckle). Operasi peniru pindaian ditambahkan karena citra nyata hitam-putih, tebal, berbintik, dan terpotong rapat, sedangkan sintetis yang diburamkan tampak abu-abu dan halus.
- **Jarak:** 87% baris nyata tidak punya spasi. Kami menambahkan (i) membuang spasi dari teks dan label dengan peluang 0,5, dan (ii) ***syllable tracking***: baris dirender per suku kata dengan jarak tambahan seragam 0 sampai 0,3 em per baris.
- **Ejaan:** korpus memakai ejaan sederhana hasil transliterator, sedangkan cetakan memakai ejaan baku (*nya* sebelum *ca/ja*, *pa cerek*, *nga lelet*, *keret*, angka diapit *pada pangkat*). Pada dua tahap terakhir, lima aturan penulisan ulang mengubah separuh baris latih ke ejaan baku sebelum dirender.

### 4.3 Model
Alur: **citra → CNN → BiLSTM → CTC → teks logis.**

| Bagian | Parameter | Fungsi |
|---|---|---|
| CNN, tujuh lapis konvolusi (kanal 32, 64, 128, 256), tinggi 96 → 3, lebar diperkecil 4× | 1.716.704 | "Mata": bentuk goresan |
| Proyeksi (768 → 256) | 196.864 | Menyiapkan urutan fitur |
| BiLSTM, 2 lapis, 256 unit per arah | 2.629.632 | "Konteks" dua arah |
| Lapisan keluaran (512 → 93) | 47.709 | Skor 93 kelas per posisi |
| **Total** | **4.590.909** | |

- **Parameter** adalah angka (bobot dan bias) yang disetel training. Jumlahnya ditentukan arsitektur, nilainya dipelajari dari data.
- **Packing:** barisan dikemas sebelum LSTM memakai **lebar asli** citra, bukan lebar setelah padding. Tanpa itu, frame padding tidak pernah diawasi CTC dan model mengeluarkan simbol palsu di sana saat inferensi (uji overfit 32 sampel: CER 1,12% tanpa packing, 0,07% dengan kondisi yang sama).
- **Normalisasi kontras per citra** (median latar → 0, persentil 1 tinta → 1) mencegah anjloknya CER dari 0,9% ke 74,5% pada citra berkertas abu-abu.
- **Decoding:** angka resmi memakai greedy. Opsi lain: beam search lebar 16 digabung model bahasa karakter 5-gram (penghalusan Witten–Bell) dari 300.000 baris latih (separuhnya berejaan baku). Bobotnya disetel pada baris dev sintetis, bukan pada data uji.

### 4.4 Training
- AdamW, jadwal one-cycle (puncak 1e-3, lalu 3e-4 sampai 5e-4 pada tahap berikutnya), gradient clipping 5, batch 32, PyTorch, laptop tanpa GPU NVIDIA (iGPU Intel lewat XPU).
- **Tujuh run berurutan**, masing-masing melanjutkan sebelumnya: dasar (2 font, tanpa degradasi) → degradasi peniru pindaian → delapan font tambahan → langkah tambahan → *syllable tracking* → ejaan baku → perbaikan font.
- Total **9.298 langkah, 297.504 sampel, 64.595 baris berbeda**, hanya 6,9% bagian latih.
- Perlakuan dipilih berdasarkan aturan analisis yang ditulis sebelum hasilnya keluar. Sebagian aturan memakai CER baris cetak pada data uji, jadi data uji ikut memandu pemilihan model (lihat keterbatasan).

---

## 5. Pengaturan eksperimen

### 5.1 Empat gerbang

| Gerbang | Ujian | Target |
|---|---|---|
| **G1** | 10.000 baris sintetis bersih, font uji yang tidak dipakai melatih | CER < 2% |
| **G2** | Teks dan font sama, citra dirusak berat | CER < 5% |
| **G3** | Semua 745 baris nyata NusaAksara (lisensi non-komersial, hanya untuk uji) | CER < 8% |
| **G4** | Teks → kode → teks pada seluruh korpus | 100% |

### 5.2 Baris cetak dan tulisan tangan
Pemeriksaan visual per halaman atas 92 halaman NusaAksara menunjukkan **20 halaman (437 dari 745 baris, 51,0% karakter) adalah tulisan tangan** atau contoh huruf gambar tangan, bukan cetak. Tulisan tangan di luar cakupan kami, tetapi G3 tetap dihitung atas 745 baris agar target tidak dilonggarkan diam-diam. CER baris cetak (308 baris, 72 halaman) dilaporkan di sampingnya sebagai ukuran dalam cakupan, dan tulisan tangan dilaporkan terpisah. **Pembagian ini belum diperiksa manusia.**

### 5.3 Asal target 2% / 5% / 8%
"Target itu adalah target rencana kerja kami sendiri yang ditetapkan sebelum eksperimen pertama, **bukan standar**. Kami tidak mengetahui standar CER OCR yang disepakati. Sebagai konteks:"
- **Holley (2009, D-Lib Magazine, OCR koran lama):** baik 98–99% akurat, rata-rata 90–98%, buruk di bawah 90%. Holley sendiri mencatat tidak ada kesepakatan apakah itu per karakter atau per kata, dan batas "dapat diterima" belum ada.
- **NusaAksara, validasi anotasi:** transkripsi gambar Jawa oleh dua manusia (anotator dan validator) berbeda 5,4% karakter.
- **NusaAksara, uji OCR:** semua model yang diuji, termasuk PP-OCRv3 yang di-fine-tune dan GPT-4o, CER di atas 100% pada aksara Jawa.
- Jadi target 8% hanya 2,6 poin di atas selisih dua manusia dan jauh di bawah hasil terbitan untuk data ini: **ambisius, bukan level yang pernah dicapai sistem terbitan.**

### 5.4 Metrik dan statistik
- **CER = (S + D + I) / N:** salah ganti + hilang + tambahan, dibagi jumlah karakter referensi (jarak Levenshtein). **Bisa melebihi 100%** karena sisipan tidak dibatasi.
- **NED** (jarak edit ternormalisasi, tingkat korpus) = jumlah suntingan / jumlah panjang terpanjang (label atau keluaran) per baris. **Selalu 0–100%.** Varian per-baris dari normalisasi ini dipakai di kompetisi ICDAR 2019 (Sun dkk.). Dipakai untuk membandingkan metode.
- Juga dilaporkan CER tanpa spasi (label hampir tanpa spasi) dan varian dengan margin 6% (potongan nyata terpotong rapat).
- **Selang kepercayaan 95% bootstrap per halaman:** data diambil ulang per halaman, bukan per baris, karena baris dalam satu halaman saling mirip. Lebih konservatif.
- **Kontrol:** tiap perlakuan dibandingkan dengan run yang melanjutkan dari checkpoint sama dengan jumlah langkah dan jadwal belajar sama. Satu resep kontrol dilatih dua kali untuk mengukur derau antar-run.

---

## 6. Hasil

### 6.1 Gerbang (Tabel I)

| Gerbang | Data | Target | Hasil | Lolos |
|---|---|---|---|---|
| G1 | 10.000 sintetis bersih | < 2% | **0,23%** | ya |
| G2 | 10.000 sintetis rusak | < 5% | **0,72%** | ya |
| G3 | 745 baris nyata | < 8% | **20,31%** | **belum** |
| | 308 cetak | | 12,34% | |
| | 437 tulisan tangan | | 27,96% | |
| G4 | bolak-balik tokenizer | 100% | 100% | ya |

"Dengan margin 6% G3 menjadi 18,85%, dengan spasi dibuang 19,82%, dan 7,8% baris terbaca persis. Pada data sintetis hasilnya sangat baik, tetapi pada data nyata target belum tercapai. Ini menegaskan bahwa lulus uji sintetis tidak menjamin bagus pada cetakan nyata."

### 6.2 Perbandingan dengan metode lain (Tabel II, Gambar 2)
- **Protokol:** semua metode membaca potongan yang sama dan dinilai dengan aturan yang sama (NFC, hanya baris baru dan tab di ujung yang dibuang, tanpa pembersihan lain, jadi huruf Latin atau penjelasan dihitung salah). Satu prompt bahasa Inggris untuk semua VLM, **dikunci sebelum ada hasil** (sidik 6e50187e14c8).
- GPT-4o dan GPT-5.6 Sol lewat OpenAI Responses API dengan setelan bawaan. Claude Opus 5.5 membaca salinan citra bernama acak lewat sesi agen paralel. Tesseract 5.4 memakai model `jav` (bahasa Jawa beraksara **Latin**, karena tidak ada model aksara Jawa). Claude dan GPT-5.6 Sol hanya membaca baris cetak. **Tiap pembanding membaca baris uji sekali.**

| Metode | NED cetak | CER cetak |
|---|---|---|
| CRNN + beam + LM (kami) | **10,68%** | 10,77% |
| **CRNN greedy (resmi, kami)** | **12,22%** | 12,34% |
| Claude Opus 5.5 | 77,23% | 83,61% |
| GPT-5.6 Sol | 85,42% | 94,13% |
| GPT-4o | 85,99% | 111,97% |
| Tesseract 5.4 | 99,72% | 109,33% |

- Selisih NED Claude terhadap model resmi: +65,01 poin (selang 95% [+62,84; +66,95]).
- Tidak ada pembanding yang membaca satu baris pun persis; model kami 11,69% baris persis.
- Karena CER GPT-4o dan Tesseract melewati 100%, kami memakai NED di grafik.
- Praktis: model kami berjalan offline, 0,22 detik per baris di CPU. GPT-5.6 Sol rata-rata 117 detik dan 7.226 token keluaran per baris.

**Cara membaca Gambar 2:** semakin pendek batang, semakin baik; gelap = model kami, terang = pembanding.

### 6.3 Apa yang menutup selisih (Tabel IV dan V–VII)

CER (%) sepanjang rantai training, tiap baris melanjutkan sebelumnya:

| Tahap | Cetak | Tulisan tangan | Semua |
|---|---|---|---|
| 2 font inti + degradasi (kontrol) | 54,98 | 77,74 | 66,59 |
| + 8 font tambahan | 34,84 | 39,55 | 37,25 |
| + 1.500 langkah | 27,55 | 36,60 | 32,17 |
| + *syllable tracking* | 13,80 | 28,81 | 21,46 |
| + ejaan baku | 12,63 | 27,75 | 20,35 |
| + perbaikan font (**resmi**) | **12,34** | **27,96** | **20,31** |
| dengan beam + LM | 10,77 | 24,31 | 17,68 |

**Temuan 1, ragam font:** dua run identik kecuali delapan font tambahan. Efek pada baris cetak −20,13 poin (selang [−22,53; −17,81]) dan pada tulisan tangan −38,19. **Faktor tunggal terbesar.**

**Temuan 2, degradasi peniru pindaian:** ablasi kumulatif 12 run × 600 langkah, satu seed. Tujuh operasi generik mengubah G3 hanya −2,4 poin (kecuali kontras, −14,8), sedangkan empat operasi peniru pindaian −28,6 poin, terutama potong rapat (−14,6) dan ketebalan goresan (−10,5). Ablasi ini dijalankan sebelum baris dipisah cetak/tangan, jadi G3 di sini atas 745 baris.

**Temuan 3, jarak antar suku kata:** setelah tahap font, kesalahan terbesar adalah **spasi palsu**: model tanpa augmentasi jarak mengeluarkan 2.201 spasi pada baris nyata, padahal referensi hanya 110. Dengan tracking tinggal 145. Efek terhadap kontrolnya: −13,88 poin pada baris cetak ([−15,97; −11,50]) dan −9,29 pada semua baris, sedangkan CER tanpa spasi tidak berubah (−0,28, [−0,81; +0,21]): perbaikannya berasal dari spasi, bukan bentuk huruf.

**Bukti mekanisme (Tabel spasi palsu per 100 batas suku kata):**

| Jarak (em) | 0 | 0,1 | 0,2 | 0,3 | 0,45 | 0,6 |
|---|---|---|---|---|---|---|
| Kontrol | 0 | 15,3 | 84,3 | 92,5 | 94,2 | 87,6 |
| Tracking | 0 | 0 | 0 | 0 | 4,1 | 67,5 |

"Gejala pada data nyata bisa direproduksi pada data sintetis, dan perlakuan kami menghilangkannya. Di luar rentang latih, yaitu 0,6 em, kegagalan kembali muncul, jadi cetakan yang lebih renggang perlu rentang pengacakan lebih lebar."

**Temuan 4, ejaan baku:** lima bentuk ejaan baku muncul 212 kali di label nyata. Model dengan ejaan baku membaca 159 benar (kontrol 64), selisih +44,8 poin ([+35,8; +53,1]), presisi 81,3%. CER cetak −0,33 ([−1,04; +0,42]), tidak memburuk pada 575 baris tanpa bentuk itu.

**Temuan 5, perbaikan font:** bukan perbandingan terkontrol (tahap terakhir). Dibanding tahap sebelumnya, CER cetak −0,29 ([−0,93; +0,28]), G2 membaik dari 0,98% ke 0,72%.

### 6.4 Decoding (Tabel VII)
Beam search dengan model bahasa karakter menurunkan CER model resmi 1,56 poin pada baris cetak dan 2,63 pada semua baris; 329 dari 745 baris membaik dan 84 memburuk. Beam tanpa model bahasa hanya −0,18 poin pada cetak, dan model bahasa berejaan korpus −1,43. **Hampir seluruh manfaat berasal dari model bahasa.** Angka resmi tetap greedy.

### 6.5 Arsitektur: BiLSTM atau Transformer (Tabel IX)
BiLSTM diganti encoder Transformer 4 lapis (4 kepala, FF 768, posisi sinusoidal, masker padding) pada CNN yang sama: **4,57 juta lawan 4,59 juta parameter**, dilatih lewat rantai tahap yang sama, satu run per arsitektur. Setelah tahap dasar keduanya tak terbedakan (−2,00, [−4,97; +1,03]); di semua tahap berikutnya BiLSTM lebih baik 1,58 sampai 9,75 poin, dan **+1,77 poin ([+1,14; +2,35]) di akhir rantai**. Pada gerbang sintetis (2.000 baris): Transformer G1 0,41% / G2 1,26% lawan BiLSTM 0,27% / 0,74%. "Dengan anggaran latih ini BiLSTM lebih baik. Transformer mungkin menyusul bila dilatih jauh lebih lama; itu belum kami uji."

### 6.6 Hasil negatif dan campuran
- **Aksara langka** (44 karakter, masing-masing hanya di 100 baris latih): sisipan versi pertama menaikkan CER cetak 4,20 poin; versi yang disaring sempat −0,80 ([−1,32; −0,28]), tetapi saat diulang pada model resmi hanya −0,44 ([−1,00; +0,07]), sedangkan CER baris cetak tanpa aksara langka malah naik +1,52 ([+0,68; +2,33]) dan hanya 48,1% keluaran langka benar. **Tidak dipakai**, sehingga model resmi tidak membaca aksara langka (murda, adeg-adeg).
- **Render miring (italic):** −8,10 poin pada tulisan tangan tetapi +0,75 ([+0,15; +1,39]) pada cetak. Tidak dipakai.
- **Pecahan baris tetangga:** cetak +0,38 ([−0,32; +1,15]). Tidak dipakai.
- **Derau antar-run:** resep yang sama dilatih dua kali dari checkpoint sama: cetak −0,04 ([−0,59; +0,44]), tulisan tangan −2,89, semua −1,50. Selisih di bawah sekitar 1 poin pada cetak, atau 2–3 poin pada semua baris, dianggap derau.

### 6.7 Tahap lanjutan (bukan kontribusi utama)
Hasil OCR diteruskan ke aplikasi web: transliterasi berbasis aturan (CER 7,1% terhadap transliterasi manusia), terjemahan NLLB-200 600M (dari transliterasi manusia chrF 38,6 / BLEU 11,6; **dari keluaran OCR chrF 19,1 / BLEU 0,5**), dan penggolong tingkat tutur berbasis kamus. Tiap tahap dinilai dua kali (dari label manusia dan dari keluaran OCR) supaya kesalahan OCR tidak terbaca sebagai kesalahan tahap lain. Penurunan chrF dari 38,6 ke 19,1 menunjukkan kesalahan OCR sekitar 20% sudah cukup merusak terjemahan.

---

## 7. Keterbatasan (sampaikan sendiri, jangan menunggu ditanya)

1. **Tidak ada set validasi nyata.** Baris nyata hanya untuk uji, tetapi dievaluasi paling sedikit 58 kali selama pengembangan dan beberapa aturan pemilihan memakainya. Angka kami **sedikit optimis**; tiap pembanding membaca baris sekali.
2. **Data nyata sempit dan campuran.** Sebagian besar baris cetak berasal dari satu majalah; 94% potongan terpotong rapat; 437 dari 745 baris adalah tulisan tangan, dan klasifikasi per halaman itu **belum diperiksa manusia**.
3. **Font uji sekeluarga dengan font latih.** Javanese Text dan CarakanJawa memakai lebar maju hampir sama dan bentuk nyaris identik, jadi G1 dan G2 sebagian mengukur generalisasi dalam satu keluarga font.
4. **Cacat data latih** (BasaJan tanpa shaping, NewKramawirya salah glyph) dipertahankan pada semua perbandingan sebelum tahap akhir agar run tetap sebanding; tahap akhir membuangnya.
5. **Satu run per lengan.** Derau hanya terukur sekali; selisih di bawah sekitar satu poin pada baris cetak tak terbedakan dari derau. Efek font dan tracking jauh di atasnya.
6. **Pembanding.** VLM dipakai zero-shot dengan satu prompt dan mungkin pernah melihat citra NusaAksara saat pra-latih; Tesseract tidak punya model aksara Jawa. Angka mereka menunjukkan hasil tanpa adaptasi, bukan kemampuan terbaiknya.
7. **Cakupan.** Hanya baris tunggal cetak; analisis tata letak, tulisan tangan, dan naskah lontar di luar cakupan.

---

## 8. Kesimpulan

"Model CRNN–CTC 4,6 juta parameter yang dilatih hanya dari teks yang dirender membaca aksara Jawa sintetis dengan CER di bawah 1% dan baris cetak nyata dengan 12,34%, atau 10,77% dengan beam search dan model bahasa. Pada seluruh 745 baris nyata, termasuk tulisan tangan, CER-nya 20,31%, belum mencapai target rencana kerja 8%. Faktor terbesar yang menutup selisih sintetis ke nyata adalah ragam font dan pengacakan jarak antar suku kata. Ejaan baku membuat model membaca bentuk ejaan baku tanpa mengubah CER keseluruhan, sedangkan sisipan aksara langka dan render miring tidak menolong cetak. Pada baris cetak yang sama, VLM zero-shot dan Tesseract jauh tertinggal, dan Transformer berukuran sama 1,8 poin lebih buruk dari BiLSTM.

Pekerjaan berikutnya: baris cetak nyata dari beberapa sumber untuk latihan dan validasi, font yang lebih dekat dengan cetakan, penanganan terpisah untuk tulisan tangan, dan cara lain menangani aksara langka."

---

## 9. Tanya jawab yang mungkin muncul

### Tentang masalah dan desain
| Pertanyaan | Jawaban |
|---|---|
| Mengapa tingkat baris, bukan karakter? | Dokumen nyata berbentuk baris, dan satu kolom piksel aksara Jawa bisa memuat beberapa karakter, sehingga pemotongan per karakter rapuh. CTC membaca satu baris utuh. |
| Mengapa tinggi 96 piksel? | Tumpukan pasangan (sampai tiga tingkat) butuh ruang vertikal; 32 piksel yang standar untuk Latin tidak cukup. |
| Mengapa memakai urutan visual? | Taling digambar di kiri huruf dasar tetapi disimpan sesudahnya. CTC mengharuskan keluaran searah dengan citra kiri-ke-kanan. |
| Mengapa tidak pakai data nyata untuk latihan? | Hanya 745 baris dan lisensinya non-komersial, jadi hanya untuk uji. |
| Mengapa citra tidak disimpan? | Dibuat acak tiap kali, jadi model tidak pernah melihat citra yang persis sama, dan penyimpanan tidak diperlukan. |

### Tentang evaluasi
| Pertanyaan | Jawaban |
|---|---|
| Target 8% dari mana? | Target rencana kerja kami sendiri, bukan standar. Konteks: dua manusia berbeda 5,4% pada transkripsi citra yang sama (NusaAksara). |
| Mengapa G3 gagal padahal G1/G2 sangat baik? | Data nyata punya ciri yang tak tertiru sintetis: bentuk huruf cetak majalah, goresan tebal, tepi rapat, dan separuh baris uji adalah tulisan tangan. |
| Mengapa bootstrap per halaman? | Baris dalam satu halaman berkorelasi (tipografi sama); per baris akan terlalu optimis. |
| Mengapa memakai NED dan CER? | CER adalah angka gerbang tetapi bisa melebihi 100%; NED selalu 0–100% sehingga bisa digambar di grafik perbandingan. |
| Apakah data uji bocor? | Tidak pernah dipakai melatih. Tetapi dibaca berulang untuk memilih model, jadi angka kami sedikit optimis; itu tertulis di keterbatasan. |
| Mengapa margin 6% dan CER tanpa spasi tidak jadi angka resmi? | Margin hanya tampak menolong pada data uji, tidak pada dev sintetis; memilihnya berarti menyetel pada data uji. Angka resmi tetap apa adanya. |

### Tentang pembanding
| Pertanyaan | Jawaban |
|---|---|
| Adilkah membandingkan dengan GPT/Claude? | Semua membaca baris yang sama dengan aturan nilai yang sama dan satu prompt yang dikunci sebelum hasil; tetapi mereka zero-shot tanpa adaptasi dan mungkin pernah melihat data ini. Perbandingan menunjukkan "tanpa adaptasi", bukan batas kemampuan mereka. |
| Mengapa Tesseract hampir 100%? | Tidak ada model aksara Jawa; model `jav` adalah bahasa Jawa beraksara Latin, jadi keluarannya huruf Latin. |
| Mengapa Transformer kalah? | Dengan anggaran latih ini BiLSTM belajar lebih cepat; celah menyempit dari sekitar 10 poin menjadi 1,8 poin. Transformer mungkin menyusul bila dilatih jauh lebih lama; belum diuji. |

### Tentang parameter dan model (pertanyaan dasar)
| Pertanyaan | Jawaban |
|---|---|
| Apa itu parameter, dari mana angka 4,59 juta? | Parameter adalah bobot dan bias, disimpan sebagai matriks. Jumlahnya dihitung dari ukuran arsitektur (kanal CNN, 256 unit LSTM, 93 kelas); nilainya dipelajari lewat training dari data sintetis. |
| Apa itu kelas, mengapa 93? | Pilihan simbol yang boleh dikeluarkan model di tiap posisi: 92 karakter di charset ditambah blank CTC. |
| Apa itu CTC? | Cara melatih dan men-decode keluaran per posisi tanpa perlu tahu di kolom mana tiap karakter berada: di tiap posisi model memilih satu dari 93 kelas, lalu simbol kembar berurutan digabung dan blank dibuang. |
| Apa bedanya parameter dan augmentasi? | Parameter adalah isi model; augmentasi adalah variasi pada data latih. Ablasi augmentasi memakai model berukuran sama dan hanya mengubah data. |

### Tentang hasil yang mungkin dipersoalkan
| Pertanyaan | Jawaban |
|---|---|
| Apakah selisih −0,29 antara model resmi dan `fase8_std` bermakna? | Tidak; selang kepercayaannya memuat nol. Model resmi dipilih karena data latihnya lebih bersih (perbaikan font) dan G2 lebih baik, bukan karena G3. |
| Mengapa model resmi tidak membaca aksara langka? | Sisipan aksara langka tidak terbukti membantu baris cetak dan merugikan baris tanpa aksara langka (+1,52), jadi tidak dipakai. Konsekuensinya model memang tidak membaca murda dan adeg-adeg. |
| Apa makna "kontrol"? | Run yang meniru perlakuan persis kecuali satu hal yang diuji, sehingga selisih hanya bisa disebabkan hal itu. |
| Apakah satu run cukup? | Tidak sempurna. Satu run per lengan; derau antar-run baru terukur sekali (cetak sekitar 0,5 poin). Efek font (20 poin) dan tracking (14 poin) jauh di atasnya. |

---

## 10. Contekan angka kunci

| Hal | Angka |
|---|---|
| Parameter model | 4.590.909 (Transformer 4.571.709) |
| Kelas | 93 (92 karakter + blank) |
| Korpus | 1.034.357 baris; 931.958 / 51.756 / 50.643 |
| Rantai latih | 7 run, 9.298 langkah, 297.504 sampel, 64.595 baris berbeda (6,9% bagian latih) |
| G1 / G2 / G3 | 0,23% / 0,72% / 20,31% |
| G3 cetak / tulisan tangan | 12,34% (308 baris, 72 halaman) / 27,96% (437 baris, 20 halaman) |
| Beam + LM | cetak 10,77%, semua 17,68% |
| Margin 6% / tanpa spasi / baris persis | 18,85% / 19,82% / 7,8% |
| NED cetak | model resmi 12,22%; Claude 77,23%; GPT-5.6 Sol 85,42%; GPT-4o 85,99%; Tesseract 99,72% |
| Waktu baca | 0,22 detik per baris (CPU); GPT-5.6 Sol 117 detik |
| Efek font tambahan | −20,13 (cetak), −29,35 (semua) |
| Efek tracking | −13,88 (cetak), −9,29 (semua) |
| Ejaan baku | 159 benar lawan 64 dari 212 bentuk |
| Transformer lawan BiLSTM | +1,77 [+1,14; +2,35] cetak |
| Derau antar-run | cetak −0,04, tulisan tangan −2,89, semua −1,50 |
| Data uji dibaca | paling sedikit 58 kali |
| Pembanding target | manusia 5,4% (NusaAksara); pita Holley |
| chrF terjemahan | 38,6 (dari manusia), 19,1 (dari OCR) |

---

## 11. Urutan presentasi yang disarankan (sekitar 15 menit)

| Menit | Bagian |
|---|---|
| 0–1 | Ringkasan satu menit |
| 1–3 | Masalah, dua pertanyaan penelitian, kontribusi |
| 3–4 | Sifat aksara Jawa dan akibatnya bagi CTC |
| 4–7 | Metode: data sintetis, model, training |
| 7–8 | Evaluasi: gerbang, asal target, metrik |
| 8–10 | Hasil gerbang dan perbandingan metode |
| 10–12 | Apa yang menutup selisih (font, degradasi, jarak) |
| 12–13 | Arsitektur dan hasil negatif |
| 13–14 | Keterbatasan |
| 14–15 | Kesimpulan dan pekerjaan lanjutan |

**Tiga hal yang paling perlu ditekankan:**
1. Model dilatih **tanpa satu pun citra nyata**.
2. G3 **belum mencapai target**, dan kami melaporkannya apa adanya.
3. Angka kami **sedikit optimis** karena data uji dipakai berulang, sedangkan pembanding membaca sekali.
