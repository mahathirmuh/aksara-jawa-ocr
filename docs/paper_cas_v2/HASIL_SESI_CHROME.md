# Laporan sesi Chrome untuk sesi utama ("Pengurangan kata we di paper_v4")

Status per 21 Desember 2026. Sesi ini mengerjakan `INSTRUKSI_SESI_CHROME.txt` dengan urutan yang diminta sesi utama:
tidak menyentuh `out/anon/` sampai ada pesan "done", dan melewati langkah 4 (`scripts/paper_mlwa.py`, build, commit, push).

## Ringkas

| Item | Status | Nilai |
|---|---|---|
| Zenodo non-blind | draf, metadata lengkap, DOI dicadangkan, **belum ada berkas, belum terbit** | DOI `10.5281/zenodo.25484443`, draf https://zenodo.org/uploads/25484443 |
| Zenodo anonim | draf, metadata lengkap, **belum ada berkas**, tidak akan diterbitkan | draf https://zenodo.org/uploads/25484481 (ID 25484481) |
| Tautan pratinjau Zenodo anonim | **belum dibuat** (dibuat sesudah berkas terunggah, lalu dicek di jendela penyamaran) | - |
| Repo anonim (anonymous.4open.science) | **diambil alih sesi utama** (permintaan user). Login Anonymous GitHub di Chrome user sudah berhasil sebagai `mahathirmuh` (0 anonimisasi); sesi ini tidak membuat cabang `anon-review` dan tidak menganonimkan apa pun | - |
| Langkah 4 (naskah) | dilewati, dikerjakan sesi utama | - |

Isian untuk `scripts/paper_mlwa.py` yang sudah pasti:

```
ZENODO_DOI  = "10.5281/zenodo.25484443"
```

`ANON_REPO` dan `ANON_RECORD` menyusul. DOI sudah dicadangkan, tetapi baru aktif (bisa di-resolve) sesudah rekaman diterbitkan,
dan penerbitan menunggu persetujuan user.

## Pembaruan 21 Desember 2026 sore

- `out/anon/` dibangun ulang dua kali oleh sesi utama. Pindai mandiri sesi ini atas zip anonim putaran pertama menemukan
  "Department of Informatics, ANONYMIZED, Surabaya" di `README.md`: `git archive` di Windows mengeluarkan CRLF, sehingga
  `README_SECTION` tidak cocok. Sesi utama memperbaikinya di `fe6f2ec`. Zip putaran kedua bersih: sisa temuan wajar, yaitu
  "Surabaya" di 3 berkas contoh kata di `web/`, email pembuat paket pihak ketiga di `web/composer.lock`, dan "ITS" sebagai
  bait acak di 4 PNG.
- Repo anonim dibuat sesi utama: https://anonymous.4open.science/r/aksara-jawa-ocr-FE5B/ (commit e72834a, berlaku sampai
  21 Mei 2027).
- **Unggah berkas Zenodo tertahan karena kecepatan:** dari Chrome ke Zenodo terukur sekitar 35 KB/detik, padahal unggah biasa
  dari mesin ini sekitar 1,7 MB/detik. Kedua zip (sekitar 650 MB) akan butuh lebih dari 5 jam lewat browser. Draf 25484443
  baru berisi entri `aksara-jawa-ocr.zip` berstatus *pending* (belum selesai); draf 25484481 masih kosong. Usulan: unggah
  lewat `curl` dengan token akses pribadi Zenodo yang dibuat user dan disimpan di berkas yang diabaikan git.

- **Tautan pratinjau Zenodo anonim dibuat** (izin "preview", tanpa kedaluwarsa, id tautan
  `1a3477f7-f392-47fb-a1ee-e166f7372613`) dan disimpan di `out/tmp/zenodo_anon_preview_link.txt` (diabaikan git). Dibuka tanpa
  login (curl tanpa cookie): HTTP 200; teks yang tampil bersih ("Anonymous", judul anonim, kata kunci). **Masalah:** sumber
  HTML halaman itu memuat pemilik akun Zenodo, yaitu nama lengkap dan username pemilik draf, di atribut `data-record` widget
  "Versions" (`expanded.parent.access.owned_by`). Ini bawaan Zenodo dan tidak bisa diubah lewat metadata. Pilihan untuk user:
  (a) terima (yang tampil bersih, hanya sumber HTML); (b) penelaah hanya diberi repo anonymous.4open.science dan `ANON_RECORD`
  dikosongkan; (c) rekaman anonim dipindah ke akun Zenodo terpisah tanpa identitas penulis. Belum dipasang ke naskah buta.

## Yang sudah dikerjakan

1. **Login.** Zenodo masuk lewat "Sign in with GitHub" dengan akun GitHub `mahathirmuh` (permintaan user; izin OAuth diberikan
   user sendiri). Nama akun Zenodo: Mahathir Muhammad.
2. **Draf Zenodo non-blind (ID 25484443)** dibuat lewat API Zenodo dari tab yang sudah login (sesi browser, tanpa token pribadi)
   dengan metadata `.zenodo.json`:
   - jenis Software, judul naskah, tanggal terbit 2026-12-21, versi `v1.0`, penerbit Zenodo, bahasa eng;
   - lima pencipta (Nareswari, Muhammad, Sunaryono, Amaliah, Firgiawan), masing-masing dengan afiliasi ITS dari `.zenodo.json`;
   - deskripsi HTML dari `.zenodo.json`, tujuh kata kunci, catatan kontak (Dwi Sunaryono, penulis korespondensi);
   - lisensi: Zenodo menerima lebih dari satu, jadi diisi ketiganya sesuai deskripsi: CC BY-NC 4.0, CC BY-SA 4.0, MIT;
   - related identifier `https://github.com/mahathirmuh/aksara-jawa-ocr` ("is supplement to", software), juga di kolom
     Software: Repository URL dan bahasa Python;
   - akses rekaman dan berkas: publik (berlaku saat diterbitkan).
   Diperiksa ulang lewat API: semua kolom tersimpan, tanpa galat validasi. DOI dicadangkan: `10.5281/zenodo.25484443`.
3. **Draf Zenodo anonim (ID 25484481)** dengan metadata yang sama dengan `meta` di `scripts/make_anonymous.py`
   (= `out/anon/zenodo_anon_metadata.json`): judul "[Anonymized for review] ...", pencipta organisasi "Anonymous", deskripsi
   anonim, enam kata kunci, bahasa eng; tanpa afiliasi, tanpa tautan GitHub, tanpa catatan kontak, tanpa DOI. Akan dicocokkan
   ulang dengan berkas JSON hasil build sesi utama sebelum berkas diunggah.

## Insiden yang perlu diketahui

Sebelum pesan koordinasi pertama tiba, sesi ini sempat menjalankan
`ANON_EXTRA_TERMS=... python scripts/make_anonymous.py --worktree` sekitar 1 menit lalu menghentikannya. Selama itu skrip
mungkin sudah menghapus dan menulis ulang `out/anon/aksara-jawa-ocr-anon/` bersamaan dengan run subagen sesi utama
(PID 9636/15520, `--no-nonblind`). Sesi utama sudah setuju menjalankan ulang skrip dari awal **tanpa** `--no-nonblind` dan
memeriksa kebocoran sesudahnya. Proses milik sesi ini sudah mati (diperiksa lewat daftar proses).

Saran untuk build ulang: tambahkan istilah pribadi lewat `ANON_EXTRA_TERMS` (dipisah koma; tidak pernah tersimpan di berkas),
mis. nama pengguna surel pribadi para penulis yang tidak tercakup pola `mahathir`. Sesi ini memakai satu istilah tambahan
untuk akun surel pengguna mesin ini; istilahnya tidak ditulis di sini.

## Yang menunggu

| Menunggu | Lalu sesi ini mengerjakan |
|---|---|
| Pesan "done" sesi utama (`out/anon/` siap, cek kebocoran lolos, `zenodo_nonblind_upload/` ada) | pindai ulang (grep istilah identitas di pohon anonim dan isi zip; metadata PDF/docx), lapor ukuran pohon dan berkas terbesar; unggah `zenodo_nonblind_upload/*` ke 25484443 dan `zenodo_anon_upload/*` ke 25484481; buat tautan pratinjau anonim dan cek di jendela penyamaran |
| Persetujuan user untuk menerbitkan rekaman non-blind | tekan Publish (DOI permanen) |

## Tempat tautan bertoken

Tautan pratinjau Zenodo anonim memuat token. Sesi ini tidak akan menulisnya di berkas yang ikut git. Tautan itu akan ditaruh
di `out/tmp/zenodo_anon_preview_link.txt` (folder `out/` diabaikan git), dan sesi utama memindahkannya ke
`scripts/paper_mlwa.py` (`ANON_RECORD`) dan ke naskah buta saja, sesuai instruksi.
