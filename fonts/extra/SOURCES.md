# Font tambahan (kandidat Fase 5)

Diunduh 2026-09-13 dari aksaradinusantara.com. Dipakai HANYA untuk merender citra training
riset non-komersial; file font tidak disebarkan. Semua lolos cek otomatis awal Fase 0.

- `fonts/extra/`: tampak benar pada pemeriksaan visual Claude (`out/shaping_extra/contact_sheet_*.png`).
  **2026-09-13: user mendelegasikan keputusan ("rekomendasikan"); dipakai di run `fase5_fonts`.**
  Pemeriksaan mata oleh manusia BELUM dilakukan — sebutkan ini di laporan.
  **2026-11-06: diperiksa ulang Claude di server Linux (Pillow 12.3.0 / HarfBuzz 14.2.1, sama dengan lingkungan
  training), atas delegasi user** (`out/shaping_extra/contact_sheet_*.png`): posisi taling, pasangan, sandhangan, dan
  pangkon benar di 7 font; **BasaJan** pasangannya berjajar di lingkungan ini (dikeluarkan `--font-fixes`, tidak
  dipakai model resmi `fase9_ctrl`). Susun-3 berbeda gaya: CarakanJawa, GumregahNew, NewKramawirya, nykNgayogyanJejeg
  menulis ka berpangkon lalu ta berpasangan ma; abmAksaJawa (dan javatext) merapatkan pasangan ta dan ma sampai
  menimpa. abmAksaJawa Regular & Bold punya garis celah tipis di dalam goresan. Label tetap sesuai citra di semua
  kasus itu.
- `fonts/extra_review/`: meragukan, butuh keputusan manusia; tidak dipakai training.
- `fonts/extra_rejected/`: ditolak; tidak dipakai.
- Budyamarsudi tidak diunduh ke sini: render penuh artefak kotak.
- **Lebar spasi (2026-09-14, spasi / lebar ka @64px; Noto 0,21, javatext 0,21):** abmAksaJawa
  Regular & Bold 0,10, ARDemak 0,14, BasaJan 0,35, CarakanJawa 0,21, **GumregahNew 0,00** (celah kata
  hasil shaping 0,09), NewKramawirya 0,17, nykNgayogyanJejeg 0,21. Spasi yang nyaris tak tampak membuat
  label berisi spasi tanpa celah di citra (derau label). Tidak ditangani di run `fase5_fonts`/`fase5_core`;
  sejak 2026-09-14 `src/dataset.py` selalu membuang spasi (teks + label) untuk font dengan celah kata
  < 0,12 ka (GumregahNew, abmAksaJawa Regular & Bold).
- **Cakupan glyph karakter langka (cmap, 2026-09-14):** dari 44 codepoint langka (murda, mahaprana,
  swara, pada, dll.) semua font di sini lengkap, kecuali **CarakanJawa tidak punya aksara O
  (U+A98E)**. `src/text_augment.py` memeriksa cmap sebelum menyisipkan karakter.

| File | Folder | Sumber | Lisensi | Status visual |
|---|---|---|---|---|
| `abmAksaJawa-Regular.ttf` | `extra` | https://aksaradinusantara.com/fonta/abm-aksajawa.font | tidak tercantum | tampak benar (pra-periksa Claude) |
| `abmAksaJawa-Bold.ttf` | `extra` | https://aksaradinusantara.com/fonta/abm-aksajawa.font | tidak tercantum | tampak benar (pra-periksa Claude) |
| `ARDemak-Regular.ttf` | `extra` | https://aksaradinusantara.com/fonta/ar-demak.font | tidak tercantum | tampak benar, gaya kaligrafis |
| `BasaJan.ttf` | `extra` | https://aksaradinusantara.com/fonta/basa-jan.font | tidak tercantum | tampak benar |
| `CarakanJawa.otf` | `extra` | https://aksaradinusantara.com/fonta/carakan-jawa.font | tidak tercantum | tampak benar |
| `GumregahNew.ttf` | `extra` | https://aksaradinusantara.com/fonta/gumregah.font | tidak tercantum | tampak benar |
| `NewKramawirya.ttf` | `extra` | https://aksaradinusantara.com/fonta/new-kramawirya.font | tidak tercantum | tampak benar |
| `nykNgayogyanJejeg.ttf` | `extra` | https://aksaradinusantara.com/fonta/nyk-ngayogyan-jejeg.font | tidak tercantum | tampak benar |
| `AB-Bakul.ttf` | `extra_review` | https://aksaradinusantara.com/fonta/ab-bakul.font | tidak tercantum | MERAGUKAN: susun-3 tidak jelas menumpuk |
| `AB-Wulang.otf` | `extra_review` | https://aksaradinusantara.com/fonta/ab-wulang.font | CC BY-NC-ND | MERAGUKAN: susun-3 berjajar, tanda pada janggal |
| `Damarwulan.ttf` | `extra_review` | https://aksaradinusantara.com/fonta/damarwulan.font | tidak tercantum | MERAGUKAN: susun-3 bertabrakan |
| `Sehulbari.ttf` | `extra_review` | https://aksaradinusantara.com/fonta/sehulbari.font | tidak tercantum | MERAGUKAN: sapuan cakra/susun-3 sangat lebar |
| `Istaka.ttf` | `extra_rejected` | https://aksaradinusantara.com/fonta/istaka.font | tidak tercantum | DITOLAK: wulu & layar tergeser ke kiri ka |
| `Nawatura.ttf` | `extra_rejected` | https://aksaradinusantara.com/fonta/nawatura.font | tidak tercantum | DITOLAK: wulu & layar tergeser ke kiri ka |

## SHA-256 berkas font latih (dihitung 2026-11-08 di server; dipakai paper untuk identifikasi versi)

| File | SHA-256 |
|---|---|
| `fonts/NotoSansJavanese-Regular.ttf` | `8ca6f3ffc43510d84d74166517062ff8e41a4e5942cd86e4eb5da778beee38b6` |
| `fonts/TuladhaJejegOT-Regular.ttf` | `fc4d4e75fadd93641900af5163b40a37fb47a18401db876b587b369d9d01ba61` |
| `fonts/extra/abmAksaJawa-Regular.ttf` | `ad4d61c36bb729e777a089fe7bf1cbe5065a7be6137f69ec712bcc7c78b7207c` |
| `fonts/extra/abmAksaJawa-Bold.ttf` | `cc11dda2ff79583df0c900eddbe22c3ea8719103a12664241f85c29f74cc787b` |
| `fonts/extra/ARDemak-Regular.ttf` | `496ea9b13f24fff64a7246c8fd82f7473df265b3c7cdc29ee4af6e02256add73` |
| `fonts/extra/BasaJan.ttf` | `e2dfa358a4b51945f2c7e0be4839d82b01c5e6e0e7686584e8ae35e1b0d8990f` |
| `fonts/extra/CarakanJawa.otf` | `de400e07419f339977db4440fd1c6ee023bdfb969e75fee1e46604f415fc831f` |
| `fonts/extra/GumregahNew.ttf` | `c0bf3a99064895113c60ef07f2554002afedfcfab33a2f835a027bec84ccb5c8` |
| `fonts/extra/NewKramawirya.ttf` | `5923ba083cf5e184da86c21f2a6cd8fa00bb520fff09c7495fd22bad5e49faa7` |
| `fonts/extra/nykNgayogyanJejeg.ttf` | `154e494af4ffd3efdd9f21c9513a5401e5cc16eca209d804a6dfae71d2d67777` |
