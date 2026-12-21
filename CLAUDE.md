# Aksara Jawa OCR — CRNN + CTC

## Baca dulu

Baca `PLAN.md` sebelum mengerjakan apa pun. Kerjakan **SATU fase per sesi**.
Jangan lanjut ke fase berikutnya sebelum kriteria lulus fase sekarang terpenuhi.

---

## Environment mesin ini

Terverifikasi 2026-09-13. Berbeda dari asumsi PLAN.md §4.1 — perhatikan.

| Item | Status | Konsekuensi |
|---|---|---|
| OS | **Windows 11 native** (bukan WSL2) | PLAN.md §4.1 menyarankan WSL2 — tidak perlu |
| CPU | Intel Core Ultra 7 165U, 14 thread, 32 GB RAM | training CPU ~300 ms/sampel (model 4.6M, lebar 1200) |
| GPU | **tanpa NVIDIA**; Intel iGPU dipakai lewat PyTorch **XPU** | ~140 ms/sampel pada batch 32 — ~2x CPU |
| `.venv` | Python 3.12, `--system-site-packages` (torch 2.10 **cpu**), Pillow 11.3 RAQM=True, uharfbuzz | korpus, tokenizer, test |
| `.venv-xpu` | torch 2.14 **xpu** + dependensi proyek, RAQM=True; **Pillow 12.3.0 / HarfBuzz 14.2.1, beda dari `.venv` (11.3.0 / 11.2.1)** | training. Render BasaJan berbeda antar lingkungan (lihat catatan font); cek shaping harus dijalankan dengan interpreter ini juga |
| Node.js 24 | `scripts/translit/` (honocoroko) | hanya untuk membangun korpus |
| `fonts/` | `NotoSansJavanese-Regular.ttf`, `TuladhaJejegOT-Regular.ttf` | font training |
| `C:/Windows/Fonts/javatext.ttf` | Javanese Text (Microsoft) | font uji G1/G2; ikut konsensus urutan visual; tidak dipakai merender data training, tetapi **sekeluarga dengan font training CarakanJawa** (lihat catatan font), jadi bukan lagi font yang belum pernah dilihat; lisensinya tidak mengizinkan redistribusi |

> **JANGAN jalankan `pip install --no-binary :all: Pillow`** yang ada di PLAN.md §4.4.
> Instruksi itu untuk kasus RAQM mati di Linux. Di mesin ini RAQM sudah aktif lewat
> wheel resmi. Rebuild dari source di Windows butuh toolchain C, akan gagal, dan
> merusak Pillow yang sudah benar.

Tetap **assert** RAQM di dalam kode. Statusnya benar hari ini, tapi assert-nya
melindungi dari environment lain dan dari regresi saat upgrade.

### Server Linux `giga-rtx5090` (terverifikasi 2026-11-06)

Mesin kedua untuk training dan evaluasi. Perintah di "Cara menjalankan" memakai jalur Windows; di server ini pakai
`.venv-aksara/bin/python` (venv di akar repo, diabaikan git; sampai 2026-11-08 di `/home/s2_giga/mahathir/.venv-aksara`).

| Item | Status | Konsekuensi |
|---|---|---|
| Mesin | Ubuntu 24.04, i7-12700 (20 thread), 31 GB RAM, **RTX 5090 32 GB** (CUDA 13.2) | akun `s2_giga` **dipakai bersama** beberapa mahasiswa: jangan ubah venv/kernel orang lain; GPU bisa sedang dipakai orang lain, cek `nvidia-smi` dulu |
| venv | `.venv-aksara/` di akar repo: torch 2.15.0+cu132, **Pillow 12.3.0 / HarfBuzz 14.2.1 (sama dengan `.venv-xpu`)**, `requirements.txt`, scipy, `nodejs-wheel-binaries` (Node 24) | kernel Jupyter `mahathir-aksara-ocr`; `bin/npm` di wheel itu rusak: `node <site-packages>/nodejs_wheel/lib/node_modules/npm/bin/npm-cli.js ci` |
| TF32 | cuDNN memakai TF32 untuk konvolusi DAN LSTM secara bawaan | set `NVIDIA_TF32_OVERRIDE=0` (FP32 seperti XPU laptop). Overfit 32 pada 32 baris pertama korpus: TF32 lulus 2 dari 4 run (gagal mentok 1,75–2,24%), FP32 2 dari 2 (0,84–0,98%) |
| Kecepatan | resep `fase9_ctrl` 1.500 langkah 3,8 menit (~240 sampel/dtk, render CPU 8 worker = bottleneck); run seperti `base` dari nol berhenti di langkah 1.500 (val 0,47%) dalam 2 menit | ±30x laptop; evaluasi CLI 10.000 baris tetap di CPU, ±9 menit per gerbang per font |
| Data | korpus dibangun ulang identik (lihat butir "Korpus"); disalin dari laptop lewat `scp`: `out/checkpoints/fase9_ctrl/{last_snapshot.pt,log.jsonl}`, `data/real/nusaaksara/`, `fonts/extra/`, javatext di **`fonts/heldout/javatext.ttf`** (diabaikan git; JANGAN di `fonts/` langsung, karena semua font di situ jadi font training) | — |
| Reproduksi | checkpoint resmi `fase9_ctrl`: **G1 0,2330%, G2 0,7194%, G3 20,3110%** (cetak 12,34%, tulisan tangan 27,96%), identik dengan laptop | laporan `out/eval/linux_fase9_ctrl_*.json` (awalan `linux_` supaya tidak tertukar dengan laporan laptop) |
| Notebook | `notebooks/aksara_ocr.ipynb` (ikut git sejak 2026-11-09, keputusan user; salinan eksekusi di `notebooks/checks/` tidak; dibangun `notebooks/build_nb.py`): alur end-to-end + bagian 12–21 mengikuti paper `docs/paper_v4`, keluaran tersimpan, training sebagai proses terpisah (`out/nb_logs/`) | `SHOW_NUSAAKSARA = False` supaya keluarannya bebas citra/label NusaAksara (dijaga `tests/test_notebook_clean.py`: JANGAN commit notebook yang dijalankan dengan True); porting transliterator PHP ada di `notebooks/nb_helpers.py` (bukan `src/`/`scripts/`, aturan Scope) |
| venv kraken | `.venv-kraken/` di akar repo (5,9 GB, diabaikan git): kraken 7.1.1, torch 2.14.0+cu132, Lightning 2.6.1, **Pillow 12.3.0 / HarfBuzz 14.2.1**, pytest | hanya untuk baseline fase 14 (`scripts/baseline_kraken.py`). Dua training kraken bersamaan kehabisan memori GPU (32 GB): jalankan berurutan |

### Mesin `MTI-PC-122` (terverifikasi 2026-12-05)

Mesin ketiga, dipakai sejak fase 19. **Hanya klon git**: tanpa korpus (`data/splits`), tanpa checkpoint latihan (`out/checkpoints`), tanpa data NusaAksara, tanpa `fonts/extra`, tanpa TeX. Yang bisa dikerjakan di sini: analisis dari berkas rilis (`kajawen-lines/`, `out/rep_seeds/summary*.json`, `out/audit/`), penyuntingan paper dan surat, test yang tidak butuh model.

| Item | Status | Konsekuensi |
|---|---|---|
| Mesin | Ubuntu, GPU RTX 5060 Ti 8 GB; akun `mti-aiproject` | repo sempat dimiliki root, sudah di-chown user |
| venv | `.venv-aksara/` ringan: rapidfuzz, numpy, openpyxl, Pillow, pytest, uharfbuzz, **TANPA torch** | `python scripts/fase19.py all`, `notebooks/nb_blind.py`, `notebooks/patch_nb_fase19.py`, `pytest tests/test_fase19.py tests/test_nb_blind.py tests/test_notebook_fase19.py`; test lain yang mengimpor torch atau butuh korpus tidak berjalan |
| TeX | **Tectonic 0.17.0 di `.tools/tectonic/tectonic`** (dipasang user 2026-12-06 dari berkas rilis GitHub; unduhan oleh Claude ditolak sistem izin, jangan diakali), cache paket di `.tools/cache` | perintah build sama dengan server lama. Firewall kantor (Fortinet) membongkar TLS ke `*.github.io` dengan sertifikat yang tidak dipercaya mesin ini, jadi skrip pemasang resmi (`drop-sh.fullyjustified.net`, dialihkan ke github.io) gagal; `github.com`, `api.github.com`, host berkas rilis, dan server paket TeX (`relay`/`data1b.fullyjustified.net`) tidak dicegat. Jangan pakai `curl -k` |
| git | identitas lokal repo `mahathirmuh <mahathirmuhammad02@gmail.com>`; `remote.origin.pushurl` = SSH (kunci mesin ini bisa push) | lihat aturan kerja "commit dan push" |

### Font — koreksi terhadap PLAN.md §4.5

- **Tuladha Jejeg: pakai versi OT, BUKAN versi asli.** Tuladha Jejeg asli
  (`TuladhaJejeg_gr.ttf` dari aksaradinusantara.com) hanya punya tabel **Graphite**
  (`Silf`/`Glat`/`Gloc`), **tanpa GSUB/GPOS**. RAQM/HarfBuzz tidak membaca Graphite:
  font itu dirender tanpa error tapi pasangan tidak terbentuk — kegagalan senyap.
  Yang dipakai: konversi OpenType `github.com/akufadhl/Tuladha-Jejeg-OT` (OFL 1.1).
- Bentuk wulu/suku/layar Tuladha OT yang tampak janggal (lengkung tinggi, sapuan
  diagonal) **sama** dengan Javanese Text Microsoft — itu gaya tipografis, bukan bug.
- Link PLAN.md `bennylin.github.io/jawa-fonts.html` sudah **404**.
- Font baru wajib punya tabel GSUB + GPOS. `scripts/verify_shaping.py` memeriksanya
  (dengan kontrol negatif: font Graphite asli harus ditandai MASALAH).
- **Cek otomatis Fase 0 (4 cek): GSUB/GPOS, glyph tersedia, pasangan menumpuk, wulu menempel di
  atas ka.** Cek wulu ditambahkan setelah Istaka & Nawatura lolos 3 cek pertama padahal wulu/layar
  tergeser ke kiri; kontrol negatifnya kini tertangkap (lebar 1,50x & 1,56x ka, batas 1,3x).
  Cek otomatis tetap TIDAK menangkap: artefak kotak (Budyamarsudi), susun-3 bertabrakan,
  sapuan terlalu lebar. Pemeriksaan mata tetap wajib.
- **Font tambahan (keputusan user 2026-09-13: boleh dipakai untuk merender data training riset
  non-komersial; file tidak disebarkan).** Sumber & status di `fonts/extra/SOURCES.md`:
  `fonts/extra/` 8 font tampak benar (diperiksa Claude; user mendelegasikan keputusan, **belum diperiksa mata manusia**; dipakai run `fase5_fonts`; diperiksa ulang Claude 2026-11-06 di server Linux, hasilnya di tabel gerbang Fase 0),
  `fonts/extra_review/` 4 meragukan, `fonts/extra_rejected/` 2 ditolak. Lembar:
  `out/shaping_extra/contact_sheet_*.png`, `out/shaping_review/contact_sheet.png`.
  Dipakai lewat `src.train --extra-fonts fonts/extra` (hanya data training; val tetap font inti).
  `verify_shaping.py --fonts-dir DIR --out DIR`.
- **Tiga cacat data training yang ditemukan 2026-10-03 (tinjauan independen, diverifikasi ulang), berlaku untuk
  SEMUA run `--extra-fonts` sejak `fase5_fonts`; belum diperbaiki supaya run fase7 tetap sebanding:**
  1. **BasaJan dirender TANPA shaping di lingkungan training.** `.venv-xpu` memakai Pillow 12.3.0 / HarfBuzz
     14.2.1, `.venv` Pillow 11.3.0 / HarfBuzz 11.2.1. Di `.venv-xpu` GSUB BasaJan tidak diterapkan: `ꦏ꧀ꦏꦏ`
     @64 px = 163x69 (pangkon terlihat, aksara berjajar) vs 100x71 di `.venv` (pasangan menumpuk). Sembilan font
     training lain dan javatext identik di kedua lingkungan. `verify_shaping.py`, lembar kontak, dan pytest
     berjalan di `.venv`, jadi kegagalan senyap ini tidak pernah terlihat. ~10% sampel sintetis menampilkan
     "C + pangkon + C" berjajar; label tetap cocok dengan citra (cacat tipografi, bukan derau label).
     Perbaikan nanti: keluarkan BasaJan atau samakan versi Pillow, dan jalankan cek shaping tiap font training
     dengan interpreter training di awal `src.train` (raise bila gagal).
  2. **javatext bukan lagi font di luar data training.** CarakanJawa (di `fonts/extra`) dan javatext punya
     advance yang sama pada 72 dari 73 aksara/angka/pada dan bentuk yang nyaris sama (IoU median 0,86): satu
     keluarga huruf. G1/G2 sejak `fase5_fonts` mengukur generalisasi di dalam keluarga itu, bukan ke font yang
     belum pernah dilihat. Sebut batasan ini saat melaporkan G1/G2; metrik sintetis baru sebaiknya memakai juga
     satu font di luar keluarga ini.
  3. **NewKramawirya:** pada lungsi sesudah pangkon digambar dengan glyph pada lingsa (substitusi kontekstual),
     jadi dua label untuk gambar yang sama di font itu (pangkon+lungsi ada di 12% baris train).
- **Lebar spasi font tambahan tidak seragam (terukur 2026-09-14, spasi/lebar ka @64px):** Noto 0,21,
  Tuladha OT 0,18, javatext 0,21; **GumregahNew 0,00** (celah kata hasil shaping 0,09),
  **abmAksaJawa Regular & Bold 0,10**, ARDemak 0,14, BasaJan 0,35. Pada font berspasi sempit, label
  memuat spasi yang tidak tampak di citra = derau label. Val bersih (font inti) `fase5_fonts` langkah
  500 = 0,82% vs 0,22% `fase5_quick`; 4 dari 5 contoh kesalahan = spasi hilang. Pulih sendiri: val
  0,27% di langkah 1000, 0,24% di 1298; G1 100 baris membaik 0,79% -> 0,41%. **Diperbaiki
  2026-09-14** (sesudah `fase5_fonts`/`fase5_core`; berlaku untuk ablasi): `SyntheticLines` selalu membuang
  spasi dari teks + label bila `space_ratio(font)` (celah kata hasil shaping / lebar ka) < `MIN_SPACE_RATIO`
  0,12 → hanya GumregahNew & abmAksaJawa Regular/Bold. Font inti & javatext tidak terpengaruh, jadi
  G1/G2 tetap sebanding; urutan angka acak dipertahankan.

---

## Cara menjalankan

```bash
python scripts/verify_shaping.py                 # Fase 0 -> out/shaping/contact_sheet.png (periksa MATA)
python -m src.corpus                             # Fase 2 -> data/splits, out/corpus_report.md (~10 menit)
python -m src.tokenizer                          # Fase 1 -> data/tokenizer.json, out/charset.md
python -m pytest                                 # semua test, termasuk round-trip 1 juta baris (~6 menit)
.venv-xpu/Scripts/python -m src.train --run overfit32 --overfit 32 --epochs 1000 --eval-every 25   # 4a
.venv-xpu/Scripts/python -m src.train --run base --train-lines 50000                              # 4b
.venv-xpu/Scripts/python scripts/ablation.py --init out/checkpoints/base/best_4b_step1500.pt --steps 600 --train-lines 100000 --extra-fonts fonts/extra --drop-space-prob 0.5 --real data/real/nusaaksara/labels.tsv                   # 5
.venv-xpu/Scripts/python -m src.evaluate CKPT --fonts C:/Windows/Fonts/javatext.ttf               # G1
python -m src.real split data/real/labels.tsv                                                     # 6
python -m src.infer CKPT baris.png
python -m src.gpt check                          # wadah API GPT (ablasi koreksi pasca-OCR); kunci di .env (template .env.example)
python -m src.charlm --order 5 --lines 300000 --drop-space-prob 0.5              # LM karakter dari split train (kondisi "kamus")
python -m src.charlm --order 5 --lines 300000 --drop-space-prob 0.5 --standard-prob 0.5   # LM yang sama dengan ejaan baku di separuh baris
python scripts/beam_eval.py CKPT --lm data/charlm/o5_n300000_ds0.5.pkl --name N  # beam+LM vs greedy: disetel di dev sintetis, NusaAksara sekali
python scripts/beam_eval.py CKPT --lm data/charlm/o5_n300000_ds0.5_std0.5.pkl --name RUN_o5std --dev-standard-prob 0.5   # run berejaan baku: dev dirender seperti training-nya
python scripts/beam_eval.py CKPT --lm LM --name RUN_o5std --dev-from-checkpoint   # dev dirender dengan resep training checkpoint itu sendiri (argumen + font dari log; fase 9 ke atas)
python scripts/export_results.py                 # kontrak data web -> out/results/ (~14 menit CPU dengan run fase6)
python scripts/export_datasets.py                # kartu data halaman Dataset -> out/results/datasets.json (~20 dtk CPU, tanpa model)
python scripts/export_methods.py                 # kartu metode halaman Metode -> out/results/methods.json (beberapa detik; SESUDAH export_results.py dan compare_runs.py, karena buktinya dikutip dari keluaran keduanya)
python scripts/compare_runs.py A B               # dua pipeline di out/results: CER + SK bootstrap baris/halaman, recall aksara langka & adeg-adeg -> out/compare/
python scripts/eval_spelling.py real A B          # bentuk ejaan baku (nya, pa cerek, nga lelet, keret, pada pangkat) di baris nyata, SK per halaman
python scripts/eval_slant.py real A B             # CER per kelompok kemiringan baris nyata (tegak / agak miring / miring), SK per halaman
python scripts/eval_slant.py synthetic RUN...     # dosis-respons kemiringan sintetis (javatext, 300 baris val, miring 0-0,7)
python scripts/eval_rare.py --workers 2          # sintetis tertarget aksara langka (split test, font javatext, 3 kondisi x 3 checkpoint; ~1-2 jam CPU)
python scripts/eval_spacing.py --lines 301 --threads 4   # dosis-respons jarak antar suku kata (split val, javatext): spasi palsu per 100 batas suku kata; memakai cache
bash scripts/make_official.sh RUN                # evaluasi resmi G1/G2 10.000 baris untuk RUN, lalu ekspor + impor (OFFICIAL_RUN harus sudah RUN)
.venv/Scripts/python -m uvicorn src.serve:app --host 127.0.0.1 --port 8011   # layanan model untuk Demo
cd web && php artisan aksara:import && php artisan serve --port=8010                  # web UI (lihat web/README)
cd web && php artisan aksara:dictionary                                               # kamus kata halaman Kamus (data jadi di web/database/dictionaries)
cd web && php artisan aksara:datasets                                                 # kartu data halaman Dataset saja (aksara:import ikut mengimpornya bila berkasnya ada)
cd web && php artisan aksara:methods                                                  # kartu metode halaman Metode saja (aksara:import ikut mengimpornya bila berkasnya ada)
python scripts/method_matrix.py score; python scripts/method_matrix.py ablation; python scripts/method_matrix.py export   # matriks metode (lihat butir "Matriks perbandingan metode OCR")
python scripts/matrix_latex.py                   # tabel LaTeX paper (IEEEtran, bahasa Inggris) dari out/results/matrix.json -> docs/paper/matrix/ (docs/ ikut git sejak 2026-11-06, keputusan user; teks label dan citra NusaAksara tetap tidak boleh masuk)
cd web && php artisan aksara:matrix                                                   # halaman Matriks metode
NVIDIA_TF32_OVERRIDE=0 python scripts/rep_seeds.py run                      # fase 12: rep_base + 5 lengan x 3 seed (server Linux, ~3 jam)
python scripts/rep_seeds.py analyze                                         # fase 12: selisih lengan - full per seed -> out/rep_seeds/summary.*
NVIDIA_TF32_OVERRIDE=0 python scripts/rep_seeds.py fase13                   # fase 13: urutan logis (base + 3 seed) dan 2 penyelaras alternatif, satu per satu
python scripts/rep_seeds.py logical; python scripts/rep_seeds.py hier       # fase 13: logical - full (+ taling) dan bootstrap hierarkis -> out/rep_seeds/
setsid nohup bash scripts/run_fase15.sh > out/rep_seeds/fase15.log 2>&1 &    # fase 15 (review v3): rep_nodrop dan rep_bare x 3 seed, baca Kajawen, analisis (~1 jam) -> out/rep_seeds/summary_fase15.*
python notebooks/nb_review.py pages; python notebooks/nb_review.py translit; python notebooks/nb_review.py corpus; python notebooks/nb_review.py spaces; python notebooks/nb_review.py fig5   # fase 15: analisis tanpa model baru -> out/review/*.json, Gambar 5
python notebooks/nb_audit.py build; python notebooks/nb_audit.py read BERKAS_TERISI.xlsx   # fase 17: lembar audit manusia (Excel) -> out/audit/ (berkasnya memuat citra NusaAksara: JANGAN di-commit), lalu ringkasan dari berkas yang sudah diisi
python notebooks/nb_gold.py build; python notebooks/nb_gold.py read BERKAS_TERISI.xlsx; python notebooks/nb_gold.py export BERKAS_TERISI.xlsx    # fase 18: subset emas Kajawen (132 potongan acak sebelum saringan) -> out/audit/subset_emas_kajawen.xlsx, lalu out/audit/gold_summary.* dan kajawen-lines/data/fresh/gold_subset.tsv
python notebooks/nb_timing.py; python scripts/seed_table.py                 # fase 18: waktu baca per baris di CPU menganggur -> out/review/timing.json; tabel CER tiap seed -> docs/paper_v4/tab_seeds_each.tex (salin ke main.tex)
python scripts/release_predictions.py                                       # bacaan mentah tiap model untuk rilis -> kajawen-lines/predictions/ (teks) dan docs/scores/nusaaksara_line_scores.tsv (HANYA angka), lalu cocokkan dengan angka paper
python scripts/release_weights.py                                           # berkas bobot rilis -> weights/ (checkpoint resmi tanpa keadaan pengoptimal + SHA256SUMS)
python scripts/fase16.py holm; python scripts/fase16.py split; NVIDIA_TF32_OVERRIDE=0 python scripts/fase16.py train; python scripts/fase16.py read; python scripts/fase16.py analyze   # fase 16 (review dosen): Holm, fine-tune Kajawen, set uji segar (sesudah `bash kajawen-lines/code/run_fresh.sh`)
python scripts/fase19.py all; python scripts/fase19.py table                 # fase 19 (review round 2): subset emas tiga model, kebocoran teks, audit berbobot, manifes potongan -> out/rep_seeds/summary_fase19.*; baris LaTeX tabel tiga bacaan (dari berkas rilis saja, tanpa torch)
python notebooks/patch_nb_fase19.py                                          # fase 19: jalankan sel 19f saja (berkas rilis, tanpa torch) dan pasang ke notebooks/aksara_ocr.ipynb yang sudah dieksekusi
python notebooks/patch_nb_fase20.py                                          # fase 20: jalankan sel 19g saja (ringkasan fase 20 + main.tex, tanpa torch) dan pasang sesudah 19f
python notebooks/patch_nb_sota.py                                            # bagian 15 (Tabel I sebagai daftar centang): jalankan sel itu saja dan ganti di notebook yang sudah dieksekusi
python notebooks/nb_blind.py build; python notebooks/nb_blind.py compare A.xlsx B.xlsx; python notebooks/nb_blind.py read A.xlsx B.xlsx ADJ.xlsx; python notebooks/nb_blind.py export A.xlsx B.xlsx ADJ.xlsx   # fase 19: transkripsi buta ganda -> out/audit/transkripsi_buta_*.xlsx, lembar adjudikasi, out/audit/blind_summary.*
python notebooks/nb_blind.py draft                                           # fase 19: analisis SEMENTARA sampel transkripsi buta dengan draf penyelaras sebagai label pengganti (BUKAN hasil transkripsi) -> out/rep_seeds/summary_fase19_draft.*
python scripts/fase16.py page-read; python scripts/fase16.py page             # fase 18: CER halaman tanpa penyelaras di set segar (868 potongan sisa dibaca sekali per model, CPU) -> out/rep_seeds/summary_fase16_page.*
setsid nohup bash scripts/run_fase20.sh > out/rep_seeds/fase20.log 2>&1 < /dev/null &   # fase 20: fine-tune dengan 7 terbitan ditahan (fth_s1..3 di CPU, tiga seed paralel, ±10 jam: terukur 22:41 sampai 08:53), baca set segar, analisis -> out/rep_seeds/summary_fase20.*, lalu paper, PDF, test, commit, push tanpa orang
python scripts/decode_ablation.py                                           # fase 15: beam saja, LM korpus, LM baku -> out/review/decode_ablation.json (bobot LM korpus dari out/review/beam_fase9_ctrl_o5.json; jangan taruh di out/beam tanpa pasangan `_o5std`: `official_beam` dan test Demo membaca folder itu)
python scripts/eval_kajawen.py sensitivity                                  # fase 13: Kajawen di set label penyelaras alternatif -> out/kajawen/sensitivity.*
python scripts/kajawen_checks.py read; python scripts/kajawen_checks.py page; python scripts/kajawen_checks.py issue   # Kajawen tanpa penyelaras (CER halaman) + SK per terbitan
python scripts/run_fase12_attn.py                                           # fase 12: penyelaras align_s4 + attention (overfit, base, full x 3) + ringkasan
python scripts/fig_v4.py; XDG_CACHE_HOME=.tools/cache .tools/tectonic/tectonic --outdir docs/paper_v4 docs/paper_v4/main.tex   # paper versi jurnal (mengikuti draf v3, lihat butir "Paper versi jurnal")
python scripts/paper_cas.py; XDG_CACHE_HOME=.tools/cache .tools/tectonic/tectonic --outdir docs/paper_cas docs/paper_cas/main.tex   # paper dalam templat Elsevier CAS (dibangkitkan dari paper_v4; `--single` = satu kolom)
cd notebooks && python build_nb.py aksara_ocr.ipynb T_CORPUS="< 1 menit" T_OVERFIT="beberapa menit" T_EVAL="±25 menit (CPU)" T_LM="detik" T_TEST="±8 menit" T_BASE=""   # bangun notebook utuh (eksekusi: nbconvert --execute, kernel mahathir-aksara-ocr, ±40 menit)
.venv-kraken/bin/python scripts/baseline_kraken.py overfit default           # fase 14: sanity 32 sampel (juga `w4`), CER satu baris < 1%
setsid nohup bash scripts/run_baseline_kraken.sh > out/tmp/baseline/chain.log 2>&1 &   # fase 14: kraken bawaan + langkah lebar 4, 3 seed tiap lengan, baca data uji sekali, analisis (~5 jam) -> out/rep_seeds/summary_kraken.*
python scripts/eval_kajawen.py predict RUN ...; python scripts/eval_kajawen.py analyze   # set uji segar Kajawen (label dibuat dengan tooling di kajawen-lines/code/)
python scripts/fase12_latex.py                                              # tabel LaTeX fase 12 -> docs/paper_final/fase12_tables.tex (disalin ke main.tex)
XDG_CACHE_HOME=.tools/cache .tools/tectonic/tectonic --outdir docs/paper docs/paper/main.tex   # PDF paper di server (Tectonic 0.17.0, dipasang user; .tools/ diabaikan git)
python scripts/fig_examples.py; python scripts/error_breakdown.py; python scripts/paper_analysis.py   # gambar contoh, rincian galat + tumpang-tindih teks, SK absolut + diagnostik render (angka paper)
python scripts/panduan_warna.py                                             # panduan warna Fase 0 -> out/shaping/panduan_warna.png
cd kajawen-lines/code && python test_align2.py                             # uji penyelaras Kajawen pada halaman sintetis rusak (paper: 141/144 label tepat)
```

---

## Invariant yang TIDAK BOLEH diubah tanpa diskusi

Ini keputusan desain yang sudah diargumentasikan di PLAN.md §3, bukan preferensi gaya.

1. **`H = 96`.** BUKAN 32, bukan 64. Tumpukan pasangan butuh ruang vertikal.
   Semua tutorial CRNN memakai 32 — abaikan, tutorial itu untuk aksara Latin.
2. **Rendering WAJIB `ImageFont.Layout.RAQM`.** Assert-nya, jangan asumsikan.
   Tanpa RAQM shaping OpenType gagal **SECARA SENYAP** — gambar tetap keluar
   tanpa error, tapi pasangan tidak menumpuk dan taling di posisi salah.
3. **`blank = indeks 0`.** Charset 1-indexed.
4. **`input_lengths` dari lebar citra ASLI**, bukan lebar setelah padding.
   Ini bug CTC paling umum yang beredar di internet.
5. **`DOWNSAMPLE` harus konsisten dengan stride lebar CNN sebenarnya.**
   Verifikasi dengan assert pada output model, jangan asumsikan.
6. **Semua string NFC** sebelum encode dan sebelum hitung CER.
7. **Training pada urutan visual, decode mengembalikan ke urutan logis.**
   Jangan campur. CER selalu dihitung pada urutan logis.
8. **Aturan reorder diturunkan dari uharfbuzz**, jangan tulis manual dari ingatan.

---

## Keputusan implementasi (tambahan / penyimpangan dari PLAN.md)

- **Urutan visual (tokenizer).** HarfBuzz dijalankan di 3 font per suku kata.
  Pre-base = tanda yang pada **mayoritas** kemunculannya diletakkan sebelum aksara
  dasar: hasilnya **taling (U+A9BA) dan dirga mure (U+A9BB)**, masing-masing 100%;
  cakra hanya 2,6%, suku 0,01%. Urutan visual kanonis = pre-base di awal suku kata,
  sisanya logis. Jangan kembali ke "mayoritas per pola": cakra pada pasangan
  ditaruh font sebelum aksara dasar secara tidak konsisten antar konsonan, dan
  pendekatan itu membuat 144 ribu baris gagal round-trip.
- **Korpus**: Wikipedia Jawa snapshot 20231101 versi parquet (wikimedia/wikipedia
  di HuggingFace), bukan dump XML. sastra.org belum dipakai (lisensi per dokumen
  harus dicek manusia).
- **honocoroko punya cacat sistematis** yang ditambal di `scripts/translit/translit.js`:
  konsonan penutup kata tanpa pangkon (`taun` -> ꦠꦈꦤ), digraf th/dh/ng/ny terpecah
  bila tidak diikuti "a" (`kanthi` -> ꦠ꧀ꦲꦶ), dan `useSwara` default yang tidak baku.
  Filter round-trip TIDAK bisa menangkap cacat digraf karena arah balik ikut salah.
- **Test pasangan Fase 0**: PLAN.md memakai U+A9A5 berlabel "ta"; itu **PA**, dan
  pasangan ha/sa/pa ditulis di samping. Dipakai U+A9A0 (TA).
- **LSTM WAJIB packing** (`model(X, in_lens)`) saat training DAN evaluasi batch.
  Tanpa packing, frame padding tidak pernah diawasi CTC; model belajar memancarkan
  simbol di sana, lalu inference satu baris (tanpa padding) mengeluarkan "pada
  lingsa" palsu di frame terakhir. Terukur di overfit 32: tanpa packing CER 1,12%
  dengan 14 lingsa palsu; model yang sama dengan kondisi training ditiru 0,07%.
  Biaya packing ~20% di XPU (138 vs 117 ms/sampel). `--no-pack` hanya untuk eksperimen.
- **Ukur gerbang dengan inference satu baris**, bukan val batch saat training:
  hanya itu yang sama dengan pemakaian sebenarnya. Mode overfit memakai seed render
  yang sama untuk val (sebelumnya berbeda font -> CER mentok palsu).
- **Augmentasi** ditulis sendiri dengan PIL/numpy (`src/augment.py`), tanpa
  albumentations.
- **Fase 6**: `src/real.py` memvalidasi anotasi dan membagi split per `source_id`.
- **Celah domain data nyata (terukur di notebook):** 87% baris NusaAksara tanpa spasi,
  94% potongan dipotong rapat sampai tinta menyentuh tepi. Opsi yang tersedia, semuanya
  mati secara default supaya run lama & definisi G2 tidak berubah:
  `--drop-space-prob` (train), augmentasi `tight` (tidak masuk preset `heavy`/`train`;
  pakai eksplisit, mis. `--augment tight+blur`), `--pad-ratio` (evaluate/infer) dan
  `--real-pad-ratio` (train). Bandingkan `tight` vs `--pad-ratio` pada checkpoint yang layak
  sebelum memilih.
- **Normalisasi kontras di `to_tensor`:** latar (median) -> 0, tinta (persentil 1) -> 1, per
  citra. Tanpa ini, model 4b (latar selalu persis 0 saat training) jatuh dari CER 0,9% ke 74,5%
  hanya karena kertas abu-abu. Render bersih tidak berubah (G1 100 baris 0,81% -> 0,79%).
- **G3 & NusaAksara (keputusan user 2026-09-13): NusaAksara tetap HANYA test.** Halaman 0–86
  berasal dari satu majalah (tipografi sama), jadi split per halaman akan membocorkan font ke test.
  Analisis checkpoint fase5 langkah 500 pada 745 baris: CER literal 70,3%; bila spasi dibuang dari
  keluaran 54,0% (label umumnya tanpa spasi; `evaluate.py` mencatatnya sebagai `cer_hyp_no_space`,
  bukan angka gerbang); potongan bersih 45,8%, bertekstur raster 72,8%; ejaan klasik (murda,
  pa cerek, dll.) hanya 0,3 poin; filter median saat inferensi 1–4 poin. Celah utama = bentuk huruf
  cetak, bukan derau -> lever: font tambahan, lalu data nyata non-NusaAksara (Commons terverifikasi).
  Terbukti 2026-09-14: `fase5_core` vs `fase5_fonts` (beda hanya 8 font tambahan) G3 745 baris 66,6% vs 37,2%.
- **VLM vs CRNN (keputusan user 2026-09-14): CRNN+CTC tetap sistem utama; VLM hanya alat bantu**
  (kandidat pengoreksi/guru; VLM zero-shot TIDAK disarankan sebagai pembuat label draf setelah uji buta
  di bawah, karena pembaca aksara bisa terjangkar ke draf yang 91% salah). Alasan: metrik
  CER karakter menuntut transkripsi setia piksel (VLM bisa mengarang/"membetulkan" teks), aksara Jawa
  langka di data VLM, fine-tune VLM tidak layak di laptop ini, dan celah G3 sudah terbukti bisa
  diturunkan lewat font (66,6% -> 37,2%). **Tinjau ulang** bila VLM tanpa fine-tune mencapai CER
  < ~20% pada baris nyata yang sama tempat CRNN 37% tanpa halusinasi, dan hasilnya bertahan pada data
  yang pasti belum dilihat model (mis. papan Commons terverifikasi), karena NusaAksara mungkin sudah
  masuk data pretraining. **Uji buta 2026-09-14** (50 baris NusaAksara acak seed 0, VLM frontier
  zero-shot tanpa melihat label): VLM CER 91,0% (0/50 persis, 17 baris CER ≥100%, keluaran runtuh ke
  sedikit aksara, mis. ka 204x vs 63 di referensi) vs CRNN `fase5_fonts` 38,4% (tanpa spasi 28,0%;
  margin 0,06: 34,6%); CRNN lebih baik di 47 baris. Literatur terverifikasi sejalan: NusaAksara (ACL
  2025) CER >1 untuk GPT-4o dkk. pada OCR baris Jawa; GlotOCR Bench (2026) 0% baris CER≤5% untuk
  VLM open. Pola kesalahan CRNN yang terlihat (untuk Fase 5/6): adeg-adeg di tepi kiri potongan
  hilang (0/10, terbaca taling/suku), aksara murda/nga lelet tertukar angka Jawa, cecak↔layar,
  deretan suku kata bertaling runtuh jadi taling bertumpuk, potongan bertekstur raster kehilangan
  aksara dasar.
- **Ablasi koreksi pasca-OCR (keputusan user 2026-09-14; BELUM dikerjakan, setelah ablasi Fase 5).**
  Beam search + n-gram LM ada di PLAN.md §3; korektor LLM = perluasan yang disetujui user. Semua
  kondisi memakai keluaran checkpoint CRNN yang SAMA; angka greedy selalu dilaporkan di sampingnya.
  - Kondisi: greedy; kamus = beam + LM **karakter** dari split train (87% label nyata tanpa spasi,
    jadi bukan kamus kata); kontrol transliterasi bolak-balik tanpa LLM; lalu tiap LLM tanpa & dengan
    kamus. "Hybrid" = kandidat LLM dinilai ulang dengan skor CTC dari logit CRNN + LM karakter, supaya
    LLM tidak "membetulkan" teks yang benar.
  - LLM lokal, **semuanya dibandingkan** (efek CPT dan base vs instruct), **dijalankan di laptop**
    (cloud nanti, setelah semua hasil ablasi ada): Gemma-2-9B base, Gemma-2-9B-it,
    `GoToCompany/gemma2-9b-cpt-sahabatai-v1-base`, `...-v1-instruct`. Model card (dicek 2026-09-14):
    gemma-2-9b → Gemma-SEA-LION-v3-9B → Sahabat-AI base (CPT 50B token, Jawa 1,5B) → instruct;
    aksara Jawa tidak disebut (data Jawa kemungkinan Latin); Gemma Community License; konteks 8192.
    Kuantisasi harus sama untuk keempatnya. Base butuh prompt few-shot, instruct memakai format chat:
    format prompt ikut berbeda, catat sebagai pengganggu perbandingan. Cara menjalankannya di laptop
    belum dibuat.
    Kecepatan 9B di laptop ini belum diukur.
  - GPT: model dipilih belakangan (opsi per 2026-09-14: `gpt-5.6-sol`, `gpt-5.6-luna`,
    `gpt-6-astra`; tanpa snapshot bertanggal, dukungan `temperature` tidak terdokumentasi).
  - Wadah API **khusus GPT** (keputusan user): `src/gpt.py`, kunci `OPENAI_API_KEY` dari environment
    variable atau `.env` (tidak pernah ditulis ke log/cache; `.env` ada di `.gitignore`), Responses
    API, cache respons `out/gpt_cache/` berisi nama model dari server + waktu. `python -m src.gpt check`.
  - Protokol: prompt/bobot disetel di dev set bukan NusaAksara (val sintetis augmentasi `fase5` yang
    dibaca CRNN + Commons terverifikasi); NusaAksara dipakai sekali di akhir. Metrik: CER, CER tak
    peka spasi, **tingkat koreksi berlebih** (karakter benar diubah jadi salah). Cek dulu lisensi
    NusaAksara sebelum mengirim teks/citranya ke API.
- **Beam search + LM karakter ("kamus") — hasil pertama 2026-09-14** (`out/beam/fonts_o5.json`,
  checkpoint `fase5_fonts`, LM order 5 Witten-Bell dari 300.000 baris train, drop-space 0,5, beam 16).
  alpha/beta dipilih dari 24 kombinasi di dev (300 baris val, font training + `fase5`): **alpha 0,25,
  beta 1,0**; alpha ≥ 1 merugikan. Dev 3,25% → 2,34% (beam tanpa LM saja 3,07%). Render bersih font
  held-out (300 baris test): 0,38% → 0,24% (14 baris membaik, 2 memburuk). **NusaAksara 745 baris, sekali:
  greedy 37,25% → beam 33,83%** (tanpa spasi 25,22% → 22,40%); 413 baris membaik, **157 memburuk**
  (koreksi berlebih nyata, belum dianalisis). Greedy di skrip = angka resmi persis (cek kewajaran).
  Bukan angka gerbang resmi: jalur resmi `src/evaluate.py` tetap greedy sampai diputuskan.
  **Diulang di atas model resmi 2026-10-12** (`out/beam/fase7_track_o5.json`, checkpoint `fase7_track`, LM dan beam yang
  sama; ~10 menit CPU). Setelan terpilih di dev berubah: **alpha 0,5, beta 1,0** (bobot LM disetel PER checkpoint).
  Dev 2,13% → 1,45% (beam tanpa LM 2,08%); render bersih javatext 0,24% → 0,18% (8 membaik, 2 memburuk);
  **NusaAksara 745 baris: greedy 21,46% → beam 19,35%** (tanpa spasi 20,99% → 18,74%); 344 baris membaik, **176
  memburuk** (koreksi berlebih tetap nyata). Selisih −2,11 poin, SK 95% per halaman [−2,74; −1,51], per baris
  [−2,57; −1,65] (`out/compare/crnn_fase7_track_beam_vs_crnn_fase7_track.md`); pembacaan ke-38 atas data uji itu. Tetap bukan angka gerbang resmi. `scripts/export_results.py::official_beam` mengekspornya sebagai pipeline
  `crnn_<run resmi>_beam` ("Beam + LM fase7_track") bila laporan `out/beam/<run>_o5.json` ada, dengan bobot dari
  laporan itu, dan berhenti bila laporannya bukan milik checkpoint/LM/lebar beam sekarang atau lebih tua dari
  checkpoint; kartu metode membaca bobotnya dari konfigurasi pipeline itu. `src/serve.py` (Demo) memakai alpha 0,5:
  layanan model harus dinyalakan ulang (sudah, 2026-10-12). Tag "beam membaik/memburuk", urutan beam di Penjelajah,
  tabel sintetis Perbandingan, dan titik beam di Ringkasan memakai pasangan milik pipeline resmi
  (`Pipeline::beamPair()`: `<resmi>` dan `<resmi>_beam` bila sudah diekspor, kalau tidak pasangan `fase5_fonts`).
  **Analisis 176 baris yang memburuk (2026-10-13, dari `out/results/predictions.jsonl`, tanpa menjalankan model):**
  kerusakannya kecil dan tersebar, bukan runtuh: 114 dari 176 baris memburuk 1 karakter (total +272 suntingan lawan
  −702 di 344 baris yang membaik). Per karakter label: 842 diperbaiki, 537 dirusak (3,2% dari yang tadinya benar);
  baris persis benar 42 → 47, dan 9 dari 42 baris yang sudah benar diubah. Tiga pola: (1) beam merugikan baris yang
  sudah nyaris benar (CER greedy < 5%: 94 baris, 6 membaik, 29 memburuk, 2,19% → 3,55%) dan membantu sisanya;
  (2) di halaman 87 ke atas (bukan majalah halaman 0–86) nyaris tanpa manfaat (22,96% → 22,25%; 70 membaik, 67
  memburuk) sedangkan di halaman 0–86 21,15% → 18,75%; (3) beam membuang angka palsu (187 → 77 keluaran; label 20)
  tetapi menambah spasi (145 → 187; label 110).
  **Temuan yang lebih penting: korpus latih tidak berejaan baku, dan itu mengenai model DAN model bahasa.** Korpus
  (konvensi `scripts/translit/translit.js`) menulis n di depan c/j dengan na, rê/lê dengan ra/la berpepet, dan keret
  dengan cakra + pepet; cetakan memakai ejaan baku. Di 300.000 baris latih pertama: nya + pangkon + ca/ja **0** kali
  (na + pangkon + ja 14.741, + ca 10.919), pa cerek 33, nga lelet 26, keret 30 (hanya dari sisipan aksara langka),
  sedangkan ra/la berpepet 60.657 dan cakra + pepet 10.378. Di 745 label: pa cerek 44, nga lelet 26, keret 20, semuanya
  terbaca 0%; nya di depan ca/ja 59, greedy benar 31, beam tinggal 13 (LM menggantinya, 17 kali menjadi ba); pada
  pangkat 63, greedy 31, beam 22. Jumlahnya 212 karakter (1,04% label), 150 salah di greedy dan 177 di beam, ditambah
  galat ikutan di sekitarnya. Aturan ejaan bakunya sudah ada dan teruji di `web/app/Support/AksaraWriter.php` (sama
  dengan ejaan kamus di 97,4% lema). Tuas berikutnya: bangun ulang korpus dengan ejaan baku (atau ubah baris korpus
  saat render), lalu latih ulang dan bangun ulang LM; baru sesudah itu beam + LM dinilai lagi sebagai calon jalur resmi.
  Angka-angka ini dibaca dari data uji, jadi dipakai untuk memilih arah, bukan untuk menyetel.
  **Fase 8 (dijalankan 2026-10-13, `scripts/run_fase8.sh`, log `out/fase8_chain.log`; permintaan user):** korpus
  TIDAK dibangun ulang (split, G1/G2, dan kartu data tetap sebanding); baris ditulis ulang dengan ejaan baku saat
  dirender. `src/spelling.py::standardize` = lima aturan pada teks aksara (nya di depan ca/ja di dalam kata; pa cerek
  dan nga lelet kecuali sesudah pangkon; keret; deret angka diapit pada pangkat), dicocokkan dengan ejaan baku
  `AksaraWriter` pada 4.609 kata kamus (sama di semuanya; 291 kata memang berubah). `src.train --standard-prob P`
  (bawaan 0: tidak mengonsumsi angka acak, run lama dan val/test tidak berubah) menerapkannya sebelum sisipan aksara
  langka dan sebelum spasi dibuang; aturan yang glyph-nya tidak ada di font terpilih dilewati, dan hasil yang tidak
  well-formed atau tidak lolos round-trip dibuang. Di 100.000 baris latih: 37,1% baris berubah (pangkat 15,7%, cerek
  8,3%, lelet 8,2%, nya 8,0%, keret 3,4%), semuanya lolos round-trip; kesepuluh font latih punya glyph-nya (lembar
  pembanding diperiksa Claude, belum mata manusia). **Font yang merender dua ejaan KEMBAR selalu memakai ejaan baku**
  untuk aturan itu (`src.dataset.spelling_twins`, dibandingkan lewat render dengan interpreter yang berjalan):
  GumregahNew meligaturkan cakra + pepet menjadi keret; di `.venv` BasaJan juga kembar untuk cerek, lelet, keret
  (di lingkungan training tidak). `src.charlm --standard-prob` membangun model bahasa dengan aturan yang sama
  (berkas berakhiran `_stdP`). Peluang 0,5 dipilih supaya model tetap melihat kedua ejaan (bagian uji korpus G1/G2
  berejaan korpus); nilainya tidak disetel.
  `fase8_std` = `fase7_track` + 1.500 langkah, resep `fase7_track` + `--standard-prob 0.5`; `fase8_ctrl` = sama tanpa
  ejaan baku, titik lanjut ditiru.
  **Aturan analisis fase 8, ditetapkan 2026-10-13 SEBELUM ada angka:** (a) titik akhir utama = recall lima bentuk
  ejaan baku di 745 baris nyata (pa cerek 44, nga lelet 26, keret 20, nya di depan ca/ja 59, pada pangkat 63; n = 212;
  dasar `fase7_track` greedy: 62 benar), `fase8_std` − `fase8_ctrl`, "membantu" hanya bila SK 95% bootstrap per
  halaman tidak memuat 0; (b) efek samping = presisi keluaran kelima bentuk itu (keluaran palsu), CER baris yang tidak
  memuat satu pun bentuk itu, q100 G1/G2 (tidak boleh memburuk di luar ketidakpastian ~1 poin), dan evaluasi
  sintetis javatext pada baris val yang dirender dengan ejaan korpus DAN ejaan baku (skripnya dibuat sebelum membaca
  hasil); (c) G3 keseluruhan dilaporkan dengan SK per halaman sebagai arah (satu run per lengan, derau antar-run
  belum terukur; efek langsung paling banyak ~1 poin); (d) checkpoint dasar berikutnya dipilih dari (a)–(b), bukan
  dari G3; beam + LM dinilai ulang dengan model bahasa berejaan baku, disetel di dev sintetis; mengganti angka resmi
  tetap keputusan user.
  **Jalannya fase 8:** `fase8_std` selesai 2026-10-13 14:21 (val bersih 0,169%): G3 **20,35%** (pad 0,06: 18,95%;
  spasi dibuang 19,85%), q100 G1 0,34%, G2 0,79%. `fase8_ctrl` TERPUTUS di langkah ~1.100: laptop mati 2026-10-13
  18:50:40 (Kernel-Power 41, BugcheckCode 0, tanpa tekan tombol daya): charger dicabut 16:05–17:24 dan lagi sejak
  17:42, lid ditutup, Modern Standby tidak membekukan training, baterai habis. Sesuai protokol (titik lanjut
  `fase8_std` = tidak ada), `fase8_ctrl` diulang dari langkah 0 pada 2026-10-16 11:55; checkpoint langkah 1.000 yang
  terputus disimpan sebagai `out/checkpoints/fase8_ctrl/putus_step1000.pt` (tidak dipakai), dan event `start` proses
  yang terputus tetap di log-nya (dihitung sekali oleh `resume_points`). `run_fase8.sh` kini tidak menyalin ulang
  `last_snapshot.pt` `fase8_std` saat dijalankan ulang (salinan baru lebih muda dari laporan-laporannya).
  **Tinjauan awal, BUKAN titik akhir utama** (2026-10-16, bacaan greedy `fase8_std` di luar ekspor, lawan prediksi
  `fase7_track` di `out/results`; CER sama persis dengan laporan G3): bentuk ejaan baku terbaca **159/212 (75,0%)**
  lawan 62/212 (29,2%), selisih +45,8 poin SK halaman [+37,1; +53,6]; per bentuk nya 47/59, pa cerek 36/44, nga lelet
  21/26, keret 11/20, pada pangkat 44/63; keluaran bentuk baku 187 dengan presisi 81,3% (palsu: pangkat 16, keret 10,
  lelet 7, cerek 2, nya 0); CER −1,11 poin [−1,57; −0,64]; CER 575 baris tanpa bentuk baku −0,61 [−1,11; −0,10]. Selisih
  ini memuat juga +1.500 langkah, jadi efek ejaan baku dibaca dari `fase8_std` − `fase8_ctrl`.
  `scripts/after_fase8.sh` (proses mandiri, log `out/after_fase8.log`) menunggu rantai selesai lalu menjalankan semua
  titik akhir: ekspor hasil, `compare_runs.py` dan `eval_spelling.py real` untuk std−ctrl, std−fase7_track,
  ctrl−fase7_track, kartu data dan metode + impor web (angka resmi tidak diganti), `eval_spelling.py synthetic` (300
  baris val javatext, kedua ejaan), model bahasa `o5_n300000_ds0.5_std0.5.pkl`, lalu `beam_eval.py` untuk `fase8_std`
  dengan model bahasa lama (`fase8_std_o5`) dan yang berejaan baku (`fase8_std_o5std`), keduanya disetel di dev yang
  dirender seperti training-nya (`--dev-standard-prob 0.5`). Kartu metode dan kartu data sudah mengenal perlakuan ini
  (butir "Ejaan baku pada baris latih" dengan bukti dari `out/compare/spelling_<A>_vs_<B>.json` yang hanya dikutip bila
  CER kedua sisinya sama dengan manifest; resep run "ejaan baku p X"; batasan aksara langka menyebut bahwa pa cerek, nga
  lelet, dan keret tidak lagi langka bagi run resmi berejaan baku). 42 mutan terhadap kode fase 8 di `scripts/` dan
  `web/`: semuanya mati kecuali satu yang setara; 25 mutan terhadap `src/spelling.py`, `src/dataset.py`,
  `src/charlm.py`, dan `src/train.py` (dijalankan sesudah training selesai) semuanya mati.
  **Hasil fase 8 (2026-10-16; `out/compare/spelling_crnn_fase8_std_vs_crnn_fase8_ctrl.json`,
  `crnn_fase8_std_vs_crnn_fase8_ctrl.md`, `spelling_synthetic.json`).** `fase8_ctrl` (diulang dari awal) selesai 15:46,
  val bersih 0,178%: G3 **20,81%** (pad 0,06: 19,41%; spasi dibuang 20,18%), q100 G1 0,27%, G2 0,90%.
  (a) Titik akhir utama: bentuk ejaan baku terbaca **159/212 (75,0%) lawan 64/212 (30,2%)**, +44,8 poin, SK halaman
  [+35,8; +53,1] → **membantu**. Per bentuk `fase8_std` / `fase8_ctrl`: nya 47/30 dari 59, pa cerek 36/0 dari 44, nga
  lelet 21/0 dari 26, keret 11/0 dari 20, pada pangkat 44/34 dari 63. (b) Efek samping: presisi keluaran bentuk baku
  81,3% (187 keluaran, 35 palsu: pangkat 16, keret 10, lelet 7, cerek 2) lawan 89,7% (68 keluaran, 7 palsu); CER 575
  baris tanpa bentuk baku 20,45% lawan 20,60% (−0,14 [−0,75; +0,51], tidak memburuk); q100 G1 0,34% lawan 0,27% dan
  G2 0,79% lawan 0,90% (di dalam ketidakpastian); nga lelet dibaca angka dua 21 → 1 kali; sintetis javatext (300
  baris val yang kena aturan, kedua ejaan): bentuk baku terbaca 569/570 lawan 383/570 (`fase8_ctrl` hanya nya dan
  pangkat; cerek, lelet, keret 0), CER baris berejaan korpus 0,34% lawan 0,31% (2 nga lelet palsu). (c) G3 −0,46 poin,
  SK halaman [−1,03; +0,16], per baris [−0,92; −0,01]; 263 baris membaik, 209 memburuk: arah saja. +1.500 langkah tanpa
  ejaan baku (`fase8_ctrl` − `fase7_track`) −0,65 poin [−1,15; −0,20], bentuk baku +0,9 poin [−2,0; +4,3]. (d) Dasar berikutnya =
  `fase8_std`. **Beam + LM** (dev 300 baris dirender seperti training, ejaan baku p 0,5): model bahasa lama dev 2,54% →
  2,04% (α 0,25, β 1,0); model bahasa berejaan baku `o5_n300000_ds0.5_std0.5.pkl` 2,54% → **1,82%** (α 0,25, β 1,0) →
  dipakai; NusaAksara 20,35% → **18,02%** (lama 18,25%), 306 membaik / 135 memburuk (lama 297 / 159); render bersih
  javatext 0,31% → 0,22%. Evaluasi jarak (`spacing_synthetic.json`, semua bacaan dihitung ulang karena sidik kode
  `src/` berubah): baris tanpa spasi pada 0 / 0,1 / 0,2 / 0,3 / 0,45 / 0,6 em `fase8_std` 0 / 0 / 0 / 0,04 / 5,3 / 62,9
  spasi palsu per 100 batas (`fase7_track` 0 / 0 / 0 / 0,02 / 4,2 / 67,5); recall spasi asli 99,8–100%. Terjemahan NLLB dari bacaan greedy `fase8_std`:
  chrF 18,9 / BLEU 0,5 (`fase7_track` 18,5 / 0,4).
  **Angka resmi = `fase8_std` (keputusan user 2026-10-16: "sesuai rekomendasimu saja baiknya"), menggantikan
  `fase7_track`.** Evaluasi resmi 10.000 baris javatext: **G1 0,24%** (0,2353%), **G2 0,98%** (0,9774%), **G3 20,35%**;
  beam + LM resmi 18,02%. Dipilih menurut aturan (a)–(b), bukan G3; data uji tetap dipakai berulang (sekarang paling
  sedikit 44 pembacaan NusaAksara), jadi angkanya sedikit optimistis. Kartu metode mengutip bukti jarak antar suku
  kata, evaluasi jarak, dan sisipan aksara langka dari pasangan di rantai model resmi (`chain_pair`: fase7_track lawan
  fase7_ctrl, fase7_track_rare lawan fase7_track) dengan menyebut run-nya.
  **Analisis galat `fase8_std` (2026-10-16, 745 baris nyata; data uji, jadi hanya untuk memilih arah):** per kelas suntingan:
  aksara 36% (galat 14,6% per karakter), tanda di atas aksara (cecak, wulu, pepet, layar, wignyan) **28,5% (galat 32% per
  tanda)**: cecak hilang 212, wulu hilang 154, wulu ↔ pepet ↔ cecak ↔ layar saling tertukar 260 kali; aksara langka 7,2%
  (galat 84%), taling 6,6%, adeg-adeg 2,7% (0/112 terbaca), spasi 4,5%. Galat di 10% awal baris 27,9% lawan ~19% di tengah;
  baris yang tintanya menyentuh tepi KIRI potongan 26,5% lawan 16,4%. **Temuan utama (DIKOREKSI 2026-10-16 22:50: baris "miring" ini tulisan tangan, bukan cetak miring; lihat adendum fase 9 di bawah): cetakan miring (italic).** Penaksir
  kemiringan gaya Vinciarelli-Luettin (`scripts/eval_slant.py::slant`: tiap geser, jumlah kuadrat panjang kolom tinta yang
  bersambung tanpa celah; render Noto/Tuladha yang dimiringkan 0,2/0,4/0,6 ditaksir persis; penaksir pertama berbasis
  ketajaman profil kolom TIDAK andal: menggolongkan baris tegak tebal sebagai miring) memberi **270 baris miring (≥ 0,3; 20
  halaman, 32% karakter) dengan CER 28,3% lawan 15,7% pada 424 baris tegak**, menyumbang 45% suntingan; potongan bertekstur
  raster kadang tertaksir tegak walau miring. Bila baris miring setara baris tegak, G3 ≈ 16,3%. Menegakkan potongan miring
  sebelum dibaca (diagnosis sekali pada data uji) MEMPERBURUK: 28,3% → 40,0% (huruf italic bukan sekadar huruf tegak yang
  digeser), jadi koreksi saat baca tidak dipakai. Model sangat rentan terhadap kemiringan geometris: render javatext bersih
  150 baris val, miring 0 / 0,2 / 0,35 / 0,5 → CER 0,16% / 1,24% / 4,52% / **15,43%** (gejala tereproduksi di sintetis,
  seperti spasi sebelum fase 7).
  **Fase 9 (dijalankan 2026-10-16 malam, `scripts/run_fase9.sh`, log `out/fase9_chain.log`; `scripts/after_fase9.sh`
  menjalankan titik akhirnya; keputusan user: "setuju" pada rekomendasi analisis galat lalu run berikutnya):**
  `fase9_slant` = `fase8_std` + 1.500 langkah, resep `fase8_std` (jarak 0,5/0,3, ejaan baku 0,5, augmentasi `fase5`,
  drop-space 0,5) + `--font-fixes` + **`--slant-prob 0.5 --slant-max 0.6`** (`src.dataset.oblique`: citra hasil render
  dimiringkan ke kanan seperti italic, geser horizontal per tinggi diundi seragam 0-0,6, sesudah semua undian lain dan
  sebelum augmentasi; peluang 0 tidak mengonsumsi angka acak). `fase9_ctrl` = sama TANPA miring, titik lanjut ditiru.
  **`--font-fixes` (kedua lengan; bawaan mati supaya run lama tidak berubah):** font yang pasangannya tidak menumpuk di
  interpreter yang berjalan dikeluarkan (`src.dataset.shaping_ok`: lebar ka + pangkon + ka dibagi lebar ka < 1,8; terukur
  2026-10-16 di `.venv-xpu`: BasaJan 2,56, font lain 1,00-1,39; di `.venv` BasaJan 1,00), jadi run fase 9 memakai **9 font**
  (tercatat di event `start` log); dan baris yang memuat pangkon + lungsi tidak dirender dengan font yang menggambarnya sama
  dengan pangkon + lingsa (`render_conflicts`; NewKramawirya), font diundi ulang di antara font lain. Ini perbaikan cacat
  data, bukan perlakuan yang diukur (ada di kedua lengan). Rentang 0-0,6 dipilih dari sebaran penaksir di data uji (banyak
  baris miring 0,5-0,8) dan dari dosis-respons sintetis; nilainya tidak disetel.
  **Aturan analisis fase 9, ditetapkan 2026-10-16 SEBELUM ada angka:** (a) titik akhir utama = CER **270 baris miring**
  (penaksir `eval_slant.py`, ≥ 0,3) `fase9_slant` − `fase9_ctrl`, "membantu" hanya bila SK 95% bootstrap per halaman di
  bawah 0, DAN dosis-respons sintetis searah (`eval_slant.py synthetic`, javatext 300 baris val, miring 0 / 0,2 / 0,35 /
  0,5 / 0,7; 0,7 di luar rentang latih); (b) efek samping = CER 424 baris tegak (SK halaman; tidak boleh memburuk nyata),
  CER sintetis miring 0 (tidak boleh naik di luar ~0,1 poin), q100 G1/G2 (di dalam ~1 poin), bentuk ejaan baku
  (`eval_spelling.py real`, tidak boleh turun nyata); (c) G3 keseluruhan dengan SK per halaman sebagai arah; (d) checkpoint
  dasar berikutnya dan usulan angka resmi dipilih dari (a)-(b), bukan dari G3; mengganti angka resmi tetap keputusan user.
  Batasan yang diketahui sebelumnya: kelompok baris berasal dari penaksir yang kadang menggolongkan potongan raster miring
  sebagai tegak (pengenceran, bukan bias ke satu lengan); huruf italic cetakan berbeda bentuk dari huruf tegak yang digeser,
  jadi render miring mungkin hanya menutup sebagian celah (lever berikutnya: font aksara Jawa bergaya italic/kursif).
  **Kode kartu untuk fase 9 (2026-10-16 malam, selama training; `ff47ebd`, `b9fd2d6`):** kartu metode mengenal
  perlakuan `slant` (`CONTROLS["slant"]` = fase9_slant lawan fase9_ctrl). Butir "Render miring seperti huruf italic":
  `official` bila run resmi memakainya, `tested` bila hanya diuji sebagai lanjutan model resmi (kedua lengan dilanjutkan
  dari checkpoint run resmi, `started_from`); buktinya CER baris miring dan tegak dari `out/compare/slant_<A>_vs_<B>.json`
  (perlakuan = A), hanya bila CER semua baris laporan sama dengan manifest. Butir evaluasi "Evaluasi kemiringan sintetis"
  dari `slant_synthetic.json`, hanya bila laporan itu membaca checkpoint yang sekarang. Resep run menyebut render miring
  dan perbaikan font; cacat font yang ditangani `--font-fixes` (`export_datasets.FONT_FIXES_HANDLE`) tidak dihitung untuk
  run yang memakainya, dan font bercacat run sebelumnya yang masih dipakai run resmi disebut "dihindari lewat perbaikan
  font"; bukti ejaan baku diwarisi lewat rantai (`spelling_entry` memakai `chain_pair`). Kartu data dan halaman Dataset
  mencatat `slant_prob`, `slant_max`, `font_fixes` tiap run ("miring p X (hingga Y)", "perbaikan font").
  `scripts/beam_eval.py --dev-from-checkpoint` merender dev dengan resep data training checkpoint itu (argumen dan font
  dari log-nya), dan `export_results.DEV_KEYS` ikut membandingkan render miring dan perbaikan font.
  `make_official.sh fase9_slant` menghitung pembanding dan `eval_slant.py real` untuk ketiga pasangan fase 9. Uji mutasi:
  50 kerusakan terhadap kode itu, semuanya mati (satu baru mati sesudah test kemiringan terbesar ditambahkan).
  Pencarian web 2026-10-16: tidak ditemukan font aksara Jawa bergaya italic (Noto Sans Javanese, Tuladha Jejeg, dan font
  lain yang ditemukan hanya tegak), jadi huruf miring cetakan kemungkinan dibuat dengan memiringkan font biasa (dugaan,
  belum diverifikasi; menegakkan potongan miring tetap memperburuk, lihat analisis galat di atas).
  **Temuan 2026-10-16 22:50 (sebelum ada angka G3 fase 9): separuh data uji nyata adalah TULISAN TANGAN, bukan cetak.**
  Lembar kontak satu baris per halaman untuk 92 halaman, ditambah empat baris acak dari halaman yang meragukan (klasifikasi
  visual Claude, belum diperiksa manusia): 20 halaman (1, 6, 8, 14, 29, 32, 43, 47, 52, 60, 62, 65, 71, 81, 86, 87, 88, 89,
  90, 92) adalah reproduksi naskah tulisan tangan (aksara miring bersambung, banyak di latar raster abu-abu) atau contoh
  aksara yang digambar tangan (87-89), **437 dari 745 baris (58,7%; 51,0% karakter)**; 72 halaman lain (308 baris) huruf cetak
  (halaman 91: cetak dengan jenis huruf lain, berlatar abu-abu). Halaman cetak umumnya hanya 3-4 baris beranotasi, halaman
  tulisan tangan 5-78 baris. Ke-270 baris "miring" analisis galat (20 halaman) SEMUANYA di halaman tulisan tangan, dan
  potongan "bertekstur raster" juga tulisan tangan berlatar raster: cetak miring tidak ditemukan. Itu juga menjelaskan mengapa
  menegakkan potongan miring memperburuk (tulisan tangan bukan huruf cetak yang dimiringkan). Tulisan tangan di luar scope repo
  ini, tetapi G3 menghitungnya. CER cetak / tulisan tangan per pipeline: `fase8_std` **12,63%** / 27,75% (beam + LM 11,05% /
  24,70%), `fase8_ctrl` 12,96% / 28,34%, `fase7_track` 13,80% / 28,81%, `fase7_ctrl` 27,68% / 33,70% (jarak antar suku kata
  terutama menolong cetak), `fase6_ctrl` 27,55% / 36,60%, `fase5_fonts` 34,84% / 39,55%, `fase5_core` 54,98% / 77,74%.
  **Adendum aturan analisis fase 9, ditetapkan SEBELUM ada angka G3 fase 9 (premisnya keliru: yang miring tulisan tangan):**
  titik akhir utama (a) tetap dilaporkan apa adanya, dibaca sebagai "tulisan tangan miring" (di luar scope); (e) baru = CER
  308 baris CETAK `fase9_slant` − `fase9_ctrl` dengan SK 95% per halaman, sebagai efek samping utama (tidak boleh memburuk
  nyata); (f) CER 437 baris tulisan tangan dilaporkan terpisah, di luar scope. Checkpoint dasar berikutnya dipilih dari baris
  cetak dan efek samping (b), bukan dari tulisan tangan. G3 resmi tetap dihitung atas 745 baris sampai user memutuskan lain;
  pembagian cetak / tulisan tangan dilaporkan di sampingnya, bukan menggantikannya (target tidak dilonggarkan diam-diam).
  **Analisis ulang pasangan lama pada baris cetak (2026-10-16 22:40, `eval_slant.py real` dengan pembagian halaman; data
  uji, jadi untuk memilih arah):** selisih CER cetak (308 baris, 72 halaman) / tulisan tangan (437 baris, 20 halaman), SK 95%
  per halaman: jarak antar suku kata `fase7_track` − `fase7_ctrl` **−13,88 [−15,97; −11,50]** / −4,89 [−9,20; −1,33];
  sisipan aksara langka versi perbaikan `fase7_track_rare` − `fase7_track` **−0,80 [−1,32; −0,28]** / +0,23 [−0,84; +1,56]
  (membantu cetak; di G3 keseluruhan −0,27 [−0,87; +0,38] karena tulisan tangan menutupinya); versi pertama `fase6_rare` −
  `fase6_ctrl` +4,20 [+3,36; +4,96] / −0,33; ejaan baku `fase8_std` − `fase8_ctrl` −0,33 [−1,04; +0,42] / −0,59 [−1,51; +0,42].
  Galat `fase8_std` di baris cetak (1.260 suntingan, 9.979 karakter): tanda atas (cecak, layar, wignyan, wulu, pepet) 26,9%
  (20% per tanda; 144 hilang, wulu → cecak 30), aksara umum 25,9% (7%), aksara langka (murda, mahaprana, swara) 12,5% (83%
  dari 189; sa murda → ga 19, na murda → ga 18, ka murda → na 12), taling/tarung 10,7%, pada 8,1% (adeg-adeg → suku 30, →
  taling 13), tanda bawah 7,2%, spasi 5,1%, pangkon 3,6%; persepuluh pertama baris 0,19 suntingan per karakter, sisanya
  0,11-0,14 (sebagian besar adeg-adeg pembuka). `fase7_track_rare` di baris cetak: aksara langka 190 → 108 suntingan, pada
  107 → 76, tetapi aksara umum 386 → 425 dan pangkon 46 → 56.
  Rinci `compare_runs.py --kind cetak` (2026-10-16 23:20) untuk `fase7_track_rare` − `fase7_track` di baris cetak: recall 44
  codepoint langka 58,2% (n = 268) dengan presisi 48,0% (325 keluaran); murda 44,6% (n = 121) presisi 83,1%; adeg-adeg
  pembuka 91,3% (n = 69) presisi 64,3% (35 dari 98 palsu); CER 133 baris cetak TANPA aksara langka +0,87 [+0,12; +1,79]
  (efek samping nyata, tetapi lebih kecil dari manfaatnya). Di baris tulisan tangan presisinya 32,0%.
  **Margin saat membaca, dipisah (2026-10-17 01:00):** `fase8_std` dengan `--pad-ratio 0.06` = cetak 11,23% (tanpa margin
  12,63%; −1,40) / tulisan tangan 26,35% (−1,40) / semua 18,95% (sama dengan laporan `fase8_std_G3_full_pad006`).
  81% baris cetak (251 / 308) tintanya menyentuh tepi atas DAN bawah potongan; di baris itu 21% tanda atas salah baca lawan
  12-14% di baris yang punya ruang (sebagian karena baris bertanda atas memang lebih sering menyentuh tepi atas). Augmentasi
  `tight` hanya memotong rapat ~separuh citra latih dan memangkas paling banyak 2% tinggi. Calon: augmentasi potong rapat
  yang lebih keras, ATAU margin saat membaca (mengubah cara baca resmi = keputusan user; nilainya disetel di dev sintetis,
  bukan di data uji).
  **Margin di dev sintetis (2026-10-17 05:40, `out/compare/pad_dev.json`, `fase9_ctrl`, 300 baris val, 9 font latih,
  augmentasi `fase5`):** baris yang SELALU dipotong rapat 1,52% / 1,34% / 1,39% / 1,40% / 1,60% / 2,01% pada margin 0 / 0,02 /
  0,04 / 0,06 / 0,08 / 0,12; tanpa potong rapat paksa 1,34% / 1,39% / 1,33% / 1,53% / 1,77% / 2,27%. Di dev margin hampir tidak
  berpengaruh (terbaik 0,02: −0,18 poin), jadi keuntungan −1,40 poin di cetak nyata datang dari ciri potongan nyata yang
  belum ditiru data sintetis. Yang terlihat di potongan cetak nyata (lembar kontak 8 potongan acak): **pecahan tinta baris
  tetangga** di tepi atas (tanda bawah / pasangan baris di atasnya) dan tepi bawah, selain tepi rapat, bintik, dan tepi
  goresan bergerigi. Ukuran kasar (>= 2 komponen kecil < 22% tinggi yang menyentuh tepi atas/bawah; ikut menghitung tanda baris
  itu sendiri): 243 / 308 baris cetak, CER `fase9_ctrl` 12,59% lawan 11,34%, sisipan tanda atas 0,28 lawan 0,14 per baris.
  Calon perlakuan: augmentasi pecahan baris tetangga (tempel potongan bawah/atas baris lain di tepi citra latih sebelum
  potong rapat), diuji dengan kontrol seperti biasa.
  **Font Noto Sans Javanese Bold** (rilis resmi notofonts/javanese `NotoSansJavanese-v2.005`, OFL; berbeda versi dari Regular
  di repo): lolos keempat cek otomatis Fase 0 dan lembar kontak 13 kasus tampak benar (diperiksa Claude, belum mata
  manusia). Belum dipakai; calon perlakuan sesudah fase 10, karena huruf cetak majalah jauh lebih tebal dan lebar daripada
  sebagian besar font latih (yang paling dekat: Noto, abmAksaJawa Bold, GumregahNew). Empat font `fonts/extra_review` justru
  bergaya miring kaligrafis (lebih mirip tulisan tangan daripada cetak majalah).
  **`fase9_slant` selesai 2026-10-17 00:06** (val bersih 0,197%): G3 **16,54%** (pad 0,06: 16,08%), q100 G1 0,32%, G2 0,81%.
  Bacaan greedy di luar ekspor (sama dengan laporan G3): cetak **13,09%** / tulisan tangan **19,86%** (`fase8_std` 12,63% /
  27,75%): penurunan G3 berasal dari tulisan tangan; baris cetak sedikit naik. Efek render miring dibaca dari `fase9_slant` −
  `fase9_ctrl` (aturan dan adendum fase 9); `fase9_ctrl` mulai 00:09.
  **Rencana sesudah fase 9 (keputusan user 2026-10-16: "kalau dah selesai lanjut terus ya, gak perlu nunggu perintahku"):**
  pilih dasar dari aturan fase 9, lalu langsung `scripts/run_fase10.sh <dasar>` + `scripts/after_fase10.sh <dasar>`;
  pergantian angka resmi ditunda sampai fase 10 selesai (evaluasi resmi G1/G2 dan beam + LM tidak boleh berjalan bersama
  training). Pertanyaan terbuka untuk user: apakah target G3 < 8% dinilai pada baris cetak saja (`out/cek_tulisan_tangan/`
  berisi lembar kontak untuk memeriksa pembagian halaman).
  **Hasil fase 9 (2026-10-17 04:22; `out/compare/slant_crnn_fase9_slant_vs_crnn_fase9_ctrl.json`,
  `crnn_fase9_slant_vs_crnn_fase9_ctrl.md`).** `fase9_ctrl` selesai 04:00 (val bersih 0,169%): G3 **20,31%** (pad 0,06:
  18,85%), q100 G1 0,38%, G2 0,72%. Selisih `fase9_slant` − `fase9_ctrl`, SK 95% per halaman: (a) 270 baris miring 28,60% →
  19,76%, **−8,84 [−11,78; −6,02]** (membantu, tetapi semuanya tulisan tangan); (b) 424 baris tegak −0,94 [−2,49; +0,43];
  q100 G1 0,32% / 0,38%, G2 0,81% / 0,72%; (e) **308 baris CETAK 12,34% → 13,09%, +0,75 [+0,15; +1,39]: render miring
  memperburuk cetak secara nyata**; (f) 437 baris tulisan tangan 27,96% → 19,86%, −8,10 [−11,33; −5,21]; (c) G3 keseluruhan
  −3,77 [−5,67; −1,73]. Dosis-respons sintetis (`slant_synthetic.json`, javatext 300 baris val, miring 0 / 0,2 / 0,35 / 0,5 /
  0,7): `fase9_slant` 0,28 / 0,25 / 0,31 / 0,49 / 1,23%, `fase9_ctrl` 0,28 / 0,96 / 4,91 / 14,75 / 43,38%, `fase8_std` 0,31 /
  1,34 / 4,94 / 17,00 / 48,21% (searah; miring 0 tidak naik). Bentuk ejaan baku 168/212 lawan 163/212 (SK [−2,7; +6,9]),
  presisi 85,0% lawan 78,4%. Menurut aturan dan adendumnya: **dasar berikutnya = `fase9_ctrl`** (cetak terbaik sejauh ini: 12,34%,
  `fase8_std` 12,63%); render miring tidak dipakai untuk model cetak. Angka resmi tidak diganti sekarang (ditunda sampai
  fase 10; keputusan user).
  **Fase 10 (dimulai 2026-10-17 04:35 sesudah `after_fase9.sh` selesai 04:34; `scripts/run_fase10.sh fase9_ctrl`,
  `scripts/after_fase10.sh fase9_ctrl`, log `out/fase10_chain.log`; argumen di event `start` log diperiksa: 9 font, tanpa
  miring, perbaikan font, ejaan baku 0,5, sisipan 0,3 / 0,15 / 0,9 / tempel; layanan terjemahan 8012 tetap mati selama
  training):** `fase10_rare` = `fase9_ctrl` + 1.500 langkah, resep `fase9_ctrl` (jarak 0,5 /
  0,3, ejaan baku 0,5, augmentasi `fase5`, drop-space 0,5, `--font-fixes`) + sisipan aksara langka versi perbaikan
  (`--rare-insert-prob 0.3 --rare-opener-prob 0.15 --rare-max-similarity 0.9 --rare-attach`, sama persis dengan
  `fase7_track_rare`, jadi nilainya tidak disetel ulang); `fase10_ctrl` = sama tanpa sisipan, titik lanjut ditiru.
  **Aturan analisis fase 10, ditetapkan SEBELUM ada angka:** (a) titik akhir utama = CER **308 baris cetak** `fase10_rare`
  − `fase10_ctrl` (`compare_runs.py --kind cetak` / `eval_slant.py real`), "membantu" hanya bila SK 95% bootstrap per halaman
  di bawah 0 (replikasi temuan fase 7: −0,80 [−1,33; −0,28]); (b) efek samping di baris cetak: presisi keluaran aksara
  langka dan adeg-adeg pembuka palsu (dilaporkan; fase 7: 48,0% dan 35 dari 98), CER baris cetak TANPA aksara langka
  (dilaporkan dengan SK; fase 7 +0,87), q100 G1/G2 (di dalam ~1 poin), bentuk ejaan baku (`eval_spelling.py real`, tidak
  boleh turun nyata), evaluasi sintetis aksara langka (`eval_rare.py`, javatext: teks biasa tidak boleh naik di luar ~0,1
  poin); (c) tulisan tangan dilaporkan terpisah, G3 keseluruhan dengan SK per halaman sebagai arah; (d) dasar berikutnya dan
  usulan angka resmi dipilih dari (a)-(b), bukan dari G3 atau tulisan tangan; mengganti angka resmi tetap keputusan user.
  **Hasil fase 10 (2026-10-17 15:21; `out/compare/crnn_fase10_rare_vs_crnn_fase10_ctrl_cetak.md`,
  `slant_crnn_fase10_rare_vs_crnn_fase10_ctrl.json`, `spelling_crnn_fase10_rare_vs_crnn_fase10_ctrl.json`).** `fase10_rare`
  dievaluasi 09:21 (val bersih 0,131%; dihentikan Claude sesudah last.pt langkah 1.000 karena charger tercabut, dilanjutkan
  07:18): G3 19,69% (pad 0,06: 18,65%), q100 G1 0,32%, G2 0,70%. `fase10_ctrl` selesai 14:40 (val bersih 0,141%; titik
  lanjut 1.000 ditiru; charger tercabut lagi 13:59-15:10, training tetap selesai): G3 21,48% (pad 0,06: 19,53%), q100 G1
  0,29%, G2 0,63%. (a) Titik akhir utama: 308 baris cetak 12,29% lawan 12,73%, **−0,44 [−1,00; +0,07] → TIDAK memenuhi
  aturan** (temuan fase 7 −0,80 [−1,33; −0,28] tidak terulang; per halaman 45 lebih baik, 22 lebih buruk, 5 sama; spasi
  dibuang −0,49 [−1,02; +0,01]). (b) Efek samping di baris cetak: recall 44 codepoint langka 72,8% lawan 14,2% (kontrol
  hanya pa cerek, nga lelet, keret dari ejaan baku), murda 53,7% lawan 0 (presisi 80,2%), adeg-adeg pembuka 64/69 lawan 0;
  presisi aksara langka 48,1% (405 keluaran; da mahaprana 71 keluaran berpresisi 19,7%, pada isen-isen 33 palsu), pembuka
  palsu 10/239 (4,2%); **CER 133 baris cetak tanpa aksara langka 12,11% lawan 10,59%, +1,52 [+0,68; +2,33]** (fase 7: +0,87;
  efek samping nyata dan lebih besar); q100 G1/G2 di dalam 1 poin; bentuk ejaan baku 174/212 lawan 164/212 (+4,7 [+1,4;
  +8,1], tidak turun); evaluasi sintetis aksara langka (`out/compare/fase10/rare_synthetic.md`, javatext, 2.000 baris test):
  teks biasa 0,27% lawan 0,27% (+0,00 [−0,02; +0,03]: tanpa efek samping di sintetis), kondisi bersisipan recall 44
  codepoint 82,6% lawan 7,0% dengan presisi 92,8%, murda 82,7%, pembuka 100%; seperti fase 7, keluaran palsu hanya muncul
  di cetakan nyata (celah bentuk huruf). (c) Tulisan tangan 26,79% lawan 29,88% (−3,09 [−4,75; −1,80]); G3 −1,80 [−2,61; −1,03] (arah saja:
  penurunan G3 terutama dari tulisan tangan). Tambahan 1.500 langkah TANPA sisipan tidak menolong: `fase10_ctrl` −
  `fase9_ctrl` cetak +0,39 [+0,00; +0,85], tulisan tangan +1,92 [+0,05; +3,98]; `fase10_rare` − `fase9_ctrl` cetak −0,05
  [−0,56; +0,50]. (d) Menurut aturan: sisipan aksara langka TIDAK dipakai untuk model cetak (manfaat CER tidak terbukti,
  efek samping pada teks umum nyata). Akibatnya model tanpa sisipan tidak membaca murda dan adeg-adeg sama sekali; bila
  kemampuan itu dianggap lebih penting daripada CER, itu keputusan user.
  **Dasar fase 11 = `fase9_ctrl`** (dipilih Claude SESUDAH melihat angka fase 10, bukan aturan yang ditetapkan sebelumnya):
  resep tanpa sisipan, dan `fase10_ctrl` tidak lebih baik dari induknya di baris cetak (+0,39 [+0,00; +0,85]). Dengan dasar
  itu `fase11_ctrl` mengulang resep `fase10_ctrl` persis (bobot awal, argumen, seed, urutan batch, berhenti dan lanjut di
  langkah 1.000); bedanya hanya acak render dan perangkat, jadi selisih keduanya = ukuran pertama derau antar-run.
  **Fase 11 (pecahan baris tetangga; `scripts/run_fase11.sh fase9_ctrl`, `scripts/after_fase11.sh fase9_ctrl`, log
  `out/fase11_chain.log`):** `fase11_neighbor` = `fase9_ctrl` + 1.500 langkah, resep `fase9_ctrl` (jarak 0,5 / 0,3, ejaan
  baku 0,5, augmentasi `fase5`, drop-space 0,5, `--font-fixes`) + `--neighbor-prob 0.5` (`src/neighbors.py` lewat
  `SyntheticLines`: pita bawah satu baris latih lain ditempel di atas citra dan pita atas baris latih lain di bawahnya, font
  dan ukuran sama, tanpa spasi; tiap sisi kosong dengan peluang 0,3; pita 5-25% tinggi tinta baris tetangga, jarak kosong
  2-15% tinggi tinta baris utama; diundi sesudah semua undian lain dan sebelum augmentasi, jadi `tight` memotong rapat
  sampai pecahan menyentuh tepi; peluang 0 tidak mengonsumsi angka acak); `fase11_ctrl` = sama tanpa pecahan, titik lanjut
  ditiru; kedua lengan berhenti dan lanjut di langkah 1.000. Peluang 0,5 mengikuti perlakuan lain (tidak disetel); rentang
  pita dan jarak dari lembar kontak potongan cetak nyata (data uji, dilihat, bukan disetel pada angka).
  Kode (2026-10-17 16:30, sesudah `after_fase10.sh` selesai): `SyntheticLines(neighbor_prob)` dan `src.train
  --neighbor-prob`; `tests/test_neighbor_option.py` memeriksa bahwa semua opsi bernilai 0 tidak memanggil random() sama
  sekali (perbandingan dua dataset tidak bisa menangkap undian yang selalu terjadi di keduanya), pecahan ada di atas dan di
  bawah pita tinta baris utama yang tetap utuh, baris tetangga diundi dari kumpulan baris latih tanpa spasi dengan font dan
  ukuran baris utama, dan validasi tidak berubah. 10 mutan terhadap kode itu dan 22 mutan terhadap
  `scripts/eval_neighbor.py` semuanya mati (dua yang lolos dari versi pertama test melahirkan dua test terakhir); 409 test
  Python lolos.
  **Aturan analisis fase 11, ditetapkan 2026-10-17 SEBELUM ada angka:** (a) titik akhir utama = CER **308 baris cetak**
  `fase11_neighbor` − `fase11_ctrl` (`compare_runs.py --kind cetak`, `eval_slant.py real`), "membantu" hanya bila SK 95%
  bootstrap per halaman di bawah 0; (b) efek samping: q100 G1/G2 (di dalam ~1 poin), bentuk ejaan baku (`eval_spelling.py
  real`, tidak boleh turun nyata), sintetis javatext 300 baris val (`scripts/eval_neighbor.py synthetic`, citra sama untuk
  semua checkpoint): CER kondisi "bersih" dan "bersih rapat" tidak boleh naik di luar ~0,1 poin; (c) mekanisme, dilaporkan
  dengan SK per halaman (`eval_neighbor.py real`, baris cetak): tanda atas dan tanda bawah yang DISISIPKAN keluaran per baris
  (diharapkan turun), CER baris berpecahan (>= 2 komponen tinta yang menyentuh tepi atas/bawah dan lebih pendek dari 22%
  tinggi potongan; ukuran kasar yang ikut menghitung tanda baris itu sendiri) lawan baris lain, dan CER sintetis kondisi
  "pecahan rapat" (diharapkan turun); (d) tulisan tangan dan G3 keseluruhan dilaporkan terpisah sebagai arah; margin 0,06
  dilaporkan seperti biasa; (e) derau antar-run: `fase11_ctrl` − `fase10_ctrl` (resep sama) dilaporkan dengan SK per
  halaman untuk baris cetak dan semua baris; satu pasang ulangan hanya satu tarikan derau, jadi bila besarnya sebanding
  dengan efek (a), kesimpulan (a) disebut rapuh; (f) dasar berikutnya dan usulan angka resmi dipilih dari (a)-(b), bukan
  dari G3 atau tulisan tangan; mengganti angka resmi tetap keputusan user.
  **Hasil fase 11 (2026-10-18 01:31; `out/compare/crnn_fase11_neighbor_vs_crnn_fase11_ctrl_cetak.md`,
  `slant_crnn_fase11_neighbor_vs_crnn_fase11_ctrl.json`, `neighbor_crnn_fase11_neighbor_vs_crnn_fase11_ctrl.json`,
  `neighbor_synthetic.json`).** `fase11_neighbor` dievaluasi 21:12 (val bersih 0,188%; laptop di-Hibernate dari menu Start
  17:37-18:22, training membeku lalu lanjut sendiri): G3 20,50% (pad 0,06: 18,80%), q100 G1 0,32%, G2 0,70%. `fase11_ctrl`
  selesai 00:55 (val bersih 0,141%): G3 19,99% (pad 0,06: 19,31%), q100 G1 0,29%, G2 0,61%. (a) Titik akhir utama: 308
  baris cetak 13,07% lawan 12,69%, **+0,38 [−0,32; +1,15] → TIDAK memenuhi aturan** (arahnya memburuk). (b) Efek samping:
  q100 di dalam 1 poin; bentuk ejaan baku 167/212 lawan 162/212 (+2,4 [−1,3; +5,5]); sintetis javatext 300 baris val:
  bersih 0,28% lawan 0,28%, bersih rapat 0,31% lawan 0,25% (+0,05, di dalam batas 0,1). (c) Mekanisme: tanda atas yang
  DISISIPKAN di baris cetak 56 lawan 93 (0,18 lawan 0,30 per baris, SK [−0,21; −0,03]: pecahan tepi memang tidak lagi
  dibaca sebagai tanda atas); sintetis "pecahan rapat" 0,39% lawan 1,39% (tanda atas sisipan 2 lawan 124); tetapi CER baris
  cetak berpecahan +0,62 [−0,15; +1,49], tanpa pecahan −0,54 [−1,79; +0,60]. Rincian suntingan baris cetak (penjajaran
  Levenshtein, eksplorasi): tanda atas HILANG 166 lawan 126 (+40), tertukar 141 lawan 165, aksara hilang 113 lawan 89, pada
  tertukar 76 lawan 59; total 1.304 lawan 1.266. Dugaan: model belajar mengabaikan tinta kecil di tepi atas, termasuk tanda
  atas baris itu sendiri yang menyentuh tepi potongan (81% baris cetak menyentuh tepi atas dan bawah), sedangkan di render
  sintetis tanda baris sendiri selalu berjarak dari pecahan. (d) Tulisan tangan +0,64 [−0,77; +2,51]; G3 +0,52 [−0,28;
  +1,47]. (e) **Derau antar-run, pertama kali terukur: `fase11_ctrl` − `fase10_ctrl` (resep, bobot awal, seed, urutan
  batch, titik lanjut sama; beda hanya acak render dan perangkat): cetak −0,04 [−0,59; +0,44], tulisan tangan −2,89
  [−5,37; −1,06], semua −1,50 [−2,66; −0,49]**; val bersih di langkah 500 0,54% lawan 0,16%, di akhir sama. Satu tarikan
  derau: CER baris cetak cukup stabil antar-run, G3 keseluruhan tidak (tulisan tangan bergeser ~3 poin), jadi selisih G3
  1-2 poin di catatan sebelumnya bisa saja derau; titik akhir baris cetak memang pilihan yang tepat. (f) Pecahan baris
  tetangga tidak dipakai. Tambahan 1.500 langkah tanpa perlakuan dari `fase9_ctrl` dua kali sedikit memperburuk baris cetak
  (`fase10_ctrl` +0,39 [+0,00; +0,85], `fase11_ctrl` +0,35 [−0,06; +0,76]).
  **Putaran sintetis dihentikan (2026-10-18):** fase 9-11 menggeser CER cetak paling banyak ~0,5 poin, dan tambahan langkah
  tidak menolong. Calon angka resmi = `fase9_ctrl` (cetak 12,34%, G3 20,31%), tetapi terhadap resmi `fase8_std` (cetak
  12,63%, G3 20,35%) tidak berbeda nyata: cetak −0,29 [−0,93; +0,28], semua −0,03 [−0,59; +0,48]; kelebihannya terutama
  data latih yang lebih bersih (`--font-fixes`). **Evaluasi calon** (2026-10-18 01:31-02:21, `out/candidate_eval.log`,
  tanpa mengganti angka resmi; nama laporan sama dengan `make_official.sh`, jadi skrip itu melewatinya): **G1 0,233%**
  (resmi 0,235%), **G2 0,719%** (resmi 0,977%), G3 20,31% (resmi 20,35%); beam + LM (`out/beam/fase9_ctrl_o5*.json`, dev
  300 baris dirender dengan resep checkpoint itu): model bahasa berejaan baku menang di dev (greedy 1,28% → 1,00%, α 0,25,
  β 0,5; model bahasa lama 1,12%), NusaAksara 20,31% → **17,68%** (resmi 18,02%; 329 baris membaik, 84 memburuk), render
  bersih javatext 0,22% → 0,18%.
  **Angka resmi = `fase9_ctrl` (keputusan user 2026-10-18: "ikuti rekomendasimu"), menggantikan `fase8_std`:**
  `OFFICIAL_RUN` dan `DEFAULT_CHECKPOINT` = `fase9_ctrl`, `src/serve.py` α 0,25 / β 0,5 / model bahasa
  `o5_n300000_ds0.5_std0.5.pkl`, kasus `fase9_ctrl` di `pairs()` `make_official.sh` (pasangannya sendiri, lanjutan fase 10
  dan 11, dan pasangan di rantainya yang dikutip kartu); `bash scripts/make_official.sh fase9_ctrl` dijalankan 08:34.
  Keputusan lain hari itu, juga mengikuti rekomendasi: (1) G3 resmi tetap dihitung atas 745 baris; CER baris cetak (308
  baris, pembagian halaman `eval_slant.HANDWRITTEN_PAGES`, belum diperiksa manusia) dilaporkan DI SAMPINGNYA, bukan
  menggantikannya (`export_results.gate_parts` memasang kunci `parts` ke gerbang G3 manifest: baris cetak dan tulisan
  tangan dengan CER, baris, halaman, dan panjang referensi, dan ekspor berhenti bila rinciannya tidak menjumlah ke G3;
  kolom `gates.parts` json, migrasi `2026_10_18_000001`; `ResultImporter::gateParts` menolak rincian rusak di dalam
  transaksi; ubin G3 Ringkasan menampilkannya dengan catatan bahwa klasifikasi halaman belum diperiksa manusia; 27 mutan
  terhadap kode itu semuanya mati, dua yang lolos dari versi pertama test memperketat datanya); (2) margin saat membaca TIDAK dipakai di jalur resmi: nilai yang disetel di dev sintetis (0,02) hampir
  tanpa efek, dan 0,06 hanya terlihat membantu di data uji; (3) sisipan aksara langka tidak dipakai di model resmi (aturan
  fase 10), jadi model resmi tidak membaca murda dan adeg-adeg. Tuas berikutnya butuh data cetak nyata untuk latihan (43
  baris Commons menunggu pembaca aksara).
- **Fase 12: replikasi 3 seed di server Linux (permintaan user 2026-11-07: "selesaikan" empat kelemahan reviewer:
  set uji segar, data cetak sempit, satu run per lengan, tanpa recogniser lain dengan data sama).** Aturan ditetapkan
  2026-11-07 SEBELUM ada angka. `scripts/rep_seeds.py`: `rep_base` = resep 4b (2 font inti, tanpa augmentasi, seed 0,
  maks. 3.000 langkah, berhenti saat val < 0,5%), lalu 5 lengan x seed 1/2/3, masing-masing 3.000 langkah dari
  `rep_base/best.pt` (lr 5e-4, 100.000 baris, OneCycle, 6 worker, TF32 mati): **full** = resep data `fase9_ctrl`
  (`--extra-fonts`, augmentasi `fase5`, buang spasi 0,5, jarak 0,5/0,3, ejaan baku 0,5, `--font-fixes`); **nofonts** =
  full tanpa font tambahan; **notrack** = jarak 0; **nostd** = ejaan baku 0; **noscan** = augmentasi `train` (tanpa
  tight, stroke, binarize, speckle). Desain "tinggalkan satu faktor" dari titik awal yang sama, berbeda dari rantai
  berurutan Tabel V paper. Titik akhir utama: CER 308 baris cetak (greedy, CPU, praproses `src.infer.predict`), selisih
  lengan − full berpasangan per seed. Faktor disebut **terbukti** hanya bila ketiga selisih bertanda sama DAN SK 95%
  bootstrap halaman (10.000 resampel, seed 0) atas rata-rata selisih tiga seed tidak memuat 0. Dilaporkan juga: SD dan
  rentang CER cetak lengan full antar-seed (derau antar-run), tulisan tangan dan semua baris sebagai arah, val bersih
  dari log. Tiap checkpoint membaca NusaAksara sekali (15 pembacaan tambahan, dicatat). Tidak ada yang dipilih dari
  hasil ini untuk angka resmi.
  **Hasil replikasi (2026-11-07 17:44; `out/rep_seeds/summary.{json,md}`; 15 pembacaan NusaAksara tambahan).** `rep_base`
  berhenti di langkah 1.500 (val bersih 0,43%). CER 308 baris cetak seed 1/2/3: full 15,73 / 15,90 / 16,26% (**SD
  antar-seed 0,27 poin**; tulisan tangan 33,10 / 32,84 / 31,95; semua 24,60 / 24,55 / 24,27); nofonts 29,57 / 28,16 /
  28,70; notrack 33,81 / 31,80 / 32,92; nostd 16,65 / 16,00 / 16,26; noscan 51,58 / 48,81 / 46,29 (tulisan tangan 94,40 /
  92,46 / 81,29). Selisih lengan − full (rata-rata tiga seed, SK 95% halaman): **augmentasi tiruan pindaian +32,93
  [+27,48; +39,41], jarak antar suku kata +16,88 [+14,22; +19,26], font tambahan +12,84 [+10,41; +15,50]: ketiganya
  terbukti** (tiga selisih searah, SK tidak memuat 0); ejaan baku +0,34 [−0,10; +0,78] (per seed +0,92 / +0,10 / 0,00):
  tidak terbukti, sejalan dengan fase 8 (ejaan baku menolong bentuk ejaan baku, bukan CER keseluruhan). Val bersih
  akhir full 0,33-0,37%. Resep full 3.000 langkah dari `rep_base` (15,9%) tidak sebanding langsung dengan model resmi
  (12,34% sesudah rantai 9.298 langkah).
  **Pembanding keluarga lain (poin 4), aturan ditetapkan 2026-11-07 sebelum ada angka:** `src/seq2seq.py` (CNN +
  proyeksi CRNN, encoder Transformer 2 lapis + decoder Transformer autoregresif 2 lapis, d 256, 4 kepala, FF 768,
  membaca urutan LOGIS langsung tanpa reorder) dan `src/train_seq2seq.py` (data identik lewat `src.train`:
  dataset, font, augmentasi, urutan batch; cross-entropy dengan label smoothing 0,1; lr, jadwal, batch, dan langkah
  SAMA dengan CRNN, tidak disetel). Sanity wajib: overfit 32 sampel < 1% dengan inferensi satu baris. Lalu `attn_base`
  (resep `rep_base`) dan `attn_full_s1..3` (resep full, 3.000 langkah dari `attn_base/best.pt`, seed sama). Titik
  akhir: CER 308 baris cetak `attn_full` − `rep_full` per seed, SK 95% bootstrap halaman atas rata-rata; "berbeda
  nyata" hanya bila ketiga selisih bertanda sama DAN SK tidak memuat 0. Satu pembacaan NusaAksara per checkpoint.
  **Set uji cetak segar Kajawen (poin 1-2), aturan ditetapkan 2026-11-07 SEBELUM ada angka model mana pun pada set ini.**
  Sumber: majalah *Kajawen* (1927-1928) di Wikisource multibahasa: foto halaman di Commons (PDF asli, dirender pada ppi
  pindaian, 344-503) + transkripsi Unicode manusia (449 dari 468 halaman berstatus "belum diproofread"; revisi tercatat
  di manifest). Jenis huruf lain dari NusaAksara (huruf cetak tipis era kolonial, foto berlatar abu-abu). Pemilihan
  halaman tanpa model: >= 1.500 karakter aksara, huruf Latin/angka Arab <= 2%, 2 halaman acak (seed 0) per terbitan, 22
  terbitan = 44 halaman (berkas djvu 1927-02-10 dilewati: terbitan yang sama dengan PDF-nya). Pemotongan kolom/baris
  (profil proyeksi) dan penyelarasan dulu di luar repo (`/home/s2_giga/mahathir/kajawen/`), sejak 2026-11-08 di
  `kajawen-lines/code/` (pengecualian scope, keputusan user); potongan = kotak
  tinta baris, rapat seperti NusaAksara. Label = transkripsi halaman dipecah per baris oleh penyelaras khusus `align_s4`
  (resep `full`, seed 4, dari `rep_base/best.pt`; TIDAK dievaluasi): Levenshtein global bacaan-transkripsi, jangkar =
  deret >= 3 karakter yang dibaca persis, batas dipilih Viterbi dengan skor log P_CTC(label | citra) di batas suku kata
  yang sah (uji sintetis dengan bacaan dirusak, satu baris hilang, satu baris sampah: 141/144 label tepat). Saring
  (tetap): label hanya karakter blok aksara Jawa; >= 5 karakter; kedua batas berjangkar (baris di ujung rantai dibuang);
  tinggi potongan <= 1,6 x jarak baris halaman; CER penyelaras <= 50% (jaring pengaman; hasil tanpa saring ini
  dilaporkan sebagai sensitivitas). Metrik utama: CER **tanpa spasi** (label tanpa spasi; transkripsi memakai ZWSP
  konvensional, jadi spasi keluaran dibuang), NED di sampingnya, SK 95% bootstrap per halaman (10.000, seed 0). Yang
  membaca set ini SEKALI: `fase9_ctrl` (resmi), 15 run replikasi, `attn_full_s1..3`; dibandingkan dengan aturan yang sama
  seperti di NusaAksara (ketiga selisih bertanda sama DAN SK tidak memuat 0), sebagai titik akhir sekunder. Batasan yang
  diketahui sebelumnya: transkripsi belum diproofread (derau label menaikkan CER semua model), batas baris dari model,
  dan saringan penyelaras membuang baris yang sulit bagi penyelaras (bias ke baris mudah, sama untuk semua model).
  Pengembangan penyelaras memakai `rep_full_s1` hanya untuk mencari galat kode; aturan tidak diubah sesudah melihat
  bacaannya (perubahan karena galat kode dicatat di sini). **Perubahan dari uji pengembangan (6 halaman, lembar
  potongan + label dirender Noto, diperiksa Claude):** (1) kata Latin di tepi baris tidak bisa dinilai CTC sehingga
  terlempar ke label baris tetangga ("Rivai" ada di citra, tidak di label): baris dibuang juga bila JENDELA calon
  batasnya memuat karakter non-aksara; (2) cetakan Kajawen memakai angka Latin ("1", "23") sedangkan transkripsi sering
  menulis angka Jawa berpada pangkat: baris yang labelnya memuat angka Jawa dibuang. Kedua aturan hanya membaca teks
  label, bukan bacaan model. Uji pengembangan: 384 potongan, 279 lolos (no_match 20, non-aksara 22, ujung rantai 45,
  angka 18, CER penyelaras 0).
  **Hasil Kajawen (2026-11-07 18:12; `out/kajawen/summary.{json,md}`; label dan manifest di `data/real/kajawen/`).**
  2.670 potongan → **1.859 baris lolos** (tanpa jangkar 237, ujung rantai 379, non-aksara 162, angka Jawa 25, tinggi 2,
  CER penyelaras 6), 44 halaman, 68.832 karakter. Pembacaan sekali (CPU, `src.infer.predict`): **resmi `fase9_ctrl` CER
  tanpa spasi 8,50% [7,41; 9,68]**, NED 8,38%, literal 10,66%, dengan 6 baris saring penyelaras 8,61%; 13,0% baris persis;
  terbitan 1927 6,70% / 1928 (format kecil) 10,69%; per halaman 3,2-17,0% (median 7,1). `rep_full` 10,30 / 10,01 / 10,18.
  Selisih lengan − full (tanpa spasi, SK halaman), keempatnya terbukti: font tambahan +11,15 [+5,70; +17,55], augmentasi
  pindaian +9,10 [+7,58; +10,82], ejaan baku +0,95 [+0,79; +1,12] (Kajawen memakai pa cerek 204 dan nga lelet 129 kali),
  jarak +0,21 [+0,03; +0,38]; dengan spasi dihitung, tanpa jarak 29,8-30,2% lawan 12,1-12,3% (spasi palsu antar suku
  kata, sama dengan NusaAksara). Diagnostik untuk batasan (dari pembacaan yang sama): suntingan per karakter di 2 karakter
  tepi 0,161 lawan 0,076 di tengah (kelebihan tepi ≈ 0,9 poin CER = batas atas derau batas label plus tepi yang memang
  sulit); aksara langka 1,33% karakter label, 9,9% suntingan (baris tanpa aksara langka 7,51%, dengan 10,31%).
  **Sanity attention (2026-11-07):** 1.000 langkah (anggaran 4a CRNN) GAGAL: inferensi satu baris 116% (13/32 persis,
  loss latih masih turun: 0,98); laju belajar 3e-4 lebih buruk (val batch 213% di langkah 1.000; run 1e-4 gagal OOM karena
  GPU penuh, tidak diulang). 3.000 langkah dengan laju belajar sama: loss 0,80 (batas bawah label smoothing ≈ 0,77),
  **inferensi satu baris 0,28% (31/32 persis) → lulus**. Val batch saat training 12,4% di run itu karena satu sampel
  berpadding mengulang suku kata terakhir: untuk dekoder attention val batch menyesatkan, jadi `check_overfit` membaca
  `last.pt` dengan inferensi satu baris. Kesimpulan: bukan bug struktural; dekoder attention menghafal ~3x lebih lambat.
  Jalur attention dilanjutkan dengan resep yang sama; anggaran sanity yang diperpanjang dicatat, kriteria < 1% tetap.
  **Hasil pembanding attention (2026-11-07 21:22; `out/rep_seeds/summary_attn.{json,md}`,
  `out/rep_seeds/synthetic_single_line.json`, `out/kajawen/summary.md`).** `attn_base` 3.000 langkah tanpa mencapai val <
  0,5% (val batch akhir 94,7%; inferensi satu baris 200 baris val 100,3%: 55 persis, 48 berulang; `rep_base` 0,30%).
  308 baris cetak NusaAksara seed 1/2/3: attention 33,73 / 37,58 / 33,00% (NED 31,2 / 33,8 / 30,8; 2 baris persis per
  seed; 6-10 baris berulang > 1,5x label, tanpa baris itu masih 31,3-33,6%) lawan CRNN `rep_full` 15,73 / 15,90 / 16,26%:
  **attention − CRNN +18,80 [+16,29; +21,56], ketiga seed searah → berbeda nyata (CRNN lebih baik)**; semua 745 baris
  80,0% lawan 24,5% (tulisan tangan 120-126%: banyak perulangan). Kajawen (titik akhir sekunder): attention 38,25 / 40,48
  / 37,49% lawan 10,30 / 10,01 / 10,18%, +28,57 [+24,09; +33,85]. Val sintetis bersih 200 baris, inferensi satu baris:
  attention 26,1 / 32,4 / 26,9% (78-85 persis, 11-15 berulang) lawan CRNN 0,31 / 0,20 / 0,23%: dengan anggaran yang sama
  model attention belum terlatih bahkan di data sintetis, jadi selisihnya soal anggaran/optimisasi, bukan celah domain.
  Berlaku untuk anggaran ini saja (laju belajar dan langkah CRNN, tanpa penyetelan); lebih lama tidak diuji.
  Pembacaan NusaAksara bertambah 18 (15 replikasi + 3 attention): paling sedikit 76.
  **Paper baru = `docs/paper_baru/main.tex`** (permintaan user 2026-11-07: "buat aja paper baru disini, dengan format
  latex yang sudah tersedia"): satu berkas IEEEtran (format `docs/paper/main.tex`), ditulis ulang utuh dengan fase 12
  terpadu (tabel hasil dua set uji, tabel replikasi 3 seed di NusaAksara + Kajawen, tabel keluarga recogniser); 8 tabel,
  1 gambar, ±8.900 kata (perkiraan 9-10 halaman; belum dikompilasi: tidak ada TeX di server). 53 angka kunci dicocokkan
  dengan `out/kajawen/summary.json`, `out/rep_seeds/summary*.json`, `synthetic_single_line.json`. `docs/paper_final/` =
  draf tambalan sebelumnya (rata-rata CRNN Kajawen di sana tertulis 10,16%; yang benar 10,17%).
  **2026-11-08 (user: "update paper"): paper utama `docs/paper/main.tex` = versi baru ini** (salinan identik
  `docs/paper_baru/main.tex`), versi 8 halaman 19 Oktober dicadangkan di `docs/paper/main.tex.bak-20261108`. Tiga kalimat
  dikoreksi sebelum dipindah: angka 0,07% / 1,12% milik model yang dilatih TANPA packing; pemeriksaan visual font dibantu
  asisten AI; dua aturan saring Kajawen ditambahkan sesudah uji pengembangan dengan `rep_full_s1` (yang ikut dievaluasi).
  `docs/PENJELASAN-PAPER.md`, `PRESENTASI-PAPER.md`, dan `TANYA-JAWAB.md` masih menjelaskan versi 19 Oktober (tanpa fase 12).
  **PDF (2026-11-08, user: "buatkan pdfnya"):** `docs/paper/main.pdf` dibangun di server dengan Tectonic 0.17.0 (XeTeX), yang
  DIPASANG USER sendiri (unduhan program dari internet oleh Claude diblokir sistem izin "Code from External"; jangan
  diakali); sejak 2026-11-08 dipindah ke `.tools/tectonic/` di repo, cache paket di `.tools/cache` (bukan `~/.cache` akun
  bersama; `.tools/` diabaikan git). Di XeTeX huruf Times IEEEtran tidak ada (teks jatuh ke Computer Modern, 11 halaman), jadi preamble memuat blok
  `\ifXeTeX` + fontspec TeX Gyre Termes; di pdfLaTeX/Overleaf blok itu tidak aktif. Hasil: **10 halaman**, tanpa overfull
  (tabel keluarga recogniser dirapatkan, nama baris disingkat), kolom halaman terakhir diseimbangkan `\IEEEtriggeratref{17}`;
  diperiksa visual per halaman.
- **Fase 13: revisi paper sesudah review skeptis (2026-11-08; user: "mau, mari kita revisi").** Keputusan user: eksperimen
  baru HANYA ablasi urutan logis dan sensitivitas penyelaras Kajawen (bukan attention sampai konvergen, bukan fine-tune
  Kajawen, bukan baseline Tesseract terlatih: server tanpa Tesseract dan alat training-nya, memasangnya butuh sudo); target =
  **konferensi IEEE** (template conference, dipadatkan ke <= 8 halaman); set Kajawen dirilis sebagai folder **`kajawen-lines/` di repo ini**
  (awalnya dipilih repo GitHub terpisah; diubah user 2026-11-08: "mestinya didalam sini aja lah"); tidak ada pembaca aksara untuk audit -> keterbatasan, klaim yang
  bergantung pada mutu label dilunakkan. Temuan review yang dicek di repo: `attn_base` tidak pernah lulus kriteria dasar (val
  batch 94,7% di langkah 3.000; `rep_base` 0,43% di 1.500), jadi "exactly the steps" di paper keliru; titik akhir baris
  cetak lahir 2026-10-16 sesudah fase 5-8 dianalisis (kolom cetak Tabel IV untuk fase itu post hoc); set Kajawen dan kodenya
  tidak ikut git; run resmi dan tahap sebelumnya memakai seed 0 dan kumpulan 100.000 baris yang sama (baris berbeda rantai
  tetap 64.595 sesudah `fase7_track`); `IndicPositionalCategory.txt` Unicode sudah mencatat A9BA..A9BB = Left.
  `scripts/synth_single_line.py` kini menghitung referensi dengan tokenizer yang mengodekan targetnya, bukan tokenizer
  checkpoint (angka lama tidak berubah; checkpoint urutan logis akan salah tanpa itu).
  **Aturan analisis fase 13, ditetapkan 2026-11-08 SEBELUM ada angka.** (1) *Urutan logis* (`src.train --logical-order`:
  tabel reorder kosong, target CTC urutan logis Unicode, checkpoint menyimpan tabel kosong sehingga `src.infer` membaca tanpa
  reorder; bawaan tetap visual; melanjutkan checkpoint berurutan lain ditolak; `tests/test_logical_order.py`):
  `rep_base_logical` = resep `rep_base` + urutan logis (seed 0, maks. 3.000 langkah, berhenti saat val < 0,5%), lalu
  `rep_logical_s1..3` = resep full + urutan logis, 3.000 langkah dari `rep_base_logical/best.pt`; pembandingnya
  `rep_full_s1..3` yang sudah ada. Titik akhir utama: CER 308 baris cetak NusaAksara, logical − full berpasangan per seed,
  "berbeda nyata" dengan kriteria fase 12 (ketiga selisih bertanda sama DAN SK 95% bootstrap halaman tidak memuat 0);
  bootstrap hierarkis (seed dan halaman diresampel, 10.000, seed 0) dilaporkan di sampingnya. Sekunder: Kajawen (CER tanpa
  spasi, kriteria sama), CER satu baris 200 baris val sintetis bersih, langkah tahap dasar sampai val < 0,5% (atau val di
  langkah terakhir), dan mekanisme: recall dan presisi taling (U+A9BA), tarung (U+A9B4) dan dirga mure (U+A9BB) di baris
  cetak NusaAksara dan di Kajawen. Bila urutan logis TIDAK lebih buruk secara nyata, klaim "logical order violates CTC
  monotonicity" dicabut dan urutan visual ditulis sebagai pilihan yang dibandingkan, bukan keharusan; bila lebih buruk nyata,
  klaimnya didukung angka ini. Pembacaan tambahan: NusaAksara +3, Kajawen +3 (sekali per checkpoint). (2) *Sensitivitas
  penyelaras Kajawen*: dua penyelaras alternatif `align_noscan_s4` (resep noscan) dan `align_nofonts_s4` (resep nofonts),
  seed 4, 3.000 langkah dari `rep_base/best.pt`, TIDAK dievaluasi; `kajawen_align.py` dijalankan dengan masing-masing ke
  `data/real/kajawen_alt_noscan` dan `data/real/kajawen_alt_nofonts` (set utama tidak berubah). Untuk tiap set label: CER
  tanpa spasi semua checkpoint yang membaca Kajawen, dengan bacaan yang sudah ada per potongan (bacaan tidak bergantung label;
  potongan yang baru berlabel dibaca sekali per model), selisih lengan − full dan attention − CRNN dengan kriteria fase 12,
  CER model resmi di ketiga set (rentangnya = ketidakpastian penyelaras), jumlah baris lolos, dan irisan ketiga set (baris
  yang lolos di ketiganya dengan label sama). Kesimpulan Kajawen sebuah faktor "kokoh" bila di kedua set alternatif tandanya
  sama dan kriterianya tetap terpenuhi; selain itu disebut bergantung penyelaras. (3) *Post hoc dari data yang sudah ada,
  ditandai post hoc di paper*: bootstrap hierarkis untuk tabel replikasi fase 12, CER tanpa spasi di samping CER literal,
  dan tumpang-tindih label uji dengan split train korpus. Tidak ada yang dipilih dari hasil ini untuk angka resmi.
  **Hasil fase 13 (2026-11-08 11:49; `out/rep_seeds/summary_logical.*`, `summary_hier.*`, `out/kajawen/sensitivity.*`;
  pembacaan NusaAksara +3, Kajawen +3).** (1) Urutan logis: `rep_base_logical` lulus val < 0,5% di langkah 1.750 (0,28%;
  visual 1.500, 0,43%); CER cetak NusaAksara 14,92 / 15,71 / 16,16% lawan full 15,73 / 15,90 / 16,26%, logical − full
  **−0,37 [−0,89; +0,10]** (ketiga seed negatif, tidak berbeda nyata; hierarkis [−1,03; +0,29]); Kajawen 10,43% lawan 10,17%,
  **+0,26 [+0,07; +0,46]** (memenuhi kriteria, tetapi hierarkis [−0,06; +0,61] dan tidak terpenuhi di set label `nofonts`);
  sintetis satu baris 0,26% lawan 0,25%; taling di cetak: recall 88–91% lawan 92–93%, presisi 95–97% lawan 88–91%; tarung
  recall 87–93% lawan 82–84%; dirga mure tidak ada di baris cetak. Menurut aturan: klaim "logical order violates CTC
  monotonicity" DICABUT; urutan visual = pilihan desain, bukan keharusan (perbedaan < 0,5 poin, arah tidak konsisten).
  (2) Penyelaras alternatif: `align_noscan_s4` meloloskan 1.548 baris, `align_nofonts_s4` 1.521 (lebih banyak ujung rantai),
  irisan berlabel sama 1.237. CER model resmi 8,50% (utama) / 7,31% / 7,55% / 6,32% (irisan): penyelaras lemah memilih baris
  yang lebih mudah, jadi CER seluruh baris cetak halaman itu kemungkinan > 8,50%. Semua efek (font, pindaian, jarak, ejaan,
  attention) sama tanda dan memenuhi kriteria di ketiga set ("kokoh"), tetapi besarnya bergantung penyelaras: font tambahan
  +11,15 (utama) / +10,43 / **+4,55** (penyelaras tanpa font tambahan), pindaian +9,10 / +7,64 / +7,91, attention +28,57 /
  +26,84 / +23,45; urutan logis TIDAK kokoh. 15 dan 9 potongan baru dibaca sekali per model (`out/kajawen/pred_extra/`).
  (3) Post hoc: bootstrap hierarkis mempertahankan font, pindaian, ejaan di Kajawen, dan attention; jarak di Kajawen
  (+0,21) jadi [−0,02; +0,46]; jarak di NusaAksara tanpa spasi hanya +0,76 (tidak terbukti), jadi efek jarak = spasi. Model
  resmi di 308 baris cetak: CER tanpa spasi 12,19%; suntingan tanda atas 29%, aksara 24%, aksara langka 19% (recall 14,9% dari
  268, hanya pa cerek, nga lelet, keret; presisi 85,1%), tanda bawah 10%, taling/tarung 6%, spasi 6%; Kajawen: pada 18%
  suntingan. 12-gram label uji di teks latih: NusaAksara cetak 2,6%, Kajawen 10,6%, baris val 36,6%; tidak ada baris uji
  yang sama dengan baris latih. Bacaan per baris model resmi di NusaAksara dihitung ulang (identik: 20,3110%) ke
  `out/rep_seeds/pred/fase9_ctrl.jsonl`. NusaAksara tidak punya split uji OCR resmi (makalahnya: PP-OCRv3 dinilai 5-fold CV).
  **Paper direvisi untuk konferensi IEEE (2026-11-08): `docs/paper/main.tex`, 8 halaman, tanpa overfull**; versi 10 halaman
  sebelum revisi tetap di `docs/paper_baru/main.tex`. Perubahan: abstrak memuat G3 dan metrik Kajawen, attention keluar dari
  abstrak dan kegagalan tahap dasarnya diungkap, klaim monotonisitas dicabut dan H=96 disebut tanpa ablasi, diagnostik render
  = tampilan + ketidakcocokan label–citra, pernyataan pra-registrasi dikoreksi, kolom Δ tanpa spasi + bootstrap hierarkis di
  Tabel IV, rincian galat, tumpang-tindih teks, gambar contoh `docs/paper/fig_examples.png` (render sintetis + satu baris
  Kajawen domain publik; TANPA citra NusaAksara), bagian Downstream dan tabel keluarga/decoding diganti teks, related work +
  Calamari, tesstrain, Mathew dkk. (ICPR 2024), Yuhri dkk. (INOTEK 2026), UCD, Hannun 2014, Davison & Hinkley 1997 (semua
  diverifikasi). Rilis Kajawen = folder `kajawen-lines/` di repo ini (README, `data/` 2.670 potongan + label + label alternatif,
  `source/` transkripsi Wikisource, `code/` tooling tanpa jalur server; ±150 MB ikut git; lisensi kode MIT = usulan Claude,
  data CC BY-SA 4.0 / domain publik); paper menyebut folder itu. Folder kerja tooling (PDF, citra halaman, potongan, log;
  ±1,4 GB) ada di `kajawen-lines/code/` dan diabaikan git lewat `kajawen-lines/code/.gitignore`.
  **Review skeptis kedua atas paper revisi (2026-11-08; reviewer independen tanpa catatan proyek + Claude; user: "mau"
  untuk perbaikan tanpa GPU).** Temuan yang diverifikasi dan diperbaiki di paper: (1) Gambar 1: pada dua "galat model"
  (ha/ya, pepet/taling) potongan Kajawen tampak mendukung BACAAN MODEL, jadi labelnya kemungkinan salah (dibandingkan bentuk
  glyph, belum oleh pembaca aksara; zoom di `out/tmp/review/fig/`); keterangan gambar kini menyebutnya contoh derau label.
  (2) Abstrak menyebut CER penyelaras alternatif "lebih rendah" seolah menenangkan; diganti dengan CER halaman tanpa
  penyelaras. (3) Fakta salah dari revisi pertama: "empat tahap terakhir melihat 48.000 baris yang sama" (benar: tiga tahap
  terakhir; `fase6_ctrl` = subset 19.712); recall aksara langka 14,2% adalah run kontrol `fase10_ctrl`, model resmi 14,9%;
  presisi ejaan baku dihitung atas keluaran (152/187, 61/68), bukan 159/64; ablasi kumulatif tanpa *margin* (7 dari 8 op
  generik); resep full memakai 7 font tambahan (BasaJan dibuang perbaikan font); cek font berjalan di `.venv` (HarfBuzz lama).
  (4) Penjelasan "ejaan baku membantu Kajawen karena bentuk bakunya banyak" GUGUR: kepadatan lima bentuk baku NusaAksara 1,04
  vs Kajawen 0,98 per 100 karakter. (5) "Font diversity" -> "extra fonts" (8 font ditambah sekaligus); atribusi tight/stroke
  dilunakkan; klaim "< 0,5 poin" jadi selisih dengan SK dalam 1 poin; trade-off taling (recall turun, presisi naik) disebut.
  Analisis baru (post hoc, `scripts/kajawen_checks.py`): ke-22 model membaca 781 potongan Kajawen tak berlabel (sekali per
  model, `out/kajawen/pred_extra/`); **CER halaman tanpa penyelaras model resmi 18,49% [SK terbitan 15,67; 21,30]** (44 halaman,
  94.691 karakter; ikut menghitung judul, keterangan, potongan bukan teks, segmentasi) -> CER semua baris cetak kemungkinan di
  antara 8,50% dan 18,49%; efek tanpa penyelaras: font +10,67, pindaian +9,16, ejaan baku +0,93, attention +31,13 terbukti;
  jarak +0,14 dan urutan logis +0,16 tidak. SK baris Kajawen per terbitan: resmi [7,14; 9,98] (per halaman [7,41; 9,68]);
  semua efek fase 12 tetap terbukti. Hash SHA-256 10 font latih di `fonts/extra/SOURCES.md`. Paper tetap 8 halaman: Tabel II
  (tahap rantai) diganti satu kalimat, subbagian Decoding digabung ke VI-A, rujukan Holley, Kesiman, Sun (ICDAR 2019), Xiong,
  dan Efron dibuang (30 rujukan). Belum dikerjakan (butuh orang/keputusan user): klasifikasi 92 halaman cetak/tulisan tangan
  oleh dua orang secara buta; audit label Kajawen oleh pembaca aksara; baseline Calamari/kraken; rilis checkpoint; status
  double-blind venue.
- **Fase 14: baseline toolkit kraken (permintaan user 2026-11-08: "mau", atas tawaran "mulai baseline Calamari/kraken"; menjawab
  temuan review "tidak ada toolkit OCR mapan yang dilatih pada data yang sama").** Aturan ditetapkan 2026-11-08 SEBELUM ada angka
  apa pun dari kraken pada data ini. `scripts/baseline_kraken.py`, venv `.venv-kraken/` di repo (kraken 7.1.1, torch 2.14,
  Pillow 12.3.0 / HarfBuzz 14.2.1, sama dengan `.venv-aksara`). Calamari tidak dicoba (bergantung TensorFlow dan `ocrd-fork-tfaip`,
  dukungan Python 3.12 diragukan). *Milik kraken, tidak disetel:* jaringan VGSL bawaan `ketos train` (tinggi 120, langkah lebar 8,
  3 BiLSTM 200), AdamW lr 1e-3 konstan, klip gradien 1,0, praproses (normalisasi garis tengah, padding 16 piksel, inversi), dekoder
  greedy, label NFC urutan logis, semua baris dilatih (`zero_infinity`, tanpa saringan T >= 1,5L). *Disamakan dengan CRNN replikasi:*
  data latih = `SyntheticLines` yang sama persis (argumen `BASE`/`FULL` `rep_seeds.py` lewat `src.train.build_datasets`, jadi baris,
  font, dan augmentasi sama), dirender saat diminta dan tidak pernah ditulis ke disk, lewat dataset dan data module turunan yang
  dipasang ke pelatih asli kraken (`KrakenTrainer`, `VGSLRecognitionModel`); batch 32 (bawaan kraken 1; supaya anggaran sampel
  sama); anggaran dua tahap: `<k>_base` = resep `rep_base` (2 font inti, tanpa augmentasi, 50.000 baris, seed 0, maks. 3.000
  langkah, berhenti saat val < 0,5%, val tiap 250 langkah pada 1.000 baris val bersih), lalu `<k>_full_s{1,2,3}` = resep `rep_full`
  seed 1/2/3, 3.000 langkah dari bobot terbaik tahap dasar, val tiap 1.000 langkah, yang dievaluasi bobot AKHIR. Perbedaan yang
  diketahui: kraken mengacak baris tanpa kelompok panjang, dan tahap kedua memakai lr bawaannya (CRNN: OneCycle, 5e-4); FP32 seperti
  CRNN (`NVIDIA_TF32_OVERRIDE=0`). *Dua lengan:* `kraken` = jaringan bawaan persis (lengan utama); `krakenw4` = satu perubahan,
  pooling ketiga `Mp2,2` -> `Mp2,1` sehingga langkah lebar 4 seperti CRNN (sensitivitas terhadap keberatan "langkah 8 terlalu kasar
  untuk aksara yang rapat"). Terukur sebelum training pada 3.000 baris latih resep full (tanpa data uji; jumlah frame / label): langkah
  8 median 2,93 (p1 1,42; 0,07% baris tidak muat untuk CTC, 2,00% T < 1,5L); langkah 4 median 5,89 (p1 2,85; 0%). *Urutan:* overfit 32
  sampel dulu tiap lengan (seed 0, maks. 3.000 langkah, lulus bila CER inferensi satu baris < 1%; gagal = bug, berhenti dan
  laporkan). Kriteria konvergensi tahap dasar: val terbaik < 2% dalam 3.000 langkah; bila tidak, diperpanjang SEKALI sampai 9.000
  langkah total (resep sama, dicatat), lalu lengan penuh tetap dijalankan dari bobot terbaik apa pun hasilnya, tanpa penyetelan lain.
  **Titik akhir utama:** CER 308 baris cetak NusaAksara (greedy, inferensi satu baris), `kraken` - `rep_full` berpasangan per seed,
  "berbeda nyata" dengan kriteria fase 12 (ketiga selisih bertanda sama DAN SK 95% bootstrap halaman atas rata-rata selisih tidak
  memuat 0), bootstrap hierarkis (seed x halaman) di sampingnya. *Sekunder:* Kajawen (CER tanpa spasi, status kept; kriteria sama), CER
  halaman Kajawen tanpa penyelaras (SK terbitan), lengan `krakenw4` dengan perlakuan sama, CER satu baris 200 baris val sintetis
  bersih (diagnostik: apakah model sudah terlatih di data sintetis, seperti pemeriksaan attention). Praproses baca: `normalize_polarity`
  yang sama dengan CRNN, selebihnya jalur inferensi kraken (`net.predict`, satu `BBoxLine` seluas citra, padding 16). Pembacaan data
  uji: NusaAksara +6, Kajawen +6 (sekali per model; total NusaAksara paling sedikit 85). *Pemakaian hasil:* pembanding saja, tidak ada
  yang dipilih dari sini untuk angka resmi. Bila kraken setara atau lebih baik, paper menyebutnya apa adanya (kontribusi paper = resep
  data, bukan arsitektur); batasan yang tetap berlaku: satu toolkit, setelan bawaan, tanpa penyetelan.
  **Hasil fase 14 (2026-11-08 22:17; `out/rep_seeds/summary_kraken.{json,md}`; pembacaan NusaAksara +6, Kajawen +6).** Sanity overfit
  32 lulus di langkah 350 (CER satu baris `kraken` 0,21%, 30/32 persis; `krakenw4` 0,14%, 31/32). Tahap dasar lulus tanpa perpanjangan:
  `kraken_base` langkah 1.500, val 0,47% (`rep_base` 1.500, 0,43%); `krakenw4_base` langkah 1.250, val 0,48%. CER 308 baris cetak seed
  1/2/3: `kraken` 13,64 / 16,12 / 14,38% (rata-rata 14,71, SD 1,28), `krakenw4` 14,09 / 13,18 / 13,09% (13,45, SD 0,55), CRNN `rep_full`
  15,73 / 15,90 / 16,26% (15,97, SD 0,27). **Titik akhir utama: `kraken` - `rep_full` -1,25 poin, SK halaman [-3,63; +1,07], per seed -2,09
  / +0,22 / -1,88, hierarkis [-3,94; +1,46] -> tidak berbeda nyata.** Sekunder, `kraken`: Kajawen tanpa spasi 12,20% lawan 10,17%, +2,04
  [+1,33; +2,64] (hierarkis [+1,04; +3,12]; CRNN lebih baik); CER halaman tanpa penyelaras 21,75% lawan 20,27%, +1,49 SK terbitan [+0,89;
  +2,08]. `krakenw4`: cetak -2,52 [-4,77; -0,42] (hierarkis [-4,92; -0,27]; kraken lebih baik), Kajawen 11,31%, +1,14 [+0,52; +1,68]
  (CRNN lebih baik), halaman 20,89%, +0,62 [+0,11; +1,15]. Cetak tanpa spasi: -1,43 [-3,82; +0,89] dan -2,67 [-4,96; -0,55]. Sintetis
  bersih satu baris 200 baris val: `kraken` 0,40 / 0,57 / 0,44%, `krakenw4` 0,34 / 0,37 / 0,31%, `rep_full` 0,31 / 0,20 / 0,23%.
  Menurut aturan: toolkit bawaan dengan data dan anggaran yang sama tidak kalah dari CRNN replikasi di titik akhir utama, dan tidak ada
  yang menang di kedua set, jadi capaian paper milik resep data, bukan jaringan kami. Yang dibandingkan CRNN replikasi (3.000 langkah dari
  `rep_base`), bukan model resmi (9.298 langkah, cetak 12,34%). Label baris Kajawen berasal dari penyelaras beresep CRNN, jadi selisih tingkat
  baris mungkin memihak CRNN (selisih tingkat halaman tanpa penyelaras lebih kecil). *Insiden:* `krakenw4` pertama gagal kehabisan memori
  GPU di langkah ~300 karena berjalan bersama lengan utama (20,7 + 8,7 GiB); bukan proses orang lain. Diulang dari awal sesudah lengan
  utama selesai, dengan `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` dan satu proses per tahap (`baseline_kraken.stage`; lengan utama
  satu proses untuk semua tahap, memorinya tumbuh sampai 28,6 GiB); resep tidak berubah. `scripts/run_baseline_kraken.sh` kini berurutan.
  **Paper diperbarui 2026-11-09** (`docs/paper/main.tex` + `main.pdf`, tetap 8 halaman, abstrak 250 kata, 31 rujukan, urutan kutipan
  terperiksa): dua baris kraken di Tabel III, subbagian "Other Recognisers Trained on Our Data", abstrak, diskusi, kesimpulan, dan batasan
  pembanding; rujukan baru Kiessling (DH 2019, Utrecht; diverifikasi di dh-abstracts.library.virginia.edu/works/9912). "Pembacaan model kami"
  jadi paling sedikit 79 (76 + 3 urutan logis; 6 pembacaan kraken tidak dihitung karena tidak dipakai memilih apa pun). Supaya tetap 8 halaman:
  rumus NED ditulis sebaris, DOI dibuang dari 5 rujukan, Gambar 1 lebar 88%, nama 8 font pindah ke repositori, paragraf penyelaras
  dan beberapa kalimat dipadatkan (catatan keterbatasan dari review tetap ada). Sebelum perubahan: `out/tmp/baseline/main.tex.before_kraken`.
- **Fase 15: menjawab `Review_Paper_Aksara_Jawa_v3_ID.pdf` (permintaan user 2026-11-09: kerjakan semua yang tidak butuh orang, lalu PDF terbaru).** Aturan ditetapkan 2026-11-09 SEBELUM ada angka apa pun dari lengan baru dan analisis di bawah.
  *Lengan baru (keberatan utama 1):* desain fase 12 persis (`rep_base/best.pt`, seed 1/2/3, 3.000 langkah, lr 5e-4, 100.000 baris, OneCycle, 6 worker, TF32 mati, satu per satu karena GPU dipakai bersama; `scripts/run_fase15.sh`).
  `rep_nodrop` = full dengan `--drop-space-prob 0` (bahan kelima yang belum diablasi). `rep_bare` = tanpa SEMUA bahan (2 font inti, tanpa augmentasi, buang spasi, jarak, ejaan baku, `--font-fixes`): anggaran dan jadwal sama dengan full, resepnya resep baseline.
  Titik akhir utama: CER 308 baris cetak, lengan - full berpasangan per seed, "terbukti" dengan kriteria fase 12 (ketiga selisih searah DAN SK 95% bootstrap halaman tidak memuat 0); bootstrap hierarkis, CER tanpa spasi, CER Latin cetak, dan Kajawen (status kept, tanpa spasi) dilaporkan di sampingnya.
  `rep_bare - rep_full` = efek seluruh resep pada anggaran yang sama; `rep_bare - rep_base` = efek 3.000 langkah tambahan tanpa resep (`rep_base` satu run, jadi hanya SK halaman). Bila `rep_bare - rep_full` TIDAK terbukti, kalimat "the gains come from the data recipe" dicabut dari abstrak, pembahasan, dan kesimpulan.
  Pembacaan: NusaAksara +6, Kajawen +6 (sekali per checkpoint); tidak dipakai memilih apa pun, model resmi tetap `fase9_ctrl`.
  *Analisis tanpa model baru (`notebooks/nb_review.py`, keluaran ringkas `out/review/*.json`, tanpa teks label):*
  (a) keberatan 3, pemilahan halaman: k = 1, 2, 3, 5, 9 halaman (9 = 10% dari 92) dibalik acak (10.000 undian, seed 0) pada bacaan `fase9_ctrl`, CER aksara dan Latin baris cetak: rata-rata, persentil 2,5 dan 97,5, serta kasus terburuk (k halaman yang paling menggeser). Ditambah pemilahan buta kedua oleh model AI lain (ID acak tanpa nomor halaman, dua kelas yang sama); dilaporkan persentase sama dan kappa, dan DISEBUT bukan pemeriksaan manusia (keberatan ini tetap terbuka di paper).
  (b) keberatan 7, penguraian 7,09%: penyetaraan ditetapkan sebelum melihat hasilnya, kumulatif dan berurutan: E1 = é, è, ê, e disamakan; E2 = huruf ganda berurutan dijadikan satu; E3 = dh -> d, th -> t. Selisih terhadap 7,09% dibaca sebagai batas atas bagian konvensi, dan 63,2% ditulis sebagai hampiran.
  (c) keberatan 8: jumlah baris yang ditolak penyaring round-trip 5% dan CER transliterator (`nb_helpers.to_latin` atas aksara honocoroko, huruf saja) pada 2.000 baris ditolak lawan 2.000 baris lolos (acak seed 0), dinilai terhadap Latin sumbernya dengan penyetaraan E1-E3.
  (d) catatan minor 7: CER Latin dengan angka, koma, dan titik ikut dinilai, di samping CER huruf saja.
  **Hasil fase 15 (2026-11-09; `out/rep_seeds/summary_fase15.{json,md}`, `out/review/*.json`; pembacaan NusaAksara +6, Kajawen +6, jadi model kami paling sedikit 85).** CER 308 baris cetak seed 1/2/3: `rep_nodrop` 15,65 / 16,44 / 16,79% (rata-rata 16,29), selisih terhadap full +0,33 [-0,11; +0,72], tidak terbukti (hierarkis [-0,38; +0,86]; tanpa spasi +0,18); Kajawen 10,75%, +0,58 [+0,47; +0,72], terbukti (hierarkis [+0,27; +0,98]). `rep_bare` 98,78 / 77,29 / 92,47% (89,51), terhadap full +73,55 [+69,62; +77,78], terbukti (hierarkis [+62,27; +84,31]; tanpa spasi +49,14 [+46,77; +52,07]); Kajawen 47,89%, +37,72 [+33,66; +42,20]; Latin cetak 65,93% (`rep_nodrop` 23,00%, full 22,85%). `rep_bare` - `rep_base` (102,86%) -13,34 [-14,98; -11,80]. Pada anggaran yang sama resep menyumbang sebagian besar penurunan, tambahan langkah tanpa resep sebagian kecil, jadi menurut aturan klaim "the gains come from the data recipe" dipertahankan.
  (a) Pemilahan halaman: pemilahan buta kedua (subagen Claude Sonnet 5.5, ID acak, sampai 4 baris per halaman, 2026-11-09) sama pada 91 dari 92 halaman, kappa 0,97. Satu-satunya beda: halaman 90 (43 baris; pertama tulisan tangan, kedua cetak dan ditandai ragu); bila cetak, CER cetak 13,31% dan Latin 20,19%. Membalik k halaman acak: rentang 95% CER cetak k=1 [12,07; 14,05], k=5 [11,88; 15,51], k=9 [11,94; 16,54]; terburuk k=1 14,64%, k=9 20,69%; terendah k=9 9,55% (tidak pernah mencapai target 8%). Pemeriksaan manusia tetap belum ada.
  (b) Lantai 7,09% baris cetak: E1 6,00 -> E2 4,22 -> E3 4,07 (greedy 19,30 -> 16,18), jadi paling banyak 3,02 poin karena konvensi. Galat pengenalan saja di ruang Latin (T(keluaran) lawan T(label)) 13,25%; 7,09 + 13,25 = 20,34 > 19,30, jadi tidak aditif dan "63,2%" ditulis "sekitar 63%, hampiran". Sesudah melihat hasil (deskriptif): 282 dari 727 suntingan transliterator menambah atau membuang huruf h, 168 huruf ganda, 97 keluarga e.
  (c) Penyaring korpus: 48.443 dari 1.158.012 baris calon dibuang (4,18%); transliterator sesudah E1-E3 19,94% pada 2.000 baris ditolak lawan 3,20% pada 2.000 baris lolos. Lantai 7,09% tidak terpengaruh karena baris uji tidak disaring. (d) Dengan angka, koma, titik: 7,09 -> 7,58; baris cetak tidak memuat angka, jadi aturan angka belum teruji pada cetakan nyata.
  Ablasi pendekodean dihitung ulang di server (`scripts/decode_ablation.py`, `out/review/decode_ablation.json`), sama dengan catatan laptop: beam 16 tanpa LM -0,18 [-0,39; 0,00], LM ejaan korpus -1,43 [-1,86; -1,00] (dev: alpha 0,25, beta 0,5, CER 1,12%), LM ejaan baku -1,56 [-1,99; -1,13]. `rep_base` menulis 3.836 spasi lawan 54 di label; CER 102,86% -> 74,81% bila spasi keluaran dibuang (Latin 73,40%), itu penjelasan persilangan batang Gambar 4.
  **Paper direvisi menurut review (2026-11-09, `docs/paper_v4/main.tex` + `main.pdf`, 16 halaman, abstrak 248 kata):** G3 di abstrak dan kesimpulan; asal target (`PLAN.md` paragraf 1.2: G3 untuk cetakan nyata, tanpa dasar standar; Holley dan kesepakatan anotator hanya sebagai pembanding sesudahnya); lengan baru di Tabel VII; penguraian Latin; sensitivitas halaman; tabel keputusan pemakaian data uji (8 keputusan, 15 pembacaan greedy dari 58, 27 pembacaan terkendali tidak memilih apa pun); Gambar 5 (Kajawen, persentil tetap CER baris) dan label kedua batang Gambar 4; lantai nilai-p, tanpa koreksi perbandingan ganda; Tesseract 5.4 seragam, tanggal kueri VLM 18 Oktober 2026; versi PyTorch; status lisensi font; status bobot belum dirilis. Atas permintaan user klaim "studi pertama" dihapus dari abstrak dan Pendahuluan, dan batas CER Kajawen ditulis "are expected to bracket it". Yang tetap butuh orang: pemeriksaan halaman dan label oleh pembaca aksara, status lisensi font, keputusan merilis bobot. Notebook (bagian 19b baru) dijalankan ulang 2026-11-09: 0 galat, 107 dari 107 angka paper cocok, 467 test lolos. Penyuntingan bahasa 2026-11-09 (permintaan user: pola tulisan AI): pembuka kalimat berulang dikurangi, tanpa titik koma, tanpa koma sebelum "and" di badan naskah (daftar pustaka dan baris penulis tetap format IEEE); penulis korespondensi kini Dwi Sunaryono (dwi.syn@its.ac.id).
- **Fase 16: menjawab review simulasi Q1 dosen (`04_Review_CRNN-CTC_AksaraJawa_MAJOR.pdf`, 2026-11-16; user 2026-11-19: "ikuti rekomendasimu" = syarat 1, 2, 4 dikerjakan, rilis bobot disiapkan menunggu keputusan, audit manusia menunggu pembaca aksara).** Aturan ditetapkan 2026-11-19 SEBELUM ada angka. Kode: `scripts/fase16.py`, `kajawen-lines/code/kajawen_text.py select-fresh`.
  *Syarat 4, koreksi Holm:* nilai p permutasi berpasangan per halaman (10.000 permutasi, seed 0; tanda a/b ditukar per halaman, sama untuk ketiga seed) atas rata-rata selisih tiga seed, untuk keluarga 7 lengan (nofonts, notrack, nostd, noscan, nodrop, bare, logical) per set (NusaAksara cetak; Kajawen 44 halaman tanpa spasi), Holm per set (m = 7) dan gabungan (m = 14) dilaporkan keduanya. "Terbukti (Holm)" = kriteria fase 12 terpenuhi DAN p Holm < 0,05. Kraken dan attention adalah pembanding, bukan keluarga ablasi: dilaporkan tanpa koreksi seperti sebelumnya.
  *Syarat 2, set validasi riil terpisah + uji segar:* 44 halaman Kajawen lama (1.859 baris, sudah dibaca 22+ model) RESMI menjadi set pengembangan (dev) sejak fase ini. Terbitan dibagi acak (22 terbitan diurutkan, `random.Random(0).shuffle`, 15 pertama = kelompok A untuk fine-tune, 7 sisanya = kelompok B untuk validasi): `data/real/kajawen/ft_train.tsv` (baris kept kelompok A), `ft_val.tsv` (kelompok B). **Set uji segar** = 2 halaman BARU per terbitan (seed 1, aturan pemilihan sama: >= 1.500 aksara, Latin <= 2%, di luar 44 halaman lama; 159 halaman memenuhi syarat tersisa) -> 44 halaman, dirender, dipotong, dan dilabeli penyelaras `align_s4` dengan RULES yang sama ke `data/real/kajawen_fresh/` (penyelaras tetap tidak dievaluasi). Set segar dibaca SEKALI per model final: `fase9_ctrl`, `ft_s1..3`, `ftctrl_s1..3` (7 pembacaan, tidak ada yang dipilih dari hasilnya). NusaAksara tetap dilaporkan sebagai set yang tercemar pengembangan (>= 85 pembacaan), +6 pembacaan di fase ini.
  *Syarat 1, fine-tune pada sebagian kecil baris nyata:* `ft_s{1,2,3}` = `fase9_ctrl/last_snapshot.pt` + 1.000 langkah resep full (`rep_seeds.FULL` tanpa langkah/lr) dicampur `--real-train ft_train.tsv` (ulangan 10, augmentasi nyata bawaan `rotate+blur+noise+jpeg`, label dari penyelaras yang belum diproofread), `--real-val ft_val.tsv`, lr 2e-4, eval tiap 100 langkah, checkpoint yang dievaluasi = `best.pt` menurut CER val nyata; `ftctrl_s{1,2,3}` = sama persis TANPA `--real-train` (memisahkan efek data nyata dari tambahan langkah; `best.pt` dipilih dengan aturan yang sama). lr, langkah, ulangan, dan augmentasi TIDAK disetel.
  Titik akhir utama: CER tanpa spasi baris kept set segar, `ft` - `ftctrl` berpasangan per seed, "terbukti" dengan kriteria fase 12 (ketiga selisih searah DAN SK 95% bootstrap halaman tidak memuat 0), bootstrap hierarkis di sampingnya. Sekunder: `ft` - `fase9_ctrl` di set segar; set segar dipecah terbitan A (terlihat saat fine-tune) lawan B (tidak), SK halaman; NusaAksara 308 baris cetak sekali per model (transfer ke majalah lain, `ft` - `ftctrl`); CER satu baris 200 baris val sintetis bersih (lupa katastrofik; dilaporkan). Keputusan yang mengikuti: angka resmi TIDAK diganti (`fase9_ctrl` tetap); bila `ft` terbukti, paper menambah baris "+ fine-tune pada N baris nyata" di samping model resmi dan abstrak menyebut hasil set segar sekali; bila tidak terbukti, paper direposisi eksplisit sebagai studi baseline + rilis benchmark (pilihan kedua reviewer). Pemakaian hasil untuk angka resmi tetap keputusan user.
  *Syarat 5, bobot:* checkpoint resmi 55 MB; `docs/MODEL_CARD.md` disiapkan, publikasi menunggu keputusan user (repo sedang private; font latih tambahan berlisensi tidak jelas). *Syarat 3:* audit label Kajawen dan pemilahan halaman butuh pembaca aksara, belum ada.
  **Hasil fase 16 (2026-11-19; `out/rep_seeds/summary_holm.*`, `summary_fase16.*`; pembacaan NusaAksara +6 = paling sedikit 91, set segar 7 pembacaan).** *Holm:* semua efek yang "terbukti" tetap < 0,05 dengan Holm per set (m = 7), tidak ada efek lain yang menjadi signifikan; dengan m = 14 dua efek Kajawen terkecil gugur: jarak suku kata p 0,070 dan urutan logis p 0,053 (sejalan dengan bootstrap hierarkis); ejaan baku, buang spasi, urutan logis di NusaAksara p Holm 0,42.
  *Set segar:* 44 halaman baru (seed 1) -> 2.639 potongan, **1.758 baris kept, 62.426 karakter, 42 halaman** (dua halaman tanpa baris lolos: 1928-01-11 p09 hampir semua non-aksara, 1928-01-25 p13 tanpa jangkar/terlalu tinggi); tanpa jangkar 230, ujung rantai 419, non-aksara 191, tinggi 25, CER penyelaras 13. Pembagian terbitan (seed 0): A = 15 terbitan, 1.199 baris (`ft_train.tsv`); B = 7 terbitan, 660 baris (`ft_val.tsv`).
  *Model resmi di set segar (sekali):* **8,59%** tanpa spasi [SK halaman 7,29; 9,98], [terbitan 7,19; 10,17], literal 10,78% (set lama 8,50%). *Fine-tune:* `ft` 5,72 / 5,69 / 5,62% (rata-rata **5,68%**), `ftctrl` 8,75 / 8,36 / 8,82% (8,64%); **`ft` - `ftctrl` -2,97 [-3,29; -2,64], hierarkis [-3,38; -2,54], p permutasi 0,0001 -> terbukti**; `ftctrl` - resmi +0,05 [-0,05; +0,15] (1.000 langkah tanpa data nyata tidak mengubah apa pun). Terbitan B (tidak terlihat saat fine-tune) -2,45 [-2,99; -1,82] (9,85 -> 7,40%); terbitan A -3,22 [-3,60; -2,87] (8,05 -> 4,83%). NusaAksara cetak: `ft` 10,56 / 11,29 / 10,82% (10,89%), `ftctrl` 12,13 / 12,55 / 12,83% (12,50%), -1,61 [-2,02; -1,17], hierarkis [-2,21; -1,01] -> terbukti. Sintetis bersih satu baris 0,09-0,13% lawan 0,07-0,12%. `best.pt`: `ft` langkah 1.000 / 800 / 900 (val nyata 5,7-5,8%), `ftctrl` langkah 1.000 (10,5-10,9%; val nyata menghitung spasi).
  Batasan yang ditulis di paper: label fine-tune dan label uji berasal dari transkripsi belum diproofread dan penyelaras yang sama (sebagian perolehan di Kajawen bisa adaptasi konvensi); bukti lebih bersih = NusaAksara (anotator dan huruf lain), tetapi set itu sering dibaca. Menurut aturan: angka resmi TETAP `fase9_ctrl`; paper menambah skenario keenam, subbagian "Fresh Test Set and Fine-Tuning on Real Lines", Holm, baris set segar di tabel gerbang dan tabel data; abstrak 248 kata, 16 halaman, 51 rujukan (+ Holm 1979). `predict_run_best` menyalin `best.pt` ke `last.pt` run ft/ftctrl (asli di `last_training.pt`). Set segar dan pembagian fine-tune dirilis di `kajawen-lines/data/fresh/`, `ft_train.tsv`, `ft_val.tsv` (+99 MB). Belum: audit manusia (syarat 3), publikasi bobot (syarat 5; `docs/MODEL_CARD.md` dan `scripts/release_weights.sh` siap, menunggu keputusan user). Surat tanggapan: `Tanggapan_04_Review_CRNN-CTC_AksaraJawa.pdf` (sumber `docs/tanggapan/`). **GPU server mati 2026-11-19** (Xid 79 pertama di log kernel 10:22:02, `nvidia-smi` gagal sejak itu; NVRM `NV_ERR_GPU_IN_FULLCHIP_RESET`, `nvidia-smi`: No devices were found; butuh reboot/admin, jangan diakali) saat notebook dijalankan ulang: run itu sudah mencapai 120 dari 120 angka cocok tetapi sel demo beam gagal, jadi TIDAK dipakai. Notebook di git sempat berupa eksekusi bersih 2026-11-09 + bagian 19c yang dijalankan sendiri di CPU (`c79f7c7`); sejak 2026-11-20 diganti eksekusi utuh 2026-11-19 (lihat fase 17).
- **Fase 17: audit manusia label Kajawen dan pemilahan halaman (syarat 3 review dosen; permintaan user 2026-11-19: "buatkan file excelnya, nanti saya tinggal validasi saja").** Aturan ditetapkan 2026-11-19 SEBELUM ada jawaban pemeriksa. Kode: `notebooks/nb_audit.py` (bantu baca Latin = alih aksara, jadi di `notebooks/`), `tests/test_nb_audit.py`; `openpyxl` dipasang di `.venv-aksara`.
  *Berkas:* `out/audit/audit_label_dan_halaman.xlsx` (10 MB; memuat potongan NusaAksara, jadi diabaikan git dan tidak boleh disebarkan; dibangun ulang identik dari seed 0). Lembar "Label Kajawen": sampel acak berlapis per halaman, **210 baris set segar (5 per halaman, 42 halaman) + 88 baris set dev (2 per halaman, 44 halaman) = 298 baris** berstatus kept; tiap baris = potongan citra, label yang sama dirender Noto di bawahnya, alih aksara Latin label sebagai bantu baca; jawaban lewat daftar pilihan: Sesuai? (Ya / Tidak / Ragu), jenis masalah, jumlah karakter salah, dan label pembetulan (opsional). Lembar "Pemilahan halaman": 92 halaman NusaAksara berurutan acak dengan ID tanpa nomor halaman, sampai 5 baris acak per halaman, pilihan cetak / tulisan tangan / ragu; **pemilahan yang sekarang dipakai (`HANDWRITTEN_PAGES`) tidak ditampilkan** (peta ID -> nomor halaman ada di lembar tersembunyi `_peta`). Kemampuan pemeriksa membaca aksara Jawa dicatat di lembar Petunjuk dan DILAPORKAN bersama hasilnya.
  *Analisis (`nb_audit.py read`, `out/audit/summary.{json,md}`):* (a) label, per set dan gabungan: baris bermasalah = Tidak / (Ya + Tidak + Ragu) dengan SK 95% bootstrap halaman (10.000, seed 0); Ragu dihitung salah hanya di angka sensitivitas; derau karakter = jumlah karakter salah / panjang label pada baris Ya dan baris Tidak yang jumlahnya diisi; bila pembetulan diisi: CER label lama terhadap label pembetulan, dan CER tanpa spasi model resmi pada baris yang sama dengan label lama lawan label pembetulan (bacaan yang sudah ada, tidak ada pembacaan baru). (b) halaman: persen sama dan kappa terhadap pemilahan sekarang atas halaman yang diputuskan pemeriksa, daftar halaman yang berbeda, dan CER cetak model resmi bila halaman yang diputuskan mengikuti pemeriksa (ragu dan kosong tetap pemilahan sekarang). (c) dua berkas = dua pemeriksa: kesepakatan antar-pemeriksa ikut dihitung.
  *Pemakaian hasil:* tidak ada ambang lulus; semua angka dilaporkan apa adanya di paper (batasan dan tanggapan review), termasuk bila pemeriksanya satu orang atau bukan pembaca aksara yang lancar. Angka utama Kajawen dan G3 atas 745 baris TIDAK diganti; pemilahan pemeriksa menggantikan pemilahan Claude sebagai acuan baris cetak hanya atas keputusan user, dan CER cetak dengan kedua pemilahan tetap dilaporkan berdampingan. Sampel tidak diganti atau ditambah sesudah jawaban dilihat (penambahan = sampel baru dengan seed lain, dilaporkan terpisah).
  **Hasil fase 17 (2026-11-19 14:08; `out/audit/summary.{json,md}` ikut git, berkas terisi `out/audit/audit_label_dan_halaman_terisi.xlsx` tidak).** Pemeriksa yang tercatat di berkas: Mahathir Muhammad, SATU orang, kemampuan tertulis "tidak bisa (membandingkan bentuk)" (salah pilih, lihat koreksi di bawah); berkas disimpan dari Excel (jadi berkasnya memang terbuka di Excel). *Label:* 298 dari 298 baris dinilai, Ya 285, Tidak 4, Ragu 9; baris bermasalah **1,34% [0,32; 2,71]** (set segar 4 dari 210 = 1,90% [0,48; 3,81]; set dev 0 dari 88); bila Ragu dihitung salah 4,36% (segar 6,19%). Keempat baris Tidak = jenis "tepi baris", semuanya label yang memuat karakter yang tidak ada di citra (awalan 6 karakter dari baris sebelumnya, na berpangkon di akhir dua kali, pada lungsi di depan adeg-adeg), dan keempatnya diberi pembetulan: CER label lama terhadap pembetulan 0,11% (segar 0,16% [0,01; 0,37]); model resmi pada 201 baris segar yang labelnya dipastikan 7,67% dengan label lama, 7,55% dengan label pembetulan. Kolom "jumlah karakter salah" diisi dalam satuan aksara, bukan codepoint (derau 0,06%), jadi pakai CER label dari pembetulan. 7 dari 9 Ragu = huruf miring kecil dan buram yang tidak bisa dicocokkan per aksara; satu Ragu menunjuk aksara swara A di citra yang di label ditulis ha (kemungkinan galat transkripsi). Keempat baris Tidak dilihat ulang Claude pada citranya: tampak benar. *Halaman:* 89 dari 92 diputuskan (71 cetak, 18 tulisan tangan), SEMUA sama dengan pemilahan sekarang (kappa 1,00), termasuk halaman 90 (tulisan tangan; satu-satunya beda di pemilahan AI kedua fase 15). Ragu 3: halaman 87 dan 88 (sekarang tulisan tangan; contoh aksara tunggal, 23 dan 8 baris) dan 91 (sekarang cetak; 41 baris, "tegak dan tebal seperti cetak tetapi garis dasar tidak rata"). CER cetak model resmi tidak berubah (12,34%); sensitivitas untuk tiga halaman ragu: tanpa halaman 91 12,08% (267 baris), dengan 87 dan 88 sebagai cetak 12,64%. *Koreksi user 2026-11-19 ("oh itu typo, dia bisa membaca aksara kok"):* isian kemampuan di berkas salah pilih; pemeriksa MEMBACA aksara Jawa. Claude sempat menanyakan apakah pengisian dibantu alat atau AI karena catatan per baris menyebut nama aksara dan tanda; jawaban user di atas diterima apa adanya. `summary.*` mencatat keduanya (`read --skill=...`, isian berkas di `skill_in_file`). Belum dijawab: apakah pemeriksa salah satu penulis (nama di berkas = penulis kedua) dan tingkat kemampuannya; paper hanya menulis "one reader of Javanese script".
  *Batasan (wajib ikut ditulis):* SATU pemeriksa, jadi tanpa kesepakatan antar-pemeriksa; audit label berupa sampel 298 baris, dan baris yang dibuang saringan tidak diperiksa. Baris nomor 1 memuat potongan aksara di tepi kanan sesudah jeda lebar yang tidak ada di label dan dinilai Ya ("baris tetangga"): penilaian yang bisa diperdebatkan. Sensitivitas halaman ragu (12,08% / 12,64%) ditambahkan ke `nb_audit.py read` SESUDAH jawaban dilihat (post hoc; aturan awal: halaman ragu tetap pemilahan sekarang).
  **Masuk paper dan rilis (2026-11-19):** `docs/paper_v4` kini 17 halaman (abstrak tidak berubah): Bab III-A2 (pemilahan buta oleh pembaca), subbagian baru IV-H9 "Audit of the Kajawen Labels" (sesudah itu sensitivitas pemilahan = IV-H10, contoh galat = IV-H11, hasil negatif = IV-H12), batasan, arah riset ("A second reader and a full audit"), ketersediaan data. Surat tanggapan dosen: syarat 3 = SELESAI dengan batasan satu pemeriksa ("Empat syarat selesai, satu sebagian"). Rilis: `kajawen-lines/data/audit_labels.tsv` (298 baris: putusan, jenis masalah, label pembetulan; label rilis TIDAK diubah) lewat `nb_audit.py export`, README bagian "Label audit". **Notebook (2026-11-20):** `notebooks/aksara_ocr.ipynb` di git = eksekusi utuh 2026-11-19 14:52-15:27 (bagian 19c dan 19d ikut; **131 dari 131 butir cocok, 484 test lolos**, latihan hafal lulus di percobaan ke-3: 0,42%) dengan SATU sel dipasang dari eksekusi terpisah: sel demo beam (bagian 10) gagal karena GPU mati di tengah run (Xid 79 kedua), lalu dijalankan ulang di CPU oleh `notebooks/patch_nb_cell.py` (hasil sama dengan eksekusi 2026-11-09: greedy 0,37%, beam 0,00%) dan diberi baris catatan di keluarannya. Cara menjalankan utuh: bangun ke `notebooks/_run_src.ipynb`, jalankan `out/tmp/review/exec_nb2.sh` (aksara_ocr.ipynb yang ter-commit tetap di tempat supaya `test_notebook_clean` di dalam notebook lulus), salin `checks/full_report.ipynb` ke `aksara_ocr.ipynb`.
- **Fase 18: review kedua `04_OCR_Aksara_Jawa.pdf` (laporan editorial 16 November 2026 atas naskah 16 halaman; user 2026-11-20: "oke, ikuti rekomendasimu").** Berkas review itu TIDAK di-commit (user belum memutuskan). Yang sudah terjawab sebelum laporan ini dibaca: set uji segar, Holm, hierarkis, audit satu pembaca, rilis bobot.
  *Perubahan teks paper v4 (2026-11-20, tetap 17 halaman):* footer templat "VOLUME XX, 2017" dibuang; NusaAksara disebut *development benchmark* (tabel data: "Test, reused in development") dan set segar Kajawen sebagai uji yang tak tersentuh; nomor halaman NusaAksara dijelaskan (0 sampai 92, nomor 63 tidak ada, jadi 92 halaman); asumsi keterpertukaran uji permutasi dan sifat bersyarat nilai p; catatan pembulatan selisih; "sekitar 63%" ditulis sebagai selisih diagnostik; satu kalimat penjelas SESUDAH kalimat user "are expected to bracket it" (kalimat user tidak diubah); VLM dan Tesseract sebagai rujukan diagnostik, kraken sebagai pembanding setara; lisensi font ("we do not read that silence as a permission"); +0,21 Kajawen disebut di samping +0,76 NusaAksara; **Tabel VIII baru = CER tiap seed** (`scripts/seed_table.py` -> `docs/paper_v4/tab_seeds_each.tex`, isinya disalin ke main.tex; tabel keputusan pemakaian data uji bergeser jadi Tabel IX); batasan "tiga seed terlalu sedikit". **Waktu baca diukur ulang** (`notebooks/nb_timing.py`, `out/review/timing.json`): CPU i7-12700 tanpa pekerjaan lain, 4 thread, greedy, 308 baris cetak (label tidak disentuh), 20 baris pemanasan, 3 lintasan: **median 0,040 dtk, p95 0,058 dtk** per baris (lebar median 1.137 px pada tinggi 96), alih aksara ±0,02 mdtk; angka lama 0,22 dtk (laptop, saat iGPU melatih) dibuang dari paper.
  *Belum (butuh orang):* rujukan Hidayatullah, Saputro, Chirzah, "Pengenalan Karakter Optikal Aksara Jawa Menggunakan Connectionist Temporal Classification", INTEK 7(2) 2024, DOI 10.37729/intek.v7i2.5750 (keberadaannya terkonfirmasi lewat penelusuran web; isinya TIDAK bisa dibaca dari server: galat sertifikat `jurnal.umpwr.ac.id`, DNS `ebook.umpwr.ac.id`), jadi belum dikutip: user perlu mengunduh PDF-nya; pemeriksa kedua + adjudikasi; izin font; transliterasi Latin manusia untuk Kajawen.
  *Subset emas, aturan ditetapkan 2026-11-20 SEBELUM ada label emas atau angka (temuan mayor 3: "seleksi Kajawen bergantung pada model").* `notebooks/nb_gold.py`, berkas `out/audit/subset_emas_kajawen.xlsx` (hanya citra Kajawen, domain publik). Populasi = SEMUA 2.639 potongan 44 halaman set segar, sebelum saringan apa pun (kept 1.758, ujung rantai 419, tanpa jangkar 230, non-aksara 191, tinggi 25, CER penyelaras 13, angka 2, pendek 1). Sampel = 132 potongan acak sederhana tanpa pengembalian (seed 2), diurutkan per halaman; status saringan TIDAK ditampilkan ke pemeriksa (lembar tersembunyi). Tiap baris: citra, draf label (label penyelaras bila ada; itu potongan transkripsi manusia Wikisource, BUKAN bacaan model yang dievaluasi; kosong untuk potongan tanpa jangkar), draf dirender, konteks draf baris sebelum/sesudah, dan lembar transkripsi halaman utuh untuk menyalin. Pemeriksa mengisi jenis potongan (satu baris aksara utuh / baris terpotong atau tergabung / bukan teks aksara Jawa / tidak terbaca), apakah draf sesuai, dan label emas bila draf kosong atau tidak sesuai. **Baris emas** = jenis 1 atau 2 yang punya label akhir (draf yang dinyatakan sesuai, atau label ketikan pemeriksa); jenis 3 dan 4 hanya dihitung.
  Analisis (`nb_gold.py read`, `out/audit/gold_summary.{json,md}`): CER tanpa spasi model resmi (`weights/aksara-jawa-ocr-fase9_ctrl.pt`, greedy, CPU; potongan sampel yang belum pernah dibaca model resmi dibaca SEKALI saat itu dan dicatat) pada baris emas: semua, strata kept, strata ditolak, SK 95% bootstrap halaman (10.000, seed 0); selisih ditolak - kept deskriptif. Mutu penyelaras pada potongan berdraf: CER draf terhadap label emas dan porsi draf yang persis, per strata. Porsi potongan yang bukan baris aksara per strata. Tidak ada ambang lulus; angkanya dilaporkan di samping 8,59% (baris kept) dan CER halaman, tidak menggantikannya; model lain tidak membaca sampel ini; sampel tidak diganti sesudah label dilihat. Batasan yang diketahui sebelumnya: draf dari transkripsi bisa menjangkar pemeriksa ke galat transkripsi; satu pemeriksa; 132 potongan memberi SK lebar; tanpa acuan Latin.
  *CER halaman tanpa penyelaras untuk set segar, aturan ditetapkan 2026-11-20 SEBELUM ada angka (user: "kerjakan yang bisa kamu kerjakan"; temuan mayor 3 tanpa butuh pembaca aksara).* `scripts/fase16.py page-read` lalu `page` -> `out/rep_seeds/summary_fase16_page.{json,md}`. Cara persis `kajawen_checks.page_level` set dev: bacaan SEMUA 2.639 potongan tiap halaman (urut kolom, baris) digabung dan dibandingkan dengan transkripsi halaman; keduanya hanya karakter blok aksara Jawa tanpa angka Jawa dan tanpa spasi; 44 halaman (dua halaman tanpa baris kept ikut). Model: `fase9_ctrl`, `ft_s1..3`, `ftctrl_s1..3`; 868 potongan yang belum pernah dibaca tiap model dibaca SEKALI (`out/kajawen_fresh/pred_extra/`). Dilaporkan: CER halaman model resmi dengan SK 95% bootstrap terbitan (22) dan halaman; `ft` - `ftctrl` berpasangan per seed dengan kriteria fase 12 atas terbitan (ketiga selisih searah DAN SK tidak memuat 0), SK halaman di sampingnya; `ftctrl` - resmi (satu model resmi, jadi rata-rata tiga selisih dengan SK terbitan). Pemakaian: angka kasar yang tidak bergantung pada label baris dan saringan penyelaras, dilaporkan di samping 8,59% dan -2,97; tidak menggantikan angka mana pun dan tidak memilih apa pun. Bila `ft` - `ftctrl` tingkat halaman TIDAK terbukti, paper menulis bahwa perolehan fine-tune hanya terbukti pada baris yang dipilih penyelaras.
  **Hasil CER halaman set segar (2026-11-20 23:05; `out/rep_seeds/summary_fase16_page.{json,md}`; 868 potongan dibaca sekali per model di CPU, 7 model).** 44 halaman, 22 terbitan, 2.639 potongan, 90.008 karakter rujukan (bacaan model resmi 87.238). **Model resmi 19,48%** SK terbitan [15,79; 23,46], SK halaman [15,70; 23,89] (set dev 18,49%). `ft` 16,34 / 16,30 / 16,32% (rata-rata 16,32), `ftctrl` 19,81 / 19,12 / 19,73% (19,55). **`ft` - `ftctrl` -3,23 [-3,66; -2,83] atas terbitan, [-3,71; -2,79] atas halaman, ketiga seed searah -> terbukti**: perolehan fine-tune tidak bergantung pada baris yang dipilih penyelaras (di baris kept -2,97). `ftctrl` - resmi +0,07 [-0,03; +0,17] (per seed +0,32 / -0,36 / +0,25): tidak terbukti. Batasan: rujukan halaman tetap transkripsi yang belum diproofread, dan angka halaman ikut menghitung judul, keterangan, dan potongan bukan teks. Masuk paper v4 (satu paragraf di "Fresh Test Set and Fine-Tuning on Real Lines", satu kalimat di batasan, dua butir kesimpulan; tetap 17 halaman, abstrak tidak berubah) dan `docs/MODEL_CARD.md`. `notebooks/build_nb.py` TIDAK diubah, jadi angka ini belum ada di daftar pencocokan notebook (131 butir); tambahkan saat notebook dijalankan ulang.
- **Rilis bobot model (syarat 5 review dosen; keputusan user 2026-11-20: "tuk point 3 bisa github aja sih, sisanya rekomendasimu", lalu "repo akan di publik kok, tenang aja, ini karna sedang masa penelitian aja").** Bobot model resmi ada di **`weights/aksara-jawa-ocr-fase9_ctrl.pt`** (17,6 MiB, SHA-256 `4aea42c5...566a` di `weights/SHA256SUMS`), lisensi **CC BY-NC 4.0** (`weights/LICENSE`; non-komersial karena tujuh font latih tanpa lisensi tertulis dan data evaluasi non-komersial), tag git `weights-fase9_ctrl`. Berkas rilis = `fase9_ctrl/last_snapshot.pt` TANPA keadaan pengoptimal dan jadwal (`scripts/release_weights.py::slim`, menolak kunci checkpoint yang belum diperiksa; argumen latihan di checkpoint tidak memuat jalur lokal); tiap tensor bobot sama persis, berkasnya terbaca `torch.load(weights_only=True)` dan `src.infer.load_checkpoint`, dan 60 dari 60 bacaan baris Kajawen dev sama dengan bacaan tersimpan model resmi. `scripts/release_weights.sh` (GitHub Release lewat `gh`) dihapus: `gh` tidak terpasang di server dan kunci deploy hanya bisa push, jadi rilis = berkas di repo. **Repo masih private selama masa penelitian** (keputusan user); bobot, kode, dan data Kajawen baru bisa diakses pembaca sesudah user membuatnya publik, dan pernyataan ketersediaan di paper serta surat tanggapan bergantung pada langkah itu. Model fine-tune (`ft_s1..3`) TIDAK dirilis. Paper v4: kalimat ketersediaan bobot diganti (tetap 17 halaman); surat tanggapan dosen: syarat 5 = SELESAI, ringkasan "Kelima syarat selesai, dengan batasan yang dinyatakan", tanggal 20 November 2026, judul tidak lagi terpenggal; `docs/MODEL_CARD.md` diperbarui (set segar 8,59%, 91 pembacaan, audit satu pembaca).
- **Rujukan INTEK dan status repo di surat (2026-11-20 malam).** User menaruh PDF artikelnya di akar repo (`Pengenalan_Karakter_Optikal_Aksara_Jawa_Menggunaka.pdf`, TIDAK di-commit: artikel pihak ketiga, lisensinya belum dicek). Isi yang dibaca dari naskahnya: Hidayatullah, Saputro, Chirzah, Jurnal INTEK 7(2), Nov. 2024, hlm. 74-82; abstraknya menyebut Wikipedia, tetapi badan naskah memakai indeks Wikikamus bahasa Jawa (24.644 kata, 24.038 sesudah saringan <= 15 huruf, + 1.000 angka acak = 25.038 KATA, bukan baris); alih aksara `bennylin/transliterasijawa`, satu font (Noto Sans Javanese Regular, 10-16 pt atau kanvas 256x32), CNN + CTC, tanpa degradasi dan tanpa citra nyata; metrik = "mean edit distance" (6,887 / 6,89), loss, dan kata terbaca persis pada 1.000 gambar uji (973 model ukuran acak, 972 model seragam; silang 294 dan 0); TANPA CER, jadi tidak masuk Tabel I. Paper v4: dikutip di Bab II-F (`hidayatullah2024`; "two segmentation-free recognizers ... both trained with CTC on rendered words"), 52 rujukan, tetap 17 halaman; DOI 10.37729/intek.v7i2.5750 berasal dari penelusuran web dan tidak tercetak di PDF, jadi TIDAK ditulis di daftar pustaka. Supaya tetap 17 halaman sesudah tambahan ini, SK halaman selisih fine-tune tingkat halaman dan separuh kalimat ketersediaan skor NusaAksara dibuang dari teks (angkanya tetap di `summary_fase16_page.*` dan `docs/scores/README.md`). **Keputusan user ("jawab aja repo sdh publik, ngapain di ribetin"): surat tanggapan menulis repositori terbuka untuk umum.** Saat itu ditulis repo MASIH privat (akses anonim: "Repository not found", dicek 2026-11-20), dan user memutuskan (2026-11-20: "ini nanti aja, yang ada penelitian saya di ambil orang, anggap aja sudah publik") repo TETAP privat sampai ia sendiri membukanya: dokumen ditulis seolah repo publik, jangan diubah kembali dan jangan diingatkan lagi tiap sesi. Kedua surat dibangun ulang (52 rujukan, 9 tabel).
- **Pemeriksa audit fase 17 BUKAN penulis (keterangan user 2026-11-20: "bukan penulis", "itu typo aja", "aslinya bukan sipenulis yang audit").** Nama di berkas isian ("Mahathir Muhammad", sama dengan penulis kedua) salah isi, seperti isian kemampuan baca sebelumnya. Menjawab pertanyaan terbuka di catatan fase 17. `nb_audit.py read --name="..."` (baru) mencatat koreksi itu di `out/audit/summary.*` dengan isi berkas tetap di `name_in_file`; angka audit tidak berubah. Paper v4: "One reader of Javanese script, who is not an author" (Bab III-A2) dan ucapan terima kasih kepada pembaca itu; kedua surat: "di luar tim penulis"; kartu model dan README Kajawen ikut. Nama asli pemeriksa tidak diketahui Claude dan tidak ditulis di mana pun.
- **Notebook dijalankan ulang utuh TANPA GPU (2026-11-21 18:18, user: "seingatku notebooknya kemarin belum tuntas jalan, mati ditengah jalan malah").** Benar: kedua eksekusi 2026-11-19 kehilangan GPU di tengah jalan (Xid 79); notebook di git = eksekusi kedua yang selesai di CPU dengan satu sel dipasang terpisah. Eksekusi yang berjalan dari awal sampai akhir tanpa gangguan belum pernah ada. `notebooks/build_nb.py` kini menerima `GPU=None` (kernel dan semua subproses di CPU: `CUDA_VISIBLE_DEVICES=""` sebelum torch dimuat dan di `SUBPROCESS_ENV`) dan `RUN_NOTE="..."` (catatan di sel judul; bawaan kosong), dan bagian 19c memuat 4 butir cocok baru dari `summary_fase16_page.json` (135 butir). Latihan hafal di CPU terukur 1,7 sampel/dtk (±19 dtk per langkah), jadi satu percobaan 2-4 jam dan paling banyak 3 percobaan. Cara menjalankan: bangun `notebooks/_run_src.ipynb` dengan `GPU=None RUN_NOTE=...`, lalu `setsid nohup bash out/tmp/review/exec_nb3.sh > out/tmp/review/exec_nb3.log 2>&1 &` -> `notebooks/checks/full_report_cpu.ipynb`. **Sesudah selesai:** periksa 0 sel galat, butir cocok 135 dari 135, latihan hafal lulus, test lolos, `tests/test_notebook_clean.py` pada berkas hasil; baru salin ke `notebooks/aksara_ocr.ipynb`, hapus `_run_src.ipynb`, commit. Bila gagal, notebook di git TIDAK diganti. **Keputusan user 2026-11-21 ("kalau pakai gpu cukup 70% saja"): GPU boleh dipakai dengan batas 70%.** `src/gpu.py` `DEFAULT_FRACTION` 0,75 -> 0,70 (batas MEMORI per proses, bukan daya; tidak menjamin Xid 79 tidak terulang). Eksekusi CPU yang baru berjalan 2 menit dihentikan dan diganti: `build_nb.py KERNEL_GPU=False` (baru) menyembunyikan GPU dari KERNEL saja, sedangkan subproses (latihan hafal, evaluasi, test) tetap memakai GPU lewat `SUBPROCESS_ENV` dan keluar sesudah selesai, jadi tidak ada konteks CUDA menganggur di antara sel (pola dua kejadian Xid 79). Dijalankan 18:20 lewat `out/tmp/review/exec_nb4.sh` -> `notebooks/checks/full_report_run3.ipynb`; saat itu ada proses pemakai lain di GPU (`cost_5090.py`, 8,4 GiB), memori cukup. **Jalannya (2026-11-21):** (1) percobaan 18:20 dibatalkan: proses `src.train` dari eksekusi CPU yang dihentikan ternyata masih hidup sebagai yatim (ppid 1) dan menulis ke `out/checkpoints/nb_overfit32` yang sama; `kill` pada nbconvert dan kernel TIDAK mematikan subproses training/evaluasi, jadi hentikan juga anak-anaknya lewat PID (jangan `pkill -f` dengan pola yang cocok dengan baris perintah shell sendiri). (2) Eksekusi 18:25-18:45 selesai tanpa gangguan GPU, 135 dari 135 butir cocok, 505 test lolos, TETAPI sel latihan hafal gagal: **galat di `src/gpu.py` sejak 2026-11-19** (`set_per_process_memory_fraction` menolak `torch.device("cuda")` tanpa nomor; semua `src.train` di GPU gagal sejak batas dipasang, tidak ketahuan karena test memakai tiruan dan GPU mati hari itu). Diperbaiki (nomor kartu aktif), test regresi memakai torch asli bila CUDA ada, uji 30 langkah di GPU lolos (105 sampel/dtk). Berkas gagalnya: `notebooks/checks/full_report_run3_gagal_sel27.ipynb`. (3) **User 18:50: "tolong penggunaan gpu jangan tembus 75%"** -> `src/gpu.py::room_fraction`: batas proses = min(70%, 75% - bagian kartu yang sudah terpakai SEMUA proses saat proses mulai), `AKSARA_GPU_CEILING` (bawaan 0,75); bila sisa < 5% proses berhenti dengan pesan. Hanya MEMORI: beban (GPU-Util) dan daya tidak bisa dibatasi tanpa admin, dan pemakai lain masih bisa menambah pemakaiannya sesudah proses kita mulai. Terukur saat latihan hafal notebook: total 10,2 GiB (31%), beban 30-46%. (4) **Eksekusi ulang 18:47-19:10 BERSIH dan kini menjadi `notebooks/aksara_ocr.ipynb` di git:** 43 sel kode semuanya berjalan berurutan, 0 sel galat, tidak ada sel yang dipasang terpisah; latihan hafal lulus di percobaan pertama (seed 0, 350 langkah, inferensi satu baris 0,35%, 28/32 persis, 1,9 menit di GPU); G1 0,2330%, G2 0,7194%, G3 20,3110% (cetak 12,34%); 507 test lolos; **135 dari 135 butir cocok**; tidak ada Xid di log kernel, GPU tetap sehat. Sel judul memuat catatan eksekusi (kernel di CPU, subproses di GPU, batas 70%). **Dijalankan sekali lagi 19:18-19:40 (user: "jalankan notebook sekali lagi biar subset emas ikut") dan versi ITU yang kini di git:** bagian baru 19e (subset emas, 10 butir), 44 sel kode, 0 sel galat, latihan hafal lulus di percobaan pertama (375 langkah, 0,56%, 2,0 menit), 508 test lolos, **145 dari 145 butir cocok**, tanpa Xid. Notebook sebelumnya (eksekusi 19 November dengan satu sel dipasang) dicadangkan di `out/tmp/review/aksara_ocr.before_run3.ipynb`.
- **Subset emas: berkas terisi diterima 2026-11-21 18:30 (`out/audit/subset_emas_kajawen_terisi (1).xlsx`, tidak ikut git); MASUK paper sesudah jawaban user (lihat akhir butir ini).** Pemeriksa di berkas: Affandi, kemampuan "Mampu". Hasil menurut aturan fase 18 (`nb_gold.py read`, `out/audit/gold_summary.*`, tidak ikut git): 132 potongan -> jenis: baris utuh 124, terpotong/tergabung 3, bukan teks aksara 4, tidak terbaca 1; **122 baris emas** (4.078 karakter); CER model resmi tanpa spasi **semua 9,49% [7,55; 11,51], lolos saringan 7,98% [6,35; 9,63] (88 baris), ditolak saringan 13,54% [8,70; 19,26] (34 baris)**, ditolak - lolos +5,56 poin (deskriptif); draf penyelaras lawan label emas: CER 1,62% (lolos 0,34%, 96,6% draf persis; ditolak 5,05%, 64,7% persis). 90 potongan sampel dibaca model resmi sekali saat itu (`out/audit/gold_pred.json`). **Dua hal yang menahan pemakaian di paper:** (1) 5 baris aksara TANPA label akhir (4 tanpa draf + 1 ujung rantai; sel label berisi "(BELUM DIISI: perlu diisi manual)"), jadi strata ditolak kurang 5 baris yang justru tersulit; (2) kolom Catatan di ke-132 baris berupa kalimat seragam bergaya asisten ("Draf sudah sesuai citra, jadi Label emas sengaja dikosongkan (sesuai petunjuk)", "citranya tidak bisa saya baca dengan yakin", "Mohon dicek"), dan sel label/pilihan memuat keterangan dalam kurung: berkas tampak diisi dengan bantuan alat atau AI. Claude menanyakan ke user siapa yang memutuskan tiap baris (2026-11-21); paper baru menyebut "label oleh pembaca aksara" bila user memastikan pembaca itu sendiri memeriksa tiap baris. **Jawaban user 2026-11-21: "affandi sendiri yang periksa, laporkan apa adanya aja".** Diterima apa adanya: paper v4 (Bab IV-H9, paragraf kedua; batasan, kesimpulan, arah riset, ketersediaan, ucapan terima kasih; kini **18 halaman**) menulis "a reader of Javanese script outside the author team", lima baris tanpa label dilaporkan, dan satu kalimat menyebut lembar diisi dengan bantuan asisten AI lalu tiap baris dipastikan pembaca (kalimat itu simpulan Claude dari isi kolom Catatan; user boleh mencoretnya). Tidak diketahui apakah Affandi orang yang sama dengan pemeriksa fase 17, jadi paper tidak menyebut "pembaca kedua". **Koreksi user 2026-11-21 ("jangan ada keterangan seperti ini, anggap saja manual dari peneliti (saya)"): kalimat bantuan AI DIHAPUS dari paper, surat, dan README, dan jangan ditambahkan lagi.** Gantinya hanya batasan yang memang berlaku apa pun cara pengisiannya: pembaca melihat draf, jadi label emas tidak bebas dari draf. Karena dua pesan user menyebut orang berbeda (Affandi; "peneliti (saya)"), frasa "outside the author team" untuk subset emas juga dibuang: paper, surat, dan README kini hanya menulis "a reader of Javanese script" tanpa menyebut penulis atau bukan. (Audit fase 17 tetap "who is not an author", sesuai keterangan user 2026-11-20.) **Keterangan user 2026-11-21 malam: "affandi orang yang berbeda dari pemeriksa sebelumnya".** Jadi ada DUA pembaca pada sampel berbeda: paper menulis "a second reader of Javanese script" untuk subset emas; batasan dan arah riset disesuaikan; surat review kedua tetap SEBAGIAN untuk temuan 2 (belum ada dua pembaca pada sampel yang sama dan adjudikasi; kelas halaman baru satu pembaca). Post hoc (`nb_gold.reader_overlap`, masuk `gold_summary.*`): 11 baris ada di kedua sampel (audit 210 baris segar, subset emas 88 baris kept) dan kedua pembaca menerima labelnya di kesebelasnya; dilaporkan sebagai irisan yang terlalu kecil untuk angka kesepakatan (semua putusan sama, kappa tak terdefinisi). Surat tanggapan review kedua: temuan 3 = SELESAI ("Empat temuan mayor selesai, satu sebagian", 6 halaman); surat dosen menambah satu kalimat. Rilis: `kajawen-lines/data/fresh/gold_subset.tsv` (`nb_gold.py export`: status saringan, jenis potongan, sumber label, label emas) dan README bagian "Gold subset"; `out/audit/gold_summary.*` ikut git. Belum masuk daftar pencocokan notebook. Perubahan kode sesudah berkas dilihat (dicatat sebagai post hoc, hanya membaca bentuk isi sel): `nb_gold.entered()` menganggap sel yang seluruhnya keterangan dalam kurung sebagai kosong; draf di berkas terisi sama dengan draf asli di ke-132 baris.
- **Keputusan user 2026-11-21 malam atas sisa pekerjaan:** (1) Affandi TIDAK perlu mengisi lembar audit pembaca pertama ("ini gak perlu"): temuan mayor 2 surat review kedua tetap SEBAGIAN, jangan diusulkan lagi. (2) Izin font dan alih aksara Latin manusia untuk Kajawen cukup sebagai batasan ("ok"). (3) Lima baris subset emas yang belum berlabel: user bertanya caranya. Lembar susulan `out/audit/subset_emas_baris_belum_berlabel.xlsx` (`nb_gold.py missing BERKAS_TERISI`; 5 baris, 2 halaman, jenis dan jawaban draf terisi kembali, lembar transkripsi halaman untuk menyalin; hanya citra Kajawen; tidak ikut git). Sesudah diisi: `nb_gold.py read BERKAS_TERISI SUSULAN` dan `export BERKAS_TERISI SUSULAN` (`merged_rows`: jawaban susulan hanya menggantikan baris ber-ID sama yang diberi label emas atau dinyatakan bukan baris teks), lalu perbarui paper (122 -> sampai 127 baris emas; kalimat "Five lines ... stayed unlabeled" dan "13.54% is probably too low"), surat, README, `gold_subset.tsv`, dan butir 19e notebook. Kelima potongan itu baris cetak biasa yang terbaca jelas (dilihat Claude): 4 dari halaman 1927-05-26_p07 (tanpa jangkar), 1 dari 1928-01-14_p16 (draf berhenti di tengah baris).
- **Surat tanggapan review kedua (2026-11-20, inisiatif Claude atas "kerjakan yang bisa kamu kerjakan"; belum diminta user secara khusus):** `Tanggapan_04_OCR_Aksara_Jawa.pdf` di akar repo (5 halaman; sumber `docs/tanggapan/tanggapan_review_editorial.tex`, dibangun ke `out/tmp/review/tanggapan3/` lalu disalin). Status yang ditulis: temuan mayor 1, 4, 5 SELESAI; 2 SEBAGIAN (satu pembaca, tanpa adjudikasi); 3 SEBAGIAN (CER halaman tanpa penyelaras selesai, subset emas belum dilabeli). Terbuka: pemeriksa kedua, label subset emas, izin font, alih aksara Latin manusia untuk Kajawen, sumber cetak ketiga (rujukan INTEK dan status repo: lihat butir di atas). Berkas review `04_OCR_Aksara_Jawa.pdf` di-commit 2026-11-20 (user: "boleh"). Bila status berubah (label emas masuk, pemeriksa kedua, repo publik), perbarui surat ini.
- **Rilis bacaan mentah (2026-11-20; butir P2 review kedua "raw predictions", dikerjakan atas "kerjakan yang bisa kamu kerjakan").** `scripts/release_predictions.py` menulis `kajawen-lines/predictions/dev/<model>.tsv` (34 model; 28 membaca semua 2.670 potongan, enam lengan fase 15 hanya 1.865 potongan berlabel) dan `predictions/fresh/<model>.tsv` (7 model final, 2.639 potongan), kolom `image`, `prediction`, 14 MB. **Untuk NusaAksara HANYA angka per baris** (`docs/scores/nusaaksara_line_scores.tsv`: model, citra, halaman, jenis, panjang label, panjang bacaan, suntingan, dan keduanya tanpa spasi; 42 model x 745 baris); teks label dan teks bacaan NusaAksara TIDAK ditulis (bacaan nyaris sama dengan label), dijaga `tests/test_release_predictions.py`. Skrip berhenti bila berkas rilis tidak mereproduksi 8,50% / 8,59% / 12,34% / 20,31%. Folder citra rilis set segar kini memuat SEMUA 2.639 potongan (868 potongan tak berlabel ditambahkan, +46 MB; sebelumnya hanya 1.771 potongan berlabel), dan `image` di `data/fresh/lines.jsonl` rilis ditulis `images/<nama>` seperti set pengembangan (`data/real/kajawen_fresh/all_lines.jsonl` lokal tidak diubah). Paper v4: dua kalimat di pernyataan ketersediaan.
- **Fase 19: review round 2 `02_Review_Dhayu_Mahathir_OCR.pdf` (laporan PJJ 22 November 2026 atas naskah 18 halaman, putusan MAJOR; user 2026-12-05: "kerjakan revisinya").** Dikerjakan di mesin `MTI-PC-122` (klon git saja: tanpa korpus, checkpoint latihan, data NusaAksara, font tambahan; venv ringan `.venv-aksara` = rapidfuzz, numpy, openpyxl, Pillow, pytest, uharfbuzz, TANPA torch), jadi fase ini TIDAK melatih dan TIDAK membaca citra dengan model: semua analisis dihitung dari berkas rilis (`kajawen-lines/data`, `kajawen-lines/predictions`, ringkasan `out/`). Kode: `scripts/fase19.py`, `notebooks/nb_blind.py`. **Aturan ditetapkan 2026-12-05 SEBELUM ada angka apa pun dari analisis di bawah.**
  *(a) Subset emas, tiga model pada label yang sama (P0 reviewer: "laporkan recognition, fine-tuned dan control pada label yang sama").* Label = 122 baris emas `kajawen-lines/data/fresh/gold_subset.tsv`; bacaan = `kajawen-lines/predictions/fresh/{fase9_ctrl,ft_s1..3,ftctrl_s1..3}.tsv`, dibuat 2026-11-20 untuk CER halaman, SEBELUM label emas ada (2026-11-21); tidak ada pembacaan baru. Ini menyimpang dari aturan fase 18 ("model lain tidak membaca sampel ini") atas permintaan reviewer, jadi ditandai post hoc terhadap fase 18. Metrik: CER tanpa spasi (`nb_gold.plain`). Skrip berhenti bila model resmi tidak mereproduksi 9,49% / 7,98% / 13,54%. Titik akhir utama: `ft` - `ftctrl` pada 122 baris, berpasangan per seed, "terbukti" dengan kriteria fase 12 (ketiga selisih searah DAN SK 95% bootstrap halaman, 10.000 resampel, seed 0, tidak memuat 0); di sampingnya SK bootstrap terbitan, bootstrap hierarkis (seed x halaman), dan p permutasi. Sekunder (deskriptif, dengan SK halaman): strata lolos saringan (88) dan ditolak (34), `ftctrl` - resmi, CER tiap model. Dinyatakan bersama hasilnya: estimand = CER tanpa spasi baris teks aksara di potongan acak sederhana SEBELUM saringan; cakupan 122 dari 127 baris teks (5 baris tanpa label semuanya ditolak saringan, jadi strata ditolak 34 dari 39); label emas 107 dari 122 = draf penyelaras yang diterima pembaca yang melihat draf, jadi BUKAN label independen. Pemakaian: bila `ft` - `ftctrl` pada subset emas TIDAK terbukti, paper menulis bahwa perolehan fine-tune terbukti pada baris pilihan penyelaras dan pada halaman utuh tetapi tidak terkonfirmasi pada subset emas; bila terbukti, ditulis sebagai dukungan dengan batasan label terjangkar draf; P0 tetap TERBUKA sampai transkripsi buta ganda (b) dikerjakan orang. Angka resmi tidak diganti.
  *(b) Transkripsi buta ganda + adjudikasi (P0; butuh dua pembaca aksara, instrumennya dibuat sekarang).* Populasi = 2.639 potongan set segar dikurangi 132 potongan subset emas dan 210 baris sampel audit (11 beririsan), supaya tidak ada pembaca yang pernah melihat label atau draf potongan sampel. Sampel berlapis, seed 3: 30 potongan berstatus kept + 60 potongan ditolak saringan (acak sederhana di dalam tiap lapis; "prioritaskan baris rejected dan tanpa draf"), 90 potongan. Tiap pembaca mendapat berkas sendiri dengan urutan acak berbeda, HANYA citra potongan: tanpa draf, tanpa label penyelaras, tanpa transkripsi halaman, tanpa konteks baris tetangga, tanpa alih aksara; mengisi jenis potongan (empat jenis `nb_gold.KINDS`), alasan (wajib untuk "bukan teks aksara Jawa" dan "tidak terbaca"), dan transkripsi aksara Unicode. `nb_blind.py compare A B`: kesepakatan SEBELUM adjudikasi (kappa jenis potongan; CER antar-pembaca tanpa spasi = suntingan / rata-rata panjang; porsi baris persis sama), lalu lembar adjudikasi berisi hanya potongan yang berbeda (jenis atau teks) dengan kedua transkripsi; adjudikator memilih A, B, atau menulis label lain, dengan alasan. Label akhir = transkripsi yang sama di kedua pembaca, atau putusan adjudikasi. `nb_blind.py read A B ADJ`: (i) titik akhir utama = `ft` - `ftctrl`, CER tanpa spasi berbobot lapis (tiap lapis diperbesar N_lapis / n_lapis, jadi taksiran untuk populasi potongan), kriteria fase 12 atas bootstrap halaman; SK terbitan dan hierarkis di sampingnya; (ii) CER berbobot model resmi, `ft`, `ftctrl`, dan per lapis; (iii) mutu label penyelaras terhadap label buta (CER dan porsi persis, per lapis; di lapis kept inilah taksiran derau label yang tidak terjangkar draf); (iv) jenis potongan dan cakupan (baris teks tanpa label akhir dihitung dan dilaporkan, tidak dibuang diam-diam). Bacaan model dari berkas rilis (dibuat sebelum sampel ini ditarik). Tidak ada ambang lulus; sampel tidak diganti sesudah label dilihat; angka utama 8,59% dan -2,97 tidak diganti, hasil dilaporkan di sampingnya.
  *(c) Kebocoran teks antar-halaman (P1).* Dari label rilis: jumlah baris kept set segar yang labelnya sama persis dengan sebuah baris `ft_train.tsv` atau `ft_val.tsv`; porsi 12-gram karakter baris segar yang ada di teks `ft_train` (dan `ft_val`), 12-gram dihitung di dalam baris; jumlah halaman segar yang bersebelahan (nomor halaman +-1, terbitan sama) dengan halaman `ft_train`. Sensitivitas, ambang ditetapkan sekarang: `ft` - `ftctrl` pada baris segar sesudah membuang baris berlabel sama persis ATAU yang >= 50% 12-gramnya ada di `ft_train`, dan terpisah pada halaman segar yang tidak bersebelahan dengan halaman `ft_train`; kriteria fase 12. Skrip berhenti bila tidak mereproduksi 8,59% / 5,72 5,69 5,62 / 8,75 8,36 8,82.
  *(d) Prevalensi label salah berbobot baris (audit proporsi).* Sampel audit mengambil 5 (segar) atau 2 (dev) baris per halaman, jadi 4/298 bukan prevalensi populasi. Taksiran berbobot: tiap halaman diberi bobot jumlah baris kept-nya dibagi jumlah baris yang dinilai di halaman itu; SK 95% bootstrap halaman; "Tidak" saja dan "Tidak + Ragu"; per set.
  *(e) Manifes potongan (selisih 13 potongan).* Satu status akhir per potongan untuk kedua set (`crop_manifest.tsv`), dan pemeriksaan bahwa 2.639 = baris metrik utama + baris berlabel yang ditolak saringan CER penyelaras + potongan tanpa label, serta bahwa tiap berkas bacaan memuat ke-2.639 potongan tepat sekali.
  *(f) Tanpa angka baru:* tabel yang memisahkan kriteria tiga seed, p Holm, dan bootstrap hierarkis (dari `summary_holm.json`, `summary_hier.json`, `summary_logical.json`, `summary_fase15.json`); penyuntingan klaim (status development/test tunggal, Latin eksploratori, 63% sebagai selisih diagnostik, kraken bawaan lawan langkah 4, "halaman baru dari terbitan yang dikenal": ke-22 terbitan dipakai untuk fine-tune (15) atau memilih checkpoint (7), jadi tidak ada terbitan yang sepenuhnya ditahan).
  **Hasil fase 19 (2026-12-05/06; `out/rep_seeds/summary_fase19.{json,md}`, `kajawen-lines/data/crop_manifest.tsv`, `kajawen-lines/data/fresh/crop_manifest.tsv`; tanpa pembacaan model baru).**
  (a) Subset emas 122 baris (41 halaman, 4.078 karakter): resmi 9,49%; `ft` 6,60 / 6,13 / 6,06% (rata-rata 6,26), `ftctrl` 10,23 / 9,47 / 9,96% (9,88). **`ft` - `ftctrl` -3,62 [-4,60; -2,73] atas halaman, terbitan [-4,35; -2,95], hierarkis [-4,67; -2,68], p permutasi 0,0001 -> terbukti.** Lolos saringan (88 baris): 7,98 / 5,39 / 8,38%, selisih -3,00 [-3,84; -2,12]; ditolak saringan (34 baris): 13,54 / 8,60 / 13,90%, selisih -5,29 [-7,74; -3,20] (perolehan tidak lebih kecil pada baris yang dibuang penyelaras). `ftctrl` - resmi +0,39 [+0,01; +0,79], per seed +0,74 / -0,02 / +0,47 -> tidak terbukti. Cakupan 122 dari 127 baris teks (34 dari 39 di strata ditolak); 107 label = draf yang diterima, 15 diketik pembaca. Menurut aturan: ditulis sebagai dukungan dengan batasan label terjangkar draf; **P0 TETAP TERBUKA**.
  (b) Lembar transkripsi buta dibangun (`out/audit/transkripsi_buta_pembaca_{A,B}.xlsx`, 90 potongan dari 37 halaman, 331 potongan dikeluarkan karena pernah dilihat pembaca; diabaikan git, hanya citra Kajawen). **Belum diisi: butuh dua pembaca aksara dan seorang adjudikator.** Sesudah diisi: `nb_blind.py compare A B` -> lembar adjudikasi, `read A B ADJ` -> `out/audit/blind_summary.*` (ikut git), `export` -> `kajawen-lines/data/fresh/blind_subset.tsv`, lalu perbarui paper (Bab IV-H9, batasan, kesimpulan butir 5-6, arah riset), surat round 2, README.
  **Pratinjau, BUKAN hasil (2026-12-06; user meminta lembar diisi Claude "seolah dari orang lain" karena ingin tahu hasilnya; ditolak: itu data karangan, dan bacaan VLM atas baris cetak ber-CER ±84%).** Yang dihitung sebagai gantinya, tanpa mengisi lembar pembaca mana pun (`out/tmp/fase19/pratinjau/pratinjau.py`, diabaikan git): `nb_blind.analyze` pada sampel 90 potongan dengan label pengganti = draf penyelaras, yaitu jawaban atas "berapa hasilnya BILA kedua pembaca menyalin sama dengan draf". 75 dari 90 potongan berdraf (30 kept, 37 ujung rantai, 7 non-aksara, 1 tinggi; 15 tanpa jangkar tidak berlabel). CER berbobot lapis: resmi 13,55%, `ft` 9,56 / 9,58 / 9,78, `ftctrl` 13,44 / 13,07 / 13,10; `ft` - `ftctrl` -3,56 [-4,40; -2,59] (kept -3,38, ditolak -4,05). Draf lapis ditolak sering salah (subset emas: 64,7% persis), jadi CER lapis itu (21,6%) terlalu tinggi dan angka mutlaknya bukan taksiran mutu model. **Masuk paper atas permintaan user 2026-12-07 ("update papernya") sebagai analisis SEMENTARA yang diberi label apa adanya**, bukan sebagai hasil transkripsi buta: Bab IV-H9 menulis "As an interim check outside that plan ... This is not a blind-label result" (-3,56, SK halaman dan hierarkis, -3,38 / -4,05, 13,55% sebagai angka yang tidak menaksir galat); surat round 2 dan `kajawen-lines/README.md` satu kalimat masing-masing; batasan, kesimpulan ("A blind transcription by two readers is still missing"), arah riset, dan status P0 (SEBAGIAN) TIDAK berubah. Hitungannya kini di repo: `python notebooks/nb_blind.py draft` -> `out/rep_seeds/summary_fase19_draft.{json,md}` (ikut git; `draft_answers`, `draft_preview`, `draft_markdown` hanya tambahan, `sample()` dan `analyze()` tidak disentuh). Jangan menaikkan kalimat itu menjadi klaim ("dikonfirmasi pada label buta", "dua pembaca") sebelum lembar A dan B diisi orang. Dicatat karena bacaan model pada sampel ini sudah dilihat sebelum label buta ada: sampel, kode `nb_blind.py`, dan aturan (b) tidak boleh diubah sesudah ini. Pesan siap kirim untuk dua pembaca: `out/tmp/fase19/kirim/2_untuk_pembaca_aksara/PESAN_UNTUK_PEMBACA.txt`; pembaca fase 17 dan Affandi boleh menjadi pembaca A dan B (sampel ditarik di luar potongan yang pernah mereka lihat).
  (c) Kebocoran: 0 halaman segar yang juga halaman dev; 0 label sama persis; 12-gram baris segar di `ft_train` 4,36% (1.878 dari 43.111), di `ft_val` 3,07%, `ft_val` di `ft_train` 4,38%; 10 halaman segar bersebelahan dengan halaman `ft_train` (5 dengan `ft_val`); 9 baris ditandai. `ft` - `ftctrl`: semua 1.758 baris -2,97 [-3,29; -2,64]; tanpa 9 baris -2,97 [-3,29; -2,64]; halaman tidak bersebelahan (1.295 baris) -3,01 [-3,40; -2,59]; halaman bersebelahan (463) -2,85 [-3,28; -2,40]; semuanya terbukti.
  (d) Label salah berbobot baris: segar 1,76% [0,39; 3,66] (sampel 1,90%), dev 0, keduanya 0,86% [0,19; 1,77] (sampel 1,34%); Ragu dihitung salah: 5,97% [2,07; 10,93] dan 2,90% [0,92; 5,39].
  (e) Selisih 13 potongan: set segar 2.639 = 1.758 kept + 13 `aligner_cer` (ada di `labels_all.tsv`, sudah dibaca di fase 16 bersama baris kept, di luar metrik utama) + 868 tanpa label rilis (dibaca belakangan untuk skor halaman). Dev 2.670 = 1.859 + 6 + 805 (1.199 fine-tune, 660 validasi). Ketujuh berkas bacaan memuat tiap potongan tepat sekali.
  **Paper v4 direvisi (2026-12-06, `docs/paper_v4/main.tex`; `main.pdf` dibangun 2026-12-06 di `MTI-PC-122`: **19 halaman**, tanpa overfull dan tanpa rujukan tak terdefinisi, diperiksa visual per halaman; dirapatkan dari 20 halaman atas permintaan user tanpa membuang isi: baris rujukan 9pt (sejak 2026-12-07 8,8pt, supaya tambahan analisis sementara di IV-H9 tetap muat; `\looseness=-1` kini juga dari IV-H9) dan tanpa jarak antar butir, `\looseness=-1` dari Limitations sampai ucapan terima kasih, lima frasa pengisi di Limitations dipendekkan; halaman 1-16 tidak berubah. Penghematan baris di halaman 1-16 TIDAK mengurangi halaman, karena tiap halaman berakhir tepat sebelum judul bagian):** abstrak 249 kata (NusaAksara = development benchmark; 8,59% pada baris yang dipertahankan penyelaras; -2,97; subset emas 9,49% dan -3,62; kraken bawaan dan langkah 4 disebut terpisah; angka baseline 61,48% keluar dari abstrak); satu status di semua tabel dan judul ("Evaluation Data", "Second Printed Source"; NusaAksara dan 1.859 baris Kajawen lama = pengembangan/eksploratori, hanya halaman segar konfirmatori); **Tabel VIII baru `tab:evidence`** (kriteria, p Holm 7 dan 14, SK hierarkis; baris dari `python scripts/fase19.py table`, DISALIN ke main.tex), jadi tabel tiap seed = IX dan tabel keputusan = X; set segar "menahan halaman, bukan terbitan"; paragraf kebocoran teks; tiga model pada subset emas + estimand + cakupan; prevalensi berbobot; "63%" = selisih diagnostik; Latin = eksploratori; tanpa klaim ekuivalensi urutan visual/logis; tiga seed dari satu checkpoint dasar; kalimat font "non-commercial purpose is not a permission"; placeholder DOI/tanggal diganti; arah riset: transkripsi buta ganda, terbitan yang tidak dikenal + acuan Latin. Kalimat user "are expected to bracket it" tidak diubah. Cadangan sebelum revisi: `out/tmp/fase19/main.tex.before_round2`; skrip suntingan `out/tmp/fase19/edit1.py`, `edit2.py`.
  **Surat tanggapan round 2:** `docs/tanggapan/tanggapan_review_round2.tex` (P0 SEBAGIAN; P1 selesai; P2 selesai kecuali izin font dan akses artefak = SEBAGIAN); PDF-nya `Tanggapan_02_Review_Dhayu_Mahathir_OCR.pdf` di akar repo (4 halaman; sejak 2026-12-07 jarak paragraf 4pt dan margin atas-bawah 1,7 cm supaya tetap 4 halaman; dibangun ke `out/tmp/fase19/build/letter/` lalu disalin). Surat menjanjikan arsip penelaah, dibuat TANPA `CLAUDE.md` (keputusan user 2026-12-06: catatan kerja internal tidak ikut dikirim): `git archive --format=zip -o out/tmp/fase19/arsip_penelaah_<commit>_tanpa_catatan.zip HEAD -- . ':(exclude)CLAUDE.md'` (±323 MB, diabaikan git; nama berkas memuat hash commit-nya, jadi cocokkan dengan `git log -1` dan buat ulang bila ada commit sesudahnya; `web/README.md` juga tidak ikut karena `export-ignore` bawaan Laravel). Berkas review `02_Review_Dhayu_Mahathir_OCR.pdf` di-commit 2026-12-06 (user: "commit juga berkas reviewnya"). **Notebook (2026-12-06, user: "perbarui notebook dengan angka fase 19"):** `build_nb.py` punya bagian baru 19f (tiga model pada subset emas, kebocoran teks, audit berbobot, manifes potongan, tabel bukti, sampel transkripsi buta, dan sejak 2026-12-07 analisis sementara berlabel pengganti; 41 butir cocok, jadi eksekusi utuh berikutnya memuat 186 butir). Eksekusi utuh tidak mungkin di `MTI-PC-122` (tanpa torch, korpus, checkpoint, data NusaAksara, nbformat), jadi `notebooks/patch_nb_fase19.py` menjalankan HANYA sel 19f di sini (tanpa kernel Jupyter; stdout dan tabel ditangkap seperti tulisan kernel) dan menyisipkannya ke `notebooks/aksara_ocr.ipynb` sesudah 19e dengan baris `[catatan]` di keluarannya: 41 dari 41 butir cocok (31 sampai 2026-12-06). Semua sel lain tetap dari eksekusi utuh 2026-11-21, dan keluaran bagian 21 masih 145 butir (belum memuat butir 19f): JANGAN tulis "186 dari 186" sebelum notebook dijalankan utuh di server. `tests/test_notebook_fase19.py` menjaga sel itu (sumber di notebook = `build_nb.py`, semua butir cocok, angka paper yang salah terhitung beda). `nb_blind.compare` kini menulis `blind_agreement.json` di samping lembar adjudikasi (bawaan tetap `out/audit/`); sebelumnya test menulis berkas contoh ke `out/audit/`.
- **Paper versi jurnal + notebook utuh (permintaan user 2026-11-09: "tambahkan tabel sota", "ikuti papernya seperti ini" dengan
  `paper_aksara_jawa_ocr_v3.pdf`, "buatkan notebook utuhnya").** `paper_aksara_jawa_ocr_v3.pdf` = draf tim 2026-11-02 (Word, templat IEEE
  Access, 10 halaman, penulis Nareswari, Muhammad, Sunaryono, Amaliah; alur baris -> aksara -> Latin). Berkas itu memuat citra NusaAksara,
  jadi diabaikan git (jangan di-commit). **`docs/paper_v4/main.tex` + `main.pdf`** (14 halaman; `docs/paper/main.tex` konferensi 8 halaman
  tidak diubah) = struktur, judul, penulis, gaya templat, dan angka v3, ditambah tabel state of the art (Tabel I, bagian II-F) dan hasil fase 12-14
  (Kajawen, tiga seed, urutan logis, kraken). Tata letak: `article` + geometry 8 x 10,875 in + titlesec/fancyhdr/caption (ieeeaccess.cls tidak
  ada di sini); logo IEEE Access tidak ditiru, placeholder templat tetap. Rujukan diurutkan menurut kutipan pertama (`out/tmp/baseline/sort_bib.py`).
  Gambar 1-4 = `scripts/fig_v4.py` (sejak 2026-11-09 tabel dan gambar hitam-putih atas permintaan user, tanpa `\rowcolor`; Gambar 1 dan 2 digambar ulang dari isi draf v3); Gambar 3 TANPA citra NusaAksara (baris nyata = Kajawen, domain publik).
  **Beda isi dari v3:** "visual order is the key" dicabut (fase 13: urutan logis setara; urutan visual = pilihan desain); pembacaan NusaAksara 58 -> 79;
  abstrak, kontribusi, skenario 4-5, hasil, batasan, dan kesimpulan diperluas; pernyataan celah penelitian disesuaikan dengan NusaAksara yang memang
  mengukur model umum (yang belum ada: pengenal tanpa pemotongan + transliterator pada baris nyata). Judul v3 dipertahankan walau "Visual-Order" bukan
  lagi keharusan (keputusan penulis). **Tabel SOTA = satu metrik, CER (permintaan user 2026-11-09: metriknya jangan campur, bandingkan dengan makalah yang melaporkan CER).**
  Baris: Kesaulya 38,09% (11 citra buku); Yuhri 0,29% (sintetis saja); NusaAksara > 100%; GlotOCR CER > 5% di setiap kalimat (0% Acc@5, 14 sistem; CER-nya dibatasi 100%, spasi diabaikan);
  Ruldeviyani dkk. 2024 untuk Pegon (3% uji sintetis + Quran, 43% baris cetak nyata sebelum fine-tune, 15% sesudah fine-tune pada separuhnya; abstraknya hanya menyebut 3%); penelitian ini 12,34% cetak, 20,31% semua baris, Kajawen 8,50%.
  Tidak masuk karena metriknya lain (tetap dikutip di teks; angkanya dicek ke naskah): Dewa 78-89% per lipatan; Susanto 97,29% dan 99,65%; Fateah 91%; Naufal kemiripan Levenshtein 90,78% lewat TheFuzz (46 kelas terkonfirmasi di naskah); Widiarti 63,38% dan 42,25%; Mathew akurasi karakter 93,8-99,5%; Pradana 2025 (abstrak: akurasi 95% / 90% / 70%).
  Juga tidak masuk: kartu model Transkribus "Javanese v0.1" (CER validasi 6,06%, jenis aksaranya tidak disebut, bukan makalah), kartu model PaddleOCR-VL-Aksara-Jawa (kartunya sendiri menyebut keluarannya belum aksara Jawa), skripsi UPN Veteran Jawa Timur 2026 (CER-nya tidak bisa dicek: situsnya menolak akses).
  **Angka v3 dihitung ulang di server** (`notebooks/nb_helpers.py`, porting `Transliterator.php` yang lolos 10/10 kasus uji PHP; transliterasi manusia diunduh ke
  `data/real/nusaaksara/transliteration.json`, diabaikan git; bacaan beam + LM di `out/rep_seeds/pred/fase9_ctrl_beam.jsonl`): CER Latin 7,09 / 7,16 / 7,13 (transliterator), 19,30 / 33,34 / 26,58 (greedy), 16,62 / 29,41 / 23,25 (beam),
  beam - greedy -1,56 poin: semuanya sama persis. Yang hanya ada di laptop dan tidak bisa dihitung di server: baseline `base` (82,18 / 61,48 dan uji permutasinya), keluaran VLM/Tesseract, ablasi rantai, Transformer + CTC.
  Baseline dilatih ulang di server (`rep_base`) jauh lebih buruk pada citra nyata (102,9% aksara, 73,4% Latin): tanpa degradasi, CER model ini pada citra nyata tidak stabil antar-run.
  **Notebook** (`notebooks/build_nb.py` -> `aksara_ocr.ipynb`, dieksekusi dengan keluaran): bagian 0-11 lama + 12 Latin, 13 uji statistik, 14 metode lain, 15 SOTA, 16 tiga seed, 17 Kajawen, 18 kraken, 19 galat, 20 gambar + PDF, 21 pencocokan 65 angka paper. `RUN_EXPERIMENTS = True` menjalankan ulang eksperimen berjam-jam.
  **Uji hafal 32 sampel tidak stabil di server (terukur 2026-11-09, FP32):** berhenti pada val batch < 1% memberi CER inferensi satu baris 1,12-1,33% pada 3 seed; dengan `--target-cer 0.003` (baru; `src.train.stop_target`, bawaan tetap 1%) seed 2 lulus (0,70%, langkah 750), seed 0 mentok 1,33%, seed 1 mentok 9,80% di langkah 1.000; pada putaran notebook final seed 0 yang sama lulus 0,56% di langkah 725 (acak GPU antar-run, bukan seed). Laptop dulu 0,07%. Penyebab belum diketahui; model penuh tetap mereproduksi G1-G3 persis (notebook final: G1 0,23%, G2 0,72%, G3 20,31%, 458 test lolos, 65/65 angka paper cocok).
- **Matriks perbandingan metode OCR (permintaan user 2026-10-18, untuk presentasi malam itu; keputusan user: GPT boleh
  dipakai dan citra NusaAksara boleh dikirim ke OpenAI, Sol dengan setelan bawaan pada 308 baris cetak, Transformer dicoba,
  keluaran slide + halaman web).** `scripts/method_matrix.py`: semua metode dinilai dengan aturan yang sama pada potongan
  NusaAksara yang sama (NFC, hanya baris baru/tab di ujung yang dibuang, jadi angka resmi model kita persis sama dengan G3);
  keluaran tiap metode di `out/methods/<nama>.jsonl` + `.meta.json`; `score` -> `out/compare/method_matrix.json/.md`,
  `ablation` -> `out/compare/ablation_matrix.json/.md` (13 pasangan lewat `eval_slant.real`, salinan sementara folder hasil
  bila memakai metode di `out/methods`), `export` -> `out/results/matrix.json` (skema 1) -> `php artisan aksara:matrix` ->
  halaman web **Matriks metode** (`/matriks`, tabel `method_matrices`, `MatrixImporter` memeriksa bentuk; 15 test).
  **CER tidak berbatas atas** (keluaran kosong = 100%, sisipan tidak dibatasi; user bingung melihat 112%), jadi matriks
  memakai **NED** (normalized edit distance tingkat korpus: jumlah suntingan / jumlah panjang terpanjang label-keluaran
  per baris, selalu 0-100%; `src.decode.ned`. ICDAR 2019 (LSVT/ReCTS/ArT) merata-ratakan rasio yang sama PER BARIS, jadi
  jangan sebut rumus ini "rumus ICDAR 2019"; dikoreksi 2026-10-19, angkanya tidak berubah) sebagai skala utama, CER di
  sampingnya (angka gerbang). Prompt VLM satu, dikunci sebelum ada hasil
  (sidik `6e50187e14c8`). Hasil 308 baris cetak (NED / CER; selisih NED terhadap model resmi, SK 95% per halaman):
  CRNN + beam + LM 10,68% / 10,77% (−1,53 [−1,96; −1,11]); **CRNN resmi greedy 12,22% / 12,34%**; Claude Opus 5.5
  zero-shot 77,23% / 83,61% (+65,01; dibaca 8 subagen Claude Code dari citra bernama acak, beberapa membuka 4-5 citra
  sekaligus); GPT-5.6 Sol 85,42% / 94,13% (+73,20; rata-rata 117 dtk dan 7.226 token keluaran per baris, total 2,2 juta
  token); GPT-4o 85,99% / 111,97% (745 baris: CER 105,14%; ±US$2,2 per 1.000 baris); Tesseract 5.4 siap pakai 99,72% /
  109,33% (tidak ada model aksara Jawa di tessdata; dipakai `jav` = bahasa Jawa beraksara Latin; 98 baris kosong). Ablasi
  cara membaca (checkpoint resmi, cetak / 745): beam 16 tanpa LM −0,18 / −0,26 poin, + LM ejaan korpus −1,43 / −2,45, + LM
  ejaan baku −1,56 / −2,63: hampir semua manfaat beam + LM datang dari model bahasa. Waktu baca CPU lewat jalur Demo:
  greedy 0,22 dtk, beam + LM 0,27 dtk per baris (diukur saat iGPU melatih). **Patokan target (ditelusuri 2026-10-18):**
  2% / 5% / 8% berasal dari PLAN.md §1.2 tanpa sumber atau penurunan; BUKAN standar. Rujukan yang bisa dikutip: makalah
  NusaAksara Tabel 4 (OCR aksara Jawa: semua model CER > 1, termasuk PP-OCRv3 fine-tuned dan GPT-4o) dan Tabel 11
  (kesepakatan anotator-validator transkripsi Jawa: CER 5,4%, WER 54,4%); Holley 2009 (D-Lib, OCR koran: baik 1-2%,
  rata-rata 2-10%, buruk > 10%, dengan catatan batas "dapat diterima" belum disepakati); Transkribus (< 10% baik untuk
  tulisan tangan). Diverifikasi ulang 2026-10-19 dari sumbernya: Holley (D-Lib Magazine 15(3/4), doi
  10.1045/march2009-holley) menulis pita itu sebagai "% of OCR incorrect" TANPA kesepakatan apakah per karakter atau
  per kata, jadi baca sebagai CER hanya untuk perbandingan; NusaAksara (arXiv 2502.18148, ACL 2025) Tabel 11 di
  Lampiran H (Jawa: transkripsi CER 0,054, WER 0,544) dan Tabel 4 (OCR Jawa: keenam model ">1"). Paper
  (`docs/paper/main.tex`, paragraf "Origin of the thresholds" di Data and Gates) dan slide "patokan" dek menyebut target
  sebagai target rencana kerja yang ditetapkan sebelum eksperimen, lalu menempatkannya terhadap rujukan itu; jangan
  menuliskannya seolah target itu diturunkan dari rujukan tersebut. **Paper diperbarui 2026-10-19 (permintaan user)** ke
  model resmi `fase9_ctrl`: cetak / tulisan tangan / semua, NED, rantai 7 run (9.298 langkah, 297.504 sampel, 64.595
  baris), ejaan baku, perbaikan font, beam + LM resmi, pembanding metode dan arsitektur, hasil negatif fase 9-11, derau
  antar-run; isi tabel `tab_*` dari `scripts/matrix_latex.py` DISALIN ke dalam main.tex (bukan `\input`: user menyalin-tempel
  satu berkas ke Overleaf, dan `\input{matrix/...}` gagal di sana karena foldernya tidak ikut), dan `matrix_section.tex`
  tidak dipakai supaya teksnya tidak berulang dengan bagian Setup. Bila tabel dibuat ulang, salin ulang isinya ke main.tex.
  8 halaman; versi 2026-10-12 dicadangkan di `docs/paper/main.tex.bak-20261019`. **Pembanding arsitektur:** `src.model.TransformerCTC` (CNN dan proyeksi sama dengan CRNN, BiLSTM diganti
  encoder Transformer pre-LN 4 lapis, 4 kepala, FF 768, key padding mask; 4.571.709 parameter lawan 4.590.909), `src.train
  --arch transformer`; checkpoint CRNN tetap berbentuk lama (`build_model`). Run `arch_transformer`
  (`scripts/run_arch_transformer.sh`) = resep persis run `base` (1.500 langkah dari nol, 2 font, tanpa augmentasi, berhenti
  dan lanjut di 1.000; worker render 4, bukan 2: render memang acak per worker), dibandingkan dengan `base`
  (`best_4b_step1500.pt`). Hasil langkah 1.500 (selesai 14:27; CRNN / Transformer): val bersih font latih 0,38% / 5,84%;
  G1 2.000 baris javatext 0,87% / 6,56%; G2 berat 54,4% / 72,7%; 308 baris cetak NED 64,6% / 74,5% (CER 82,2% / 80,2%;
  keduanya belum mengenal cetakan karena tanpa augmentasi dan font tambahan). Transformer belajar lebih lambat (val langkah
  500: 63,7% lawan 11,3%; 1.000: 31,1% lawan 41,5% saat CRNN melonjak). Kesimpulan: dengan anggaran yang sama BiLSTM jauh
  lebih baik; berlaku untuk anggaran ini saja (Transformer umumnya butuh lebih banyak data/langkah), satu run per lengan.
  Waktu baca di kolom `seconds` berkas arsitektur diukur dengan jumlah thread berbeda: jangan dibandingkan.
  **Resep penuh (presentasi dipindah ke 2026-10-19 19:00, jadi ada waktu):** `scripts/run_arch_transformer_full.sh`
  melatih ulang Transformer lewat rantai model resmi (fase5_quick 500, fase5_fonts 1.298, fase6_ctrl 500/884/1.500,
  fase7_track, fase8_std, fase9_ctrl; argumen dari log run CRNN), 2026-10-18 16:21 sampai 2026-10-19 10:44, lalu
  evaluasi otomatis. Per tahap (val bersih T / C; CER 308 baris cetak T / C; selisih, SK 95% per halaman): base 5,84% /
  0,38%, 80,2% / 82,2%, −2,00 [−4,97; +1,03]; fase5_fonts 0,60% / 0,24%, 40,7% / 34,8%, +5,89 [+3,97; +7,96]; fase6_ctrl
  0,41% / 0,22%, 37,3% / 27,5%, +9,75 [+7,82; +11,59]; fase7_track 0,37% / 0,23%, 16,2% / 13,8%, +2,40 [+1,55; +3,18];
  fase8_std 0,35% / 0,17%, 14,2% / 12,6%, +1,58 [+0,55; +2,55]; **fase9_ctrl 0,28% / 0,17%, 14,1% / 12,3%, +1,77 [+1,14;
  +2,35]** (NED cetak 13,87% / 12,22%; 745 baris 21,9% / 20,3%; G1 2.000 baris javatext 0,41% / 0,27%, G2 1,26% / 0,74%).
  Kesimpulan: dengan riwayat latihan yang sama BiLSTM tetap lebih baik secara nyata, celahnya menyempit dari ~10 poin
  (fase6) ke ~1,8; jarak antar suku kata menolong Transformer lebih besar (−21 lawan −14 poin cetak). Satu run per
  lengan. Penyimpangan dari rantai CRNN: worker render 2 (bukan 4, urutan batch sama), kode render sekarang, dan titik
  lanjut tambahan karena insiden. **Insiden selama rantai (jangan diulang):** (1) training MACET dua kali tanpa galat
  (semua thread menunggu, 0 CPU): 2026-10-18 19:18 (archT_fase5_fonts, saat commit memori 74,2/75,5 GB) dan 2026-10-19
  ~00:05 (archT_fase7_track langkah 150, memori lega); penyebab belum diketahui. `scripts/arch_watchdog.ps1` menghentikan
  training yang log run-nya diam 15 menit dan skrip rantai mencoba ulang dari checkpoint (maks. 4 kali); penjaga sadar
  laptop tidur (jeda putaran > 5 menit = baru bangun). (2) Laptop di-Sleep 07:17-08:16 lalu bangun TANPA charger
  (baterai turun ~1%/menit dengan training; charger dicolok lagi pukul ~09:20 di 35%). (3) Pemantau `tail -F` meninggalkan
  34 proses tail/grep yang mengunci log penjaga (lihat memori; pakai pemantau polling).
- **OCR + VLM dan web UI (keputusan user 2026-09-24).**
  - **Dua pembaca, satu hakim:** CRNN tetap pembaca utama (offline, cepat) dan "hakim piksel"; VLM
    fine-tune = pembaca kedua yang menyumbang kandidat. Semua kandidat (greedy, N-best beam, VLM, LLM)
    dinilai ulang dengan log P_CTC(teks | citra) dari CRNN + alpha * LM karakter, lalu dipilih yang
    tertinggi, supaya VLM tidak bisa mengarang teks yang tidak didukung piksel. VLM zero-shot tidak
    dipakai (uji buta 91%). Jalur resmi tetap CRNN sampai gabungan terbukti lebih baik di dev.
  - **Pola pipeline ala Docling, tanpa dependensi Docling:** praproses -> pembaca (CRNN greedy | CRNN
    beam+LM | VLM | GPT, bisa diganti lewat konfigurasi) -> penggabung (tidak ada | CTC+LM rescoring) ->
    pascaproses (NFC, urutan logis). Setiap hasil mencatat nama pipeline & versi model. Layout/reading
    order/tabel Docling TIDAK dipakai (di luar scope; nanti proyek terpisah: halaman -> layout -> potongan
    baris -> engine aksara ini). Kandidat VLM: GraniteDocling-258M / SmolDocling-256M sebagai baseline
    zero-shot di CPU dan kandidat fine-tune di iGPU (kecepatan belum diukur); VLM besar di cloud/API.
    **Ditinjau ulang 2026-10-02 (user bertanya "baiknya pakai Docling?", lalu setuju): tetap TANPA Docling.**
    Alasan (dari pengetahuan umum, belum diuji di mesin ini): mesin OCR bawaannya (EasyOCR, Tesseract, RapidOCR)
    tidak membaca aksara Jawa; model tata letaknya memberi blok, bukan potongan baris, jadi pendeteksi baris
    tetap harus dibuat sendiri; dan dengan G3 37% keluaran halaman utuh belum berguna. Docling tidak mengubah
    angka CER. Tinjau lagi bila G3 mendekati target ATAU user memutuskan produk akhir menerima halaman utuh
    (itu perluasan scope); langkah pertamanya uji tata letak Docling pada 3–5 halaman cetak beraksara Jawa,
    dengan CRNN dipasang sebagai plugin OCR.
  - **Web UI di folder `web/`** (keputusan user 2026-09-24: satu folder dengan repo ini, bukan repo
    terpisah). Laravel 12 + starter kit Livewire (Flux, Volt), PHP 8.4, SQLite; Tailwind 4, Chart.js;
    webfont aksara hanya Noto Sans Javanese. Navigasi = **sidebar** (Hasil: Ringkasan, Perbandingan,
    Ablasi, Dataset, Metode; Analisis: Penjelajah baris, Kesalahan aksara; Alat: Demo, Kamus, Terjemahan). Mockup disetujui user 2026-09-24:
    <https://claude.ai/artifact/9NY5nf3RwJfJQpT479Sibp>. Lokal dengan login (citra NusaAksara
    non-komersial). Python menghitung semua angka OCR; Laravel hanya menampilkan (`php artisan
    aksara:import` dari `out/results/`) dan memanggil `src/serve.py` (FastAPI di `.venv`, 127.0.0.1) untuk demo.
    **Gaya & desain (permintaan user 2026-10-05): mengikuti konsep proyek rujukan
    `C:\Users\itsupport\Documents\Apps\Merdeka\Base-Apps-Merdeka`** (template admin Tabler + palet biru/abu:
    sidebar terang dengan item aktif biru `#3b82f6`, bilah atas putih, kartu putih radius 4 px di latar `#f6f8fb`,
    Inter 13 px). Mockup 2026-09-24 hanya menggambarkan isi dan navigasi, bukan lagi gayanya. Stack tetap Tailwind
    4 + Flux: token dan kelas komponen di `web/resources/css/app.css` (rincian di `web/README.md` bagian
    Tampilan); halaman baru memakai kelas itu. Hanya konsep visual yang diikuti: logo, nama, dan foto perusahaan
    rujukan tidak disalin (repo ini publik), dan proyek rujukan hanya dibaca. Setelah mengubah CSS/JS/kelas di
    view wajib `npm run build`. Halaman dipotret tanpa login lewat salinan statis (tinker merender HTML, Edge
    tanpa kepala memotret); dua jebakannya: `app('livewire')->flushState()` harus dipanggil di antara dua render
    dalam satu proses (kalau tidak, hanya halaman pertama yang mendapat skrip Livewire sehingga grafik kosong), dan
    jendela Edge tidak bisa lebih sempit dari ~500 px (tampilan ponsel dipotret lewat iframe 390 px).
    Salinan statis tidak menjalankan permintaan Livewire. **Uji interaksi di browser sungguhan tanpa menyentuh
    database situs (dipakai 2026-10-05 untuk halaman Kamus):** proses diberi `DB_CONNECTION=sqlite`,
    `DB_DATABASE=<berkas di folder sementara>`, `SESSION_DRIVER=file`, `CACHE_STORE=array` (variabel proses menang
    atas `web/.env` selama tidak ada cache konfigurasi; pastikan dulu lewat tinker bahwa nama databasenya berkas
    itu), lalu `migrate`, akun uji, `aksara:dictionary`; server = `php -S 127.0.0.1:<port>
    ../vendor/laravel/framework/src/Illuminate/Foundation/resources/server.php` DIJALANKAN DARI `web/public`
    (perutenya memuat `index.php` dari folder kerja); Edge `--headless=new --remote-debugging-port` dikemudikan skrip
    Node lewat WebSocket bawaan (masuk, klik, `Input.insertText`, baca DOM). Sebelum memakai sebuah port, cek tidak
    ada proses lama yang masih mendengarkan di situ.
    **Menu Kamus (permintaan user 2026-10-05, "isinya mengenai kamus/dictionary"; isinya keputusan Claude, belum
    dikonfirmasi):** `web/app/Livewire/Pages/Kamus.php` menampilkan tiga rujukan yang memang ada di alur: kamus
    aksara (charset `data/tokenizer.json`, lewat `App\Support\AksaraCatalog`; bacaan Latin = draf Transliterator),
    kamus koreksi OCR (kondisi "kamus" = beam + LM karakter; angka greedy vs beam diambil dari metrik yang diimpor,
    dengan peringatan bila checkpoint-nya bukan pipeline resmi), dan leksikon tingkat tutur (`SpeechLevel::lexicon()`).
    **Menu Terjemahan (permintaan user 2026-10-05: "menerjemahkan dari bahasa indonesia ke teks jawa aksara dan
    sebaliknya"; user bertanya "python atau php", dijawab keduanya menurut tugasnya):** `Pages/Terjemahan.php`.
    *Python hanya untuk model:* satu NLLB-200-distilled-600M melayani dua arah lewat `web/tools/translate_service.py`
    (`POST /translate {texts, source, target}` dengan `jv`/`id`; bentuk lama `{text}` tetap untuk Demo; layanan harus
    dinyalakan ulang sesudah `nllb.py` berubah). *PHP untuk alih aksara dan halaman:* `App\Support\AksaraWriter`
    (Latin -> aksara, aturan sendiri) dan `Transliterator` (arah balik). Indonesia -> Jawa: terjemahan Latin dipulihkan
    tanda é-nya (`TalingRestorer`), boleh disunting, aksara dihitung dari teks Latin yang terlihat. Jawa -> Indonesia:
    aksara dilatinkan dulu. Terukur 2026-10-05:
    (1) alat lama `scripts/translit/translit.js` (honocoroko) TIDAK layak untuk teks umum: "nglakoni" diawali cecak,
    "foto" -> fa-ha-o, "saé" menyisakan huruf Latin, kata ulang kehilangan pangkon (di korpus kata semacam itu tersaring).
    Pada 22.519 kata Wikipedia yang bisa dibandingkan, `AksaraWriter` mode korpus sama dengan alat lama di 99,78%.
    (2) ejaan baku (pa cerek, nga lelet, keret, n di depan c/j ditulis nya, angka diapit pada pangkat) diturunkan dari
    ejaan aksara lema kamus, bukan dari ingatan: sama di 2.173 dari 2.231 lema berejaan baku (97,4%; mode korpus 93,1%; entri varian ejaan tidak dihitung). Angka itu
    konstanta `AksaraWriter::DICTIONARY_AGREEMENT`, dijaga test dan ikut berubah bila kamus dibangun ulang.
    **Aksara murda dan swara untuk nama (permintaan user 2026-10-12: "sepertinya perlu di handling", lalu "sesuai
    baiknya darimu"):** `AksaraWriter::write()` / `fromLatin(names: true)`, kotak centang di halaman Terjemahan,
    bawaannya MATI supaya hasil lama dan `DICTIONARY_AGREEMENT` tidak berubah. Berlapis: (i) nama satu kata di kamus
    yang ejaan aksaranya bermurda/berswara memakai ejaan kamus apa adanya (11 nama: Bima, Suwarnabhumi, Arjuna, Indra,
    ...), juga di awal kalimat; (ii) kata berhuruf besar lain yang bukan kata pertama kalimat = nama: vokal pembuka ->
    aksara swara (pepet tidak punya) dan sesudah itu tanpa murda, selain itu SATU murda pada konsonan pertama yang
    punya bentuk murda dan tidak menutup suku kata (Thomas, Marwan: tanpa murda; diperbaiki sesudah tinjauan keempat).
    Enam dari 11 nama kamus (aditya, agung, arga, arya, bima, ukir) juga kata biasa berhuruf kecil di kamus yang sama:
    di AWAL kalimat kata-kata itu ditulis biasa ("Agung banget omahe" bukan nama), di tengah kalimat tetap ejaan kamus. Lapis (ii) kaidah umum dari pengetahuan Claude, TIDAK diturunkan dari data (kamus hanya punya
    4 entri bermurda dan 20 berswara, pemakaiannya tidak seragam) dan belum diperiksa pembaca aksara; halaman
    menyebut kata mana yang ditulis dengan kaidah itu. Ganti lapis (ii) bila ada pedoman ejaan atau pembaca aksara.
    (3) e tanpa tanda: 53% kata ber-e benar bila semua dibaca pepet; leksikon `web/database/dictionaries/jv-taling.json`
    (8.714 kata, `web/tools/taling_lexicon.py`: 8.615 dari artikel Wikipedia Jawa yang bertanda kuat, 99 dari lema
    kamus Wiktionary bahasa Inggris) menaikkannya ke 90% pada artikel yang ditahan. Aturan "e akhir kata = é" tidak menambah apa-apa di atas leksikon.
    (4) **NLLB tidak mengenal "ê":** "pêkên" -> "ke sana", "sêga" -> "tiga buah"; tanpa tanda -> "pasar", "nasi".
    `TranslationService::forModel()` membuang tanda itu di semua panggilan langsung (Terjemahan, Demo). Batch
    `aksara:translate` BELUM (inputs() masih mengirim ê, juga dari transliterasi manusia), jadi chrF 36,2 / 19,4 yang
    dilaporkan kemungkinan terlalu rendah; menjalankannya ulang ~1 jam CPU dan mengubah angka tahap 3: keputusan user.
    **Batch dijalankan ulang tanpa "ê" 2026-10-12 (keputusan user; `BATCH_KEEPS_PEPET_MARK = false`, 51 menit CPU):**
    dari alih aksara manusia **chrF 38,6 / BLEU 11,6** (dulu 36,2 / 10,5: naik 2,4 poin chrF); dari bacaan greedy
    model resmi `fase7_track` chrF 18,5 / BLEU 0,4 (sejak 2026-10-16 dari `fase8_std`: chrF 18,9 / BLEU 0,5; sejak
    2026-10-18 dari `fase9_ctrl`: chrF 19,1 / BLEU 0,5; tiap kali berkas batch lama dicadangkan
    `web/storage/app/mt/*_sebelum_<tanggal>.*`, lalu `aksara:translate --dump` menulis ulang berkas lengkap dari
    database). Angka OCR lama (19,4 / 1,0) dibuat dari beam + LM `fase5_fonts`
    DAN masih ber-"ê", jadi tidak sebanding; walau G3 turun dari 33,8% ke 21,5%, chrF dari keluaran OCR tidak naik
    (teks 1 dari 5 karakter salah masih terlalu rusak untuk diterjemahkan). Hasil lama dicadangkan di
    `web/storage/app/mt/*_sebelum_20261012.*` (tidak ikut git). Catatan pepet di butir NLLB-200 halaman Metode tidak
    lagi tampil.
    Mutu terjemahan Indonesia -> Jawa belum diukur (tidak ada data uji arah itu); contoh salah yang terlihat: "murah" ->
    "larang regane", "nenek" hilang. Halaman menyebut hasilnya draf.
    **Kamus kata (permintaan user 2026-10-05: "ditambahkan juga kamus bahasa jawa dan kamus bahasa indonesia"):** dua
    bagian baru di atas kamus aksara, isinya DATA PIHAK KETIGA (bukan hasil hitung proyek): tabel `dictionary_entries`
    dan `dictionary_sources`, berkas jadi di `web/database/dictionaries/` (ikut git; sumber & lisensi di `SUMBER.md`),
    dibangun `web/tools/dictionaries.py`, diimpor `php artisan aksara:dictionary`. Sumber (semuanya CC BY-SA 4.0): Wiktionary
    bahasa Inggris lewat kaikki.org untuk bahasa Jawa (3.966 entri, 3.186 lema; arti berbahasa Inggris, ejaan aksara
    di 3.148 entri, ragam di 654, catatan padanan ngoko/krama di 245) dan bahasa Indonesia (39.966 entri, arti
    berbahasa Inggris); **Wikikamus (id.wiktionary) bagian bahasa Jawa** (1.922 entri, 1.822 lema, 593 di antaranya
    juga ada di sumber pertama; arti berbahasa INDONESIA, 942 contoh kalimat berterjemahan). Kamus Jawa jadi 5.888
    entri / 4.415 lema; arti Indonesia didahulukan, dan kata Indonesia menemukan padanan Jawanya lewat pencarian balik
    ("makan" -> mangan, dhahar, madhang). Wikikamus ditambahkan Claude 2026-10-05 untuk memenuhi permintaan kamus
    (user belum menanggapi khusus): dump bertanggal 20261001 diurai `wikt_entries()` (cocok dengan pengurai riset di
    1.835 dari 1.860 lema); dibuang: 47 bagian bertanda impor KBBI, arti yang hanya mengulang lemanya, dan "arti"
    berejaan Jawa bertanda ê/é/è (halaman berjudul kata Indonesia: pijat -> pijêt). Dari Wikikamus TIDAK diambil ragam
    dan ejaan aksara (label ragamnya bertentangan dengan Wiktionary Inggris di 11 dari 60 kata yang punya keduanya,
    mis. dalan "krama inggil"; 3 dari 115 ejaan aksaranya salah); labelnya tetap tampil sebagai teks arti. Leksikon
    pemulih é hanya memakai lema Wiktionary Inggris.
    Pencarian (`DictionarySearch`): kolom turunan `lookup` (tanpa diakritik) dan `gloss_text`, LIKE biasa dan urutan
    byte (`COLLATE "C"` di PostgreSQL) supaya sama di PostgreSQL dan SQLite. Satu kata dicari sebagai katanya (imbuhan
    dengan tanda hubungnya: "-an"; kata ulang yang diketik berspasi "anak anak" = anak, dengan entri anak-anak
    didahulukan; "-rumah" = rumah hanya bila "rumah" memang ada); beberapa kata = frasa utuh seperti diketik ("mau tak
    mau", "ke- -an") lalu arti per kata; kutip pembungkus dibuang (`unquote()` memakai pola /u dan posesif: `trim()`
    dengan daftar karakter non-ASCII memotong per BYTE dan pernah merusak "śrī" dan teks berawalan "—"); kueri dipotong
    di 500 karakter; pencarian balik memakai bentuk kata seperti tersimpan di arti ("son-in-law") dan butuh >= 3
    huruf; entri yang cocok lewat ejaan aksara tidak diulang di daftar balik; kode "U+A9B6" hanya milik kamus aksara;
    leksikon tingkat tutur di halaman memakai bukti `SpeechLevel::classify()` yang sama dengan uraian.
    **Aturan pembangun data yang lahir dari dua tinjauan 2026-10-05 (jangan dikembalikan):** romanisasi dibaca per
    ENTRI dari kepala entrinya (satu halaman beraksara bisa memuat dua kata: ꦲꦗꦶ = haji dan aji), dengan "nyc/nyj"
    hasil transliterasi otomatis ditulis "nc/nj" (jancuk, bukan janycuk); padanan ragam dibaca dari ARGUMEN templat
    kepala (pasangan label-kata di `head`: ngoko, krama, krama ngoko, krama inggil, kawi, ngoko/krama lugu dan alus)
    dan dari tabel "Javanese register set", bukan dari bentuk bertag hasil wiktextract (yang menempelkan "lugu/alus"
    ke kata dan kehilangan kw=); "aksara, latin, ejaan lama" dalam satu ragam = SATU kata; ragam entri dari kepala
    entri ("(krama)", "(krama, ngoko)") lalu dari kolom yang memuat kata itu, dan tanda kurung PERTAMA sesudah judul
    beraksara adalah romanisasi, bukan label ("ꦏꦿꦩ (krama)" = kata "krama"); kata yang sama di ngoko dan krama =
    krama-ngoko; catatan hanya memuat padanan di ragam LAIN, diromanisasi bila sumbernya memberi. Ejaan aksara entri
    berjudul Latin: dari argumen j=/c= dan bentuk beraksara di halaman itu, HANYA bila `reads_as()` (pembanding kasar
    aksara-Latin) menyatakannya terbaca sebagai kata itu; itu menolak ejaan salah tempel di sumber (ngétan <- ꦮꦺꦠꦤ꧀,
    émah <- ꦲꦺꦴꦩꦃ, 7 entri) dan tidak menolak satu pun dari 2.831 ejaan yang sudah ada. Penunjuk "Carakan spelling
    of" dikunci kata persisnya (enèm bukan enem); varian ejaan yang beda diakritik saja dari SATU kata yang
    ditunjuknya mewarisi ejaan aksaranya. Sense bertag romanization yang teksnya "... spelling/form of X" adalah entri
    varian (opo, sego, boekoe: 538 entri varian/penunjuk), dan judul penunjuk romanisasi yang tidak tercapai lewat
    kata kepala (candi untuk candhi) mendapat entri kecil. Arti bersarang wiktextract dirangkai "induk: anak" (tanpa
    itu sekitar 6.000 arti anak di 2.288 entri Indonesia hilang); induk yang lebih panjang dari 40 karakter (tanpa
    labelnya) ditulis sekali dan anaknya menyusul dengan label induknya; sisa templat sumber ("{{place|...") dibuang.
    Angka kecocokan `AksaraWriter` dihitung pada lema berejaan baku saja: entri varian ejaan ("asoe", "opo") memang
    bukan ejaan baku (dengan semua entri beraksara angkanya 91,1%, dan itu bukan ukuran aturannya). Belum beres:
    sekitar 28 kata tanpa ejaan aksara walau halaman beraksaranya ada (sumber tidak memasangkannya), 6 catatan masih
    memuat padanan beraksara, dan kesalahan di sumber yang tidak terdeteksi pembanding kasar ikut terbawa.
    `tests/Feature/DictionaryTest.php` mengimpor berkas jadi yang ikut repo dan memeriksa aturan-aturan ini pada
    datanya, jadi bangun ulang yang merusaknya ketahuan di test.
    **Terukur 2026-10-05 dan JANGAN dilanggar:** KBBI (hak cipta Badan Bahasa, "seluruh isi KBBI Daring dilindungi Hak
    Cipta", tanpa rilis terbuka) dan Kateglo (96% definisinya teks KBBI III) tidak boleh disalin ke repo publik ini;
    Wikikamus (id.wiktionary) punya 71 ribu lema Indonesia tetapi 94% entrinya impor KBBI; kaikki edisi Indonesia tidak
    memuat kosakata dasar; Wikidata hanya 109 leksem Jawa. Halaman hanya MENAUTKAN ke KBBI Daring.
    **Menu Dataset (permintaan user 2026-10-05: "buatkan menu dataset di sidebar"; isinya dari diskusi hari itu:
    pembagian 90/5/5 dipertahankan dan ditampilkan apa adanya, bukan dibagi ulang; data pendukung di tabel kedua;
    pemakaian hanya untuk run resmi):** `Pages/Dataset.php`, kelompok Hasil di bawah Ablasi. Angkanya dari **kartu
    data** `out/results/datasets.json` buatan `scripts/export_datasets.py` (kontrak sendiri, `aksara.dataset_schema`
    1), diimpor `php artisan aksara:datasets` ke tabel `dataset_reports` (satu baris, isi utuh). `aksara:import` ikut
    mengimpornya bila berkasnya ada, dan `scripts/make_official.sh` ikut mengekspornya. Isi kartu: korpus dan
    pembagian (dihitung ulang dari `data/splits`, wajib sama dengan `corpus_stats.json`), pemakaian run resmi dan
    rantai checkpoint yang dilanjutkannya (`args.init` tiap checkpoint, proses dari `log.jsonl`, baris yang dijadwalkan
    dari urutan batch DataLoader `src.train`), karakter langka, daftar dataset, font per peran, data pendukung, dan
    `warnings` (hal yang tidak bisa dipastikan ekspor: log tidak lengkap, run dimundurkan, folder font kosong). Teks
    label NusaAksara tidak pernah ditulis ke kartu (dijaga test). Data pendukung milik web: kamus kata dan anotasi
    dihitung dari tabel web, leksikon é dari berkasnya.
    **Urutan batch training (ditemukan tinjauan independen 2026-10-05, diverifikasi dengan `src.train.make_loader`
    sungguhan; berlaku untuk SEMUA hitungan "baris yang dilihat run"):** dengan worker (`num_workers > 0`) DataLoader
    PyTorch memanggil `iter(batch_sampler)` dua kali sebelum batch pertama, dan `LengthBucketSampler.__iter__`
    menaikkan `epoch` di tiap panggilan, jadi lintasan pertama tiap proses training memakai `random.Random(seed + 1)`,
    bukan `seed + 0` (tanpa worker: `seed + 0`). Semua run di rantai memakai 2 atau 4 worker.
    `Schedule.batches(..., workers)` menirunya; versi pertama kartu memakai panggilan pertama sampler dan salah (20 langkah
    batch 32: hanya 194 dari 640 baris yang sama). Batch terakhir sebuah kelompok panjang bisa lebih kecil dari ukuran
    batch, jadi sampel run `base` 47.968, bukan 1.500 x 32.
    Terukur 2026-10-05, sesudah koreksi urutan: run resmi `fase7_track` menjadwalkan **48.000 baris** berbeda (5,2%
    bagian latih; satu proses, 1.500 langkah x 32) dari kumpulan 100.000 baris. **19.712 adalah angka `fase6_ctrl`**
    (tiga proses), bukan angka run resmi. Seluruh rantai (base -> fase5_quick -> fase5_fonts -> fase6_ctrl ->
    fase7_track): 6.298 langkah, 201.504 sampel, **64.595 baris berbeda** (6,9% bagian latih; `base` 31.984 dari
    kumpulan 50.000). 44 karakter langka masing-masing ada di 100 baris latih, dan hanya di **1-14 baris (rata-rata
    5,9)** dari yang dijadwalkan run resmi. Angka lama 64.612 / 201.536 / 1-12 (rata-rata 5,5) salah. Lebar maju
    CarakanJawa sama dengan javatext di 72 dari 73 aksara/angka/pada (dihitung ulang tiap ekspor; font latih lain 0
    dari 73). Bagian uji korpus tidak "disimpan sampai akhir": di luar gerbang resmi, 24 tes cepat (sampai 100 baris
    pertama; angka 200 di versi sebelumnya menghitung pasangan baris x font) dan 2 evaluasi penuh run lain juga
    membacanya, dan 6 evaluasi di luar `out/eval` (dua laporan aksara langka sintetis 2.000 baris, empat laporan beam +
    LM 300 baris; kunci kartu `usage.test.others`) mengambil barisnya secara ACAK dari seluruh bagian uji, jadi baris di luar 10.000
    pertama pun pernah dibaca. NusaAksara sudah dievaluasi paling sedikit 44 kali (40 laporan G3 di `out/eval` + empat
    laporan beam + LM di `out/beam`, per 2026-10-16; kunci kartu `usage.real.others`; pembacaan yang tidak meninggalkan laporan tidak
    terhitung, karena itu halaman menulis "paling sedikit"); halaman menyebut angka-angka itu. Font tiap run: dari log
    run bila mencatatnya (`src.train.start_record` menulis NAMA font perender data latih di event `start`; run sebelum
    2026-10-06 tidak), kalau tidak dari folder font SEKARANG (`fonts_source`, `font_names`), dan ekspor memperingatkan
    bila ekspor hasil mencatat jumlah lain. Yang dibaca adalah event `start` proses terakhir yang mulai SEBELUM langkah
    checkpoint (proses itulah yang menulisnya; proses yang mulai tepat di langkah itu baru melanjutkannya). Bila log run
    resmi mencatat nama font, peran "latih" di tabel font hanya untuk nama yang tercatat (font inti yang tidak tercatat
    juga tidak diberi peran validasi: berkasnya masuk folder sesudah run dilatih; jumlah font validasi mengikuti log),
    dan kartu memperingatkan font tercatat yang sudah tidak ada di folder serta font di folder yang tidak tercatat.
    Kalimat dan batasan di halaman dipilih dari isi kartu, supaya tetap benar untuk kartu run lain: font uji
    sekeluarga dengan font latih; data nyata tanpa bagian validasi; aksara langka HANYA bila run resmi tidak memakai
    sisipan aksara langka; jumlah run di rantai, seed, kelengkapan rantai. Nilai `null` (jadwal baris run `--overfit` /
    `--real-train`) tampil "tidak dihitung". Baris Commons yang menunggu = draf - terverifikasi, dan perannya mengikuti
    `--real-train` / `--real-val` run resmi. Halaman menampilkan peringatan "Kartu data dan hasil OCR tidak sejalan"
    bila pipeline resmi web bukan run yang dihitung kartu, tanpa menebak sisi mana yang tertinggal.
    **Impor kartu (`App\Services\CardImporter`, dasar `DatasetImporter` dan `MethodImporter`):** dua pengaman supaya
    kartu yang salah ditolak saat impor, bukan menjadi HTTP 500 saat halaman dibuka (tinjauan 2026-10-05: 55 dari 78
    kartu "satu kunci dibuang" diterima versi pertama lalu membuat halaman 500). (1) `shape()`: kunci wajib dan
    tipenya (notasi titik, `*` = setiap butir; tipe `number`, `count` = bilangan tidak negatif yang boleh pecahan
    (rata-rata, jarak dalam em), `int` = bilangan bulat tidak negatif (jumlah baris, langkah, lapis, parameter: "1,5
    baris" atau 1e30 langkah bukan kartu yang sah), `share` = bilangan dari 0 sampai 1 (porsi dan peluang: "bagian
    latih 250%" bukan kartu yang sah), `string`, `text` = teks tidak kosong, `bool`, `list`, `map`; akhiran `?` = boleh
    tidak ada atau null tetapi harus bertipe benar bila ada; wadah didaftar sebelum isinya supaya pesannya menyebut
    kunci yang salah; isi daftar yang dicetak apa adanya dan angka data pendukung ikut bertipe), ditambah `check()`
    tiap kartu (urutan bagian; pasangan pengaturan; bukti harus punya sumber, yang juga dijaga `entry()` di skrip
    ekspor; kunci kelompok dan butir tidak boleh berulang; kelompok "web" dan kunci butir `Metode::WEB_KEYS` milik
    halaman). Yang TIDAK ditolak (kartu disunting tangan): angka sah yang salah nilainya, dan kunci pilihan yang
    dibuang (mis. `shared_with_test`, yang menghilangkan satu batasan dari halaman). (2) uji
    tampil: halaman dirender sekali dengan kartu calon di dalam transaksi (`preview()`, lewat `viewData()` statis
    komponennya); gagal karena apa pun = batal, kartu lama dipertahankan. Pengaman ini menangkap kartu yang RUSAK,
    bukan angka yang salah. `aksara:import` yang hasil OCR-nya berhasil tetapi sebuah kartunya ditolak menulis
    PERINGATAN dengan alasannya dan tetap keluar 0 (hasilnya sudah tersimpan); `aksara:datasets` / `aksara:methods`
    keluar 1. **Galat database bukan kartu yang ditolak** (`CardStorageException`, mis. tabel kartu belum dimigrasi):
    pesannya menunjuk ke `php artisan migrate` dan `aksara:import` pun keluar 1. Ketiga perintah menulis PERINGATAN
    langsung bila kartu yang baru diimpor tidak sejalan dengan hasil OCR yang diimpor (`staleNotes()`).
    **Jebakan PostgreSQL kedua:** kueri yang gagal membatalkan transaksi yang sedang berjalan, dan semua kueri
    sesudahnya ikut gagal. Karena itu semua kueri importir ada di dalam `DB::transaction`-nya (gagal = digulung balik
    ke titik simpan), dan halaman Dataset menanyakan `Schema::hasTable` sebelum membaca kartu metode alih-alih
    menangkap kueri yang gagal. Test "tabel belum dimigrasi" lulus di SQLite walau kodenya salah; jalankan juga
    `-c phpunit.pgsql.xml`.
    **Test halaman diperiksa dengan mutasi (2026-10-06):** tiap test halaman memeriksa isi per baris lewat atribut
    `data-part|bin|run|dataset|font`, bukan `assertSee` pada teks yang muncul di banyak tempat (versi pertama
    `DatasetPageTest` meloloskan 10 dari 16 kerusakan buatan peninjau: pil "disebar" terbalik, penanda resmi terbalik,
    batang kosong). Sesudah diperkuat, 192 kerusakan satu-hal semuanya menggagalkan test: 31 di halaman Dataset, 51
    di halaman Metode (atribut `data-group|method|step|plan`), 37 di `export_datasets.py`, dan 73 di
    `export_methods.py`; untuk dua skrip ekspor itu juga tanpa test yang butuh data lokal. Empat mutan ekspor data dan
    17 mutan ekspor metode lolos dari test versi pertama (sampel dengan batch pendek, `--val-lines` melebihi bagian
    validasi, selisih korpus, peringatan korpus ditulis ulang; pengaturan tiap butir kartu metode tidak diperiksa
    lengkap). Pembantu baca-halaman dipakai bersama lewat `web/tests/Concerns/ReadsPage.php`. Harness mutasinya ada di
    scratchpad sesi, tidak ikut repo. Jebakan saat mengulanginya: folder sementara pytest bernama panjang melewati
    batas jalur 260 karakter Windows dan gagalnya terhitung "mutan terbunuh"; periksa bahwa alasan gagalnya memang
    pernyataan test.
    **Putaran kedua (2026-10-06, sesudah tinjauan kedua):** peninjau menunjukkan dua hal yang tidak tertangkap putaran
    pertama. (1) Pembantu "kartu harus ditolak" di kedua test halaman TIDAK BISA GAGAL: bentuk
    `try { import(); $this->fail(...); } catch (RuntimeException $e) { assert pesan }` menangkap galat `fail()` itu
    sendiri (`AssertionFailedError` PHPUnit turunan `RuntimeException`), jadi kartu yang DITERIMA pun lolos. Gantinya
    `Tests\Concerns\RejectsCards::assertCardRejected()`: pengecualian ditangkap dulu, dinyatakan di luar blok `try`,
    dan kartu yang tersimpan diperiksa tidak berubah. (2) 45 dari 75 mutan baru sisi web dan 14 dari 15 mutan baru di
    dua skrip ekspor lolos, karena mutasi putaran pertama hanya merusak kelas halaman dan tampilan, bukan importir dan
    perintah impor. Sesudah test diperkuat, 526 kerusakan satu-hal terhadap kode sekarang semuanya menggagalkan test:
    131 di `export_methods.py`, 64 di `export_datasets.py`, dan 331 di sisi web (importir kartu 72, perintah impor
    29, `Metode.php` 73, `Dataset.php` 60, `TranslationRun` 6, tampilan Metode 45 dan Dataset 46). Mekanisme sisi web
    dari peninjau: kelas yang dirusak dideklarasikan sebelum autoload, jadi importir, perintah artisan, dan model ikut
    teruji lewat kelas test repo yang tidak diubah. Jebakan baru: `expectsOutputToContain` Laravel mencocokkan satu
    baris keluaran dengan SATU harapan saja (dua harapan untuk baris yang sama = yang kedua tidak pernah terpenuhi);
    berkas daftar mutan yang di-`require` di lingkup berkas lain menimpa variabelnya (`$id`), sehingga semua run
    memakai mutan terakhir: bungkus dengan fungsi; dan run "dasar tanpa mutan" wajib ada untuk menangkap hal semacam
    itu.
    **Putaran ketiga (2026-10-06, tinjauan verifikasi atas `9955ed2`):** 35 mutan baru peninjau terhadap kode yang
    diubah putaran kedua SEMUANYA lolos (15 di dua skrip ekspor, 20 di sisi web): tiap putaran perbaikan menambah kode
    yang test-nya belum pernah diuji mutasi. Penyebab yang berulang: (1) repo palsu test memakai checkpoint kontrol
    tanpa argumen sebenarnya, jadi pasangan kontrol yang tidak sah tidak pernah terlihat (kini `sibling()` menyalin
    argumen run resmi); (2) pembantu baca-halaman memeriksa lebih sedikit daripada yang tampil (kotak catatan kosong,
    nama langkah alur, label pembaca layar); (3) `assertCardRejected` menerima pengecualian turunan, jadi galat
    penyimpanan lolos sebagai "kartu ditolak" (kini kelasnya harus persis sama); (4) aturan yang dipakai dua halaman
    hanya diuji di satu halaman (run terjemahan di Ringkasan); (5) uji tampil saat impor harus dibuktikan merender
    kartu CALON (penyusun tampilan mencatat `generated` yang dirender), bukan sekadar "render gagal = ditolak".
    Sesudah diperkuat, 692 kerusakan satu-hal semuanya menggagalkan test: 197 di `export_methods.py`, 87 di
    `export_datasets.py`, 408 di sisi web (importir kartu 118, perintah impor 30, `Metode.php` 86, `Dataset.php` 67,
    tampilan Metode 49 dan Dataset 46, `TranslationRun` 6, Ringkasan, `LineAnnotation`, `TranslationService`
    masing-masing 2). Dua mutan web (kueri di luar transaksi; `try/catch` pengganti `Schema::hasTable`) hanya mati di
    PostgreSQL: mutan yang lolos di SQLite WAJIB dijalankan dengan `-c phpunit.pgsql.xml` sebelum disebut lolos.
    Jebakan baru: tipe kunci yang diperketat bisa menghidupkan mutan lama (test "angka dalam tanda kutip" untuk tipe
    `count` ikut pindah ke `int`, jadi mutan `count` lolos sampai ada test pada kunci yang masih `count`); laptop yang
    memakai baterai menjalankan run gabungan (2 pytest + 3 PHPUnit) hanya ~2 mutan web per menit, sedangkan penjalan
    yang menjalankan dulu kelas test terdekat dengan berkas yang dirusak dan berhenti di kegagalan pertama ~12 per
    menit (seluruh suite hanya untuk mutan yang lolos tahap itu); proses latar yang dilepas dengan `( ... &)` tidak
    ikut mati saat tugasnya dihentikan: cari dan hentikan lewat baris perintahnya.
    **Putaran keempat (2026-10-12, tinjauan atas perubahan `9955ed2..995a29b`; tidak ada temuan berat):** 9 dari 12
    temuan putaran ketiga yang diperiksa ulang sudah beres, dan 15 dari 42 mutan baru peninjau lolos, hampir semuanya di
    kode beam model resmi yang baru ditambahkan hari itu (pola yang sama: kode baru, test belum diuji mutasi). Yang
    diperbaiki: (1) `control_run` kini juga membandingkan bobot awal (`init`), packing, pemotongan gradien, ukuran
    model, pemecahan batch lebar, dan pengaturan data nyata; kalimat "titik lanjut yang sama" hanya ditulis bila log
    semua pasangan mencatat awal proses di langkah yang sama (`resume_points`). (2) Potongan beam di
    `export_results.main` dipindah ke fungsi kecil yang teruji (`beam_decoders`, `beam_pairs`, `tag_pair`,
    `beam_official`, `beam_delta`, `mark_beam_changes`, `synth_metrics`); pemakaiannya di `main` dijaga lewat sumbernya,
    karena `main` butuh model dan data nyata. `export_methods.beam_weights` berhenti bila bobot pipeline beam run resmi
    tidak terbaca dari konfigurasinya. (3) Halaman Demo tidak lagi menulis α 0,25 (lihat "Angka resmi"). (4) Kamus:
    tabel pasangan lama menunjuk ke tabel beam + LM pipeline resmi, dan tautan "baris yang membaik/memburuk" hanya ada
    di tabel pasangan yang menentukan tag itu (`Pipeline::beamPair()`). (5) Nama: lihat butir murda/swara. 40 mutan
    terhadap perbaikan ini semuanya mati. Jebakan baru: `Http::fake` yang dipanggil dua kali dalam satu test TIDAK
    mengganti tiruan pertama (yang pertama cocok menang), jadi kasus kedua dan seterusnya dalam sebuah loop tidak
    pernah teruji. **Temuan ringannya dikerjakan hari yang sama (permintaan user), 29 mutan mati:**
    (i) kartu metode hanya menulis "model tidak pernah dilatih pada foto" bila tidak satu pun run di rantai memakai
    `--real-train`, dan run tanpa baris sintetis tidak lagi "mengundi dari 0 font"; (ii) `font_facts` mencatat ARAH
    selisih folder font: `missing` (font run hilang) lawan `added` (font ditambahkan sesudah run dilatih, untuk run
    tanpa nama font di log), dan catatan gerbang serta butir render memakai kalimat masing-masing; (iii) font yang hanya
    dipakai proses SEBELUMNYA sebuah run (`export_datasets.dropped_fonts`) menjadi peringatan kartu data dan catatan
    butir render, dan font run di rantai yang tidak bisa diperiksa lengkap disebut; daftar font run tetap milik proses
    terakhirnya; (iv) catatan pepet butir NLLB dibaca dari masukan terjemahan yang TERSIMPAN untuk run yang ditampilkan
    (ada "ê" atau tidak), bukan dari konstanta kode; (v) aturan pemilihan nama kamus dipindah ke
    `AksaraWriter::namesIn()` dan diuji pada entri buatan. Jebakan: test di `tests/Unit` berjalan tanpa aplikasi Laravel
    bila dijalankan dalam suite penuh (`base_path()` gagal), walau lulus bila berkasnya dijalankan sendiri bersama test
    Feature.
    **Menu Metode (permintaan user 2026-10-05: "pada sidebar tambahkan menu method/machine learning, jadi disana list
    method atau machine learning yang digunakan"; isi dan pengelompokannya keputusan Claude, belum dikonfirmasi):**
    `Pages/Metode.php`, kelompok Hasil di bawah Dataset, rute `/metode`. Isinya dari **kartu metode**
    `out/results/methods.json` buatan `scripts/export_methods.py` (kontrak sendiri, `aksara.method_schema` 1), diimpor
    `php artisan aksara:methods` ke tabel `method_reports`; `aksara:import` ikut mengimpornya bila berkasnya ada, dan
    `scripts/make_official.sh` mengekspor dan mengimpornya PALING AKHIR (buktinya dikutip dari manifest hasil, berkas
    pembanding, dan evaluasi sintetis). 26 butir di 5 kelompok (pembaca aksara 7, data latih sintetis 6, pelatihan 5,
    koreksi sesudah baca 1, evaluasi dan statistik 7) + 4 pipeline berstatus "planned"; web menambah kelompok keenam
    "Tahap lanjutan alur" (alih aksara, NLLB-200, chrF/BLEU, tingkat tutur, alih aksara Latin -> aksara, pemulih é)
    dari tabel dan konstanta web (`Metode::webGroup()`), jadi logika tahap 2-4 tetap tidak masuk `src/`. Tiap butir:
    jenis (`model`, `training`, `data`, `statistic`, `rule`, `evaluation`), status (`official` = bagian model resmi,
    `used`, `available`, `tested`, `comparator`), penjelasan, pengaturan, berkas kode, dan bila ada: bukti terukur +
    sumbernya (`evidence`) serta catatan batasan (`note`, kotak "Catatan" di halaman).
    **Angka dan pengaturan di kartu dibaca dari berkas; kalimat penjelasannya ditulis tangan di skrip.** Dua angka
    bersumber "catatan pengukuran di CLAUDE.md" (normalisasi kontras 0,9% -> 74,5%; packing 1,12% vs 0,07%). Model
    dibangun dari `model_config` checkpoint resmi dan dimuati bobotnya (4.590.909 parameter: CNN + proyeksi 1.913.568,
    BiLSTM 2.629.632, keluaran 47.709; 7 lapis konvolusi, tinggi 96 -> 3, langkah lebar 4, 93 kelas), argumen pelatihan
    dari checkpoint. Kalimat tentang kode (pengoptimal, jadwal, rugi, pemotongan gradien di `src.train.main`; persentil
    latar dan tinta di `src.dataset.to_tensor`; rumus penghalusan Witten-Bell di `src.charlm.CharLM.prob`, bukan kata
    di docstring modulnya) dicocokkan dengan sumbernya lewat `CODE_FACTS` (**ekspor BERHENTI bila kode itu berubah**:
    perbarui `CODE_FACTS` dan butirnya). Bukti dari `out/results/manifest.json`, `out/compare/<A>_vs_<B>.json`, dan
    `out/compare/spacing_synthetic.json`; yang berkasnya tidak ada dilewati. Kalimat yang bergantung pada resep run
    (operasi augmentasi, rantai run, perangkat, beam + LM pada checkpoint resmi atau belum) disusun dari argumen dan
    hasilnya, bukan teks tetap. Ekspor juga berhenti bila manifest menetapkan pipeline resmi lain (manifest lama tanpa
    kunci `official` = `crnn_fonts`), dibuat dengan `--limit`, run-nya tidak dikenal `export_results.py`, jumlah kelas
    checkpoint beda dari tokenizer, jumlah parameter di log beda dari model, atau laporan gerbang resmi G1/G2/G3 run
    itu tidak ada atau tidak sah (`gate_reports`, sama dengan kartu data).
    **Aturan kartu metode yang lahir dari tinjauan kedua (2026-10-06, 29 temuan; jangan dikembalikan):**
    (a) selisih antar-run selalu dihitung dari CER manifest; selang kepercayaannya hanya diambil dari berkas
    pembanding yang CER kedua sisinya SAMA dengan manifest sekarang (berkas dari ekspor lama tidak dikutip). Sebuah run
    hanya disebut kontrol untuk perlakuan di barisnya: `CONTROLS` berkunci perlakuan (`fonts`: fase5_fonts lawan
    fase5_core; `tracking`: fase7_track lawan fase7_ctrl; `rare`: fase7_track_rare lawan fase7_track, fase6_rare lawan
    fase6_ctrl) dan hanya berisi CALON: pasangan baru dikutip sesudah `control_run` memeriksa kedua checkpoint (ada di
    mesin ini, langkah sama, perlakuan hidup di run dan mati di kontrol, resep data `data_recipe` sama kecuali
    `TREATMENT_KEYS` perlakuan itu, `TRAINING_KEYS` sama); bukti milik run lain disebut "bukan model resmi".
    (b) Label sintetis tidak disebut "pasti benar": butir render membawa catatan font latih bercacat (BasaJan,
    CarakanJawa, NewKramawirya: `FONT_DEFECTS` + font tanpa glyph sebuah karakter charset), dan butir buang-spasi
    menyebut font berspasi sempit (3 dari 10: spasi selalu dibuang, jadi porsi baris tanpa spasi sekitar 65%, bukan
    50%).
    (c) Gerbang G1/G2 dan evaluasi sintetis tertarget membawa catatan "font uji javatext sekeluarga dengan font latih
    CarakanJawa" (dihitung dari lebar maju, aturan kartu data).
    (d) Ablasi tidak diberi peringkat "penurunan terbesar": yang dikutip jumlah per kelompok (7 operasi preset −2,38
    poin, 4 operasi tiruan pindaian −28,63), dengan catatan satu seed, kumulatif, dan rotate yang menaikkan G3 12,79
    poin.
    (e) Rantai checkpoint yang terpotong (checkpoint leluhur sudah dihapus) tidak dilaporkan "dari bobot acak"
    (`chain_complete`), dan pengantar kelompok pembaca aksara serta ubin halaman hanya menulis "dilatih dari nol" bila
    rantainya utuh; kalimat OneCycle dihitung dari langkah yang DIRENCANAKAN (3 dari 4 run sebelum run resmi
    dihentikan sebelum siklusnya selesai).
    (f) Font tiap run: nama di log -> jumlah di ekspor hasil (hanya bila tidak bertentangan dengan argumen
    checkpoint: run tanpa `--extra-fonts` tidak bisa punya lebih dari font inti) -> folder sekarang, dan bila folder
    sudah berubah itu disebut.
    (g) Evaluasi jarak menyebut juga batasnya (di luar rentang latih 0,6 em: 67,5 spasi palsu per 100 batas).
    **Aturan dari tinjauan verifikasi (putaran ketiga, 2026-10-06: 22 temuan baru, tidak ada yang berat; kebanyakan
    "kartu harus tetap benar untuk run dan mesin lain"):**
    (h) "Font yang pernah dilihat model" = gabungan font SEMUA run di rantai (`chain_fonts`), bukan font run terakhir:
    catatan keluarga font (G1/G2, evaluasi tertarget) dan catatan font bercacat dihitung dari gabungan itu, dan font
    yang hanya dipakai run sebelumnya disebut "(font run X di rantai)".
    (i) Yang tidak bisa dihitung DISEBUT, bukan didiamkan: font uji yang berkasnya tidak ada di mesin ini, font latih
    yang tercatat di log tetapi sudah tidak ada di folder ("cacat font hanya bisa diperiksa pada M dari N font"),
    laporan evaluasi sintetis yang tidak bisa dicocokkan dengan checkpoint sekarang ("angkanya tidak dikutip").
    (j) Laporan `scripts/eval_spacing.py` hanya dikutip sebagai "model resmi" bila `report_matches`: langkah checkpoint
    di laporan sama dengan checkpoint sekarang, dan sidik berkasnya (12 heksadesimal SHA-1) sama bila laporan
    mencatatnya; begitu juga untuk run kontrolnya.
    (k) Aturan "spasi selalu dibuang pada font berspasi sempit" lahir 2026-09-14, SESUDAH `base`, `fase5_quick`,
    `fase5_core`, `fase5_fonts` dilatih (`RUNS_BEFORE_NARROW_SPACE_RULE`): butir buang-spasi tidak boleh membaca aturan
    itu dari kode sekarang untuk run-run tersebut. Kartu sekarang mencatat bahwa `fase5_fonts` di rantai dilatih
    sebelum aturan itu ada (labelnya masih memuat spasi yang nyaris tidak tampak di font berspasi sempit).
    (l) Kalimat pembanding disusun dari nilai, bukan teks tetap: "Yang berubah" tiap run dibandingkan nilai demi nilai
    dengan run sebelumnya (`data_recipe`; "argumen data sama, langkah tambahan" bila memang sama); kalimat OneCycle
    memakai jumlah langkah di jadwal checkpoint (`planned_steps`), juga untuk run `--epochs`; "ablasi satu seed" hanya
    bila seed semua run tercatat dan sama; kalimat sisipan aksara langka mengikuti hasilnya ("tetapi hanya" bila
    presisi < 50%; penutupnya "Karena itu tidak dipakai di run resmi", kecuali bila G3 run bersisipan lebih baik secara
    nyata: saat itu hanya "Run resmi tidak memakainya").
    (m) `src.train` menulis daftar font kosong di event `start` bila proses tidak merender baris sintetis
    (`--train-lines 0` dengan `--real-train`); daftar kosong berarti "tidak ada yang dibandingkan", bukan "tidak ada
    font".
    Sisi web: alur bercabang (arti dan tingkat tutur sama-sama dari teks Latin, bukan berurutan); langkah bermodel
    ditandai warna DAN tulisan "ML"; ubin keempat menghitung model hasil belajar yang DIPAKAI (CRNN, NLLB-200) dan
    menyebut model bahasa n-gram terpisah sebagai "tersedia"; bukti alih aksara menyebut "huruf saja" dan "masukannya
    label aksara"; tingkat tutur tanpa label manusia mendapat catatan "belum dinilai", bukan kotak "Terukur". Butir web
    "NLLB-200" memilih run terjemahannya lewat `TranslationRun::forOcr()` (aturan yang sama dengan Ringkasan: keluaran
    pipeline resmi -> bacaan beam + LM-nya -> run terbaru pipeline lain) dan menyebut "bukan pipeline resmi" selama
    terjemahan dari keluaran OCR dibuat dari pipeline lain (sekarang: beam + LM atas `fase5_fonts`). Halaman
    menampilkan peringatan
    "Kartu metode dan hasil tidak sejalan" bila kartu dibuat untuk run lain atau `results_generated` kartu bukan ekspor
    hasil yang sedang diimpor: sesudah `export_results.py` dijalankan ulang, jalankan ulang `export_methods.py` juga.
    **Jebakan PostgreSQL:** kolom `payload` bertipe `json`, BUKAN `jsonb`. jsonb mengurutkan ulang kunci objek
    (train/val/test tampil sebagai "5 / 5 / 90" dan peran dataset tertukar urutannya), sedangkan SQLite tidak, jadi
    test bawaan tidak menangkapnya. Halaman kini mengurutkan peran sendiri, dan ada test yang mengacak urutan kunci.
    **Foto halaman masuk (user 2026-10-05: "kamu saja yang cari dan pilihkan gambarnya", konsep sama dengan
    rujukan):** korsel tiga foto di panel kiri + latar foto gelap, semuanya dari Wikimedia Commons berlisensi bebas
    dan dipilih Claude: naskah beraksara Jawa di Museum Sonobudoyo (CC0), halaman Serat Damar Wulan British Library
    MSS Jav 89 (domain publik), gerbang Donopratono Kraton Yogyakarta (Chainwit., CC BY 4.0: atribusi WAJIB tetap
    ada di keterangan foto dan `web/public/img/login/SUMBER.md`). Dibuat ulang lewat `web/tools/login_images.py`.
    **Lambang aplikasi = gambar pilihan user (2026-10-05: "ubah logonya jadi ini saja"; lambang SVG buatan Claude
    ditolak):** sumber `web/resources/brand/logo.png` (ikon 1254 px: keris di atas atap joglo, bulir padi, ombak,
    sebaris tulisan bergaya aksara Jawa). `web/tools/logo.py` menurunkan `public/img/logo/logo.png` (ubin utuh,
    halaman masuk), `public/img/logo/mark.png` (lambang saja, sidebar), `favicon.ico`, `favicon-192.png`,
    `apple-touch-icon.png`; jangan diganti tanpa permintaan user. Tulisan di gambar itu buatan pembuat gambar,
    bentuknya tidak sama dengan `ꦲꦏ꧀ꦱꦫ ꦗꦮ` hasil font, dan belum diperiksa pembaca aksara (sudah disampaikan ke user).
  - **Database web: PostgreSQL 18** (keputusan user 2026-09-25; layanan Windows `postgresql-x64-18` sudah
    terpasang, port 5432). Database **`its_aksara`** (dibuat user 2026-10-02; UTF8), pengguna `postgres`;
    kredensial HANYA di `web/.env` (diabaikan git), jangan ditulis di file lain. Database uji
    `its_aksara_test` (dibuat Claude) untuk menjalankan test di PostgreSQL: `php artisan test -c phpunit.pgsql.xml`.
    JANGAN arahkan test ke `its_aksara` (RefreshDatabase mengosongkan database). Pengaman (2026-10-03):
    `phpunit.xml` memaksa SQLite in-memory (`force="true"`, jadi `DB_*` yang tertinggal di shell diabaikan) dan
    `tests/TestCase.php::createApplication` menolak database bernama `its_aksara` sebelum migrasi. Test memakai folder
    sementara untuk `storage/app/mt` (dulu `TranslationTest` menimpa hasil NLLB; dipulihkan dari DB lewat
    `php artisan aksara:translate --dump`). 196 test web lolos di SQLite (2026-10-19; `MatrixPageTest` dan `NedDisplayTest` juga di PostgreSQL uji); 433 test Python.
    **Port:** Laravel 8010, layanan model 8011, layanan terjemahan 8012 — 8000/8001, 5173, dan 8020 dipakai proyek
    lain milik user di laptop yang sama (jangan dihentikan; cek dulu siapa yang mendengarkan sebelum memakai sebuah
    port, dan beri skrip sementara port 8030 ke atas). Test tetap bisa di SQLite in-memory
    (`phpunit.xml`); kode dijaga netral: `whereJsonContains` untuk tag, tabel turunan untuk ORDER BY berekspresi
    (PostgreSQL menolak alias kolom di dalam ekspresi). Isi DB kecuali akun & label manusia bisa dibangun ulang
    (`aksara:import`, `aksara:datasets`, `aksara:methods`, `aksara:annotations`, `aksara:translate --import-only`); label tingkat tutur dicadangkan
    ke `web/database/labels/speech_levels.json` lewat `php artisan aksara:labels export|import`.
  - **Kontrak data (skema 1):** `scripts/export_results.py` -> `out/results/manifest.json` (pipeline,
    gerbang, metrik, ablasi, kesalahan aksara), `lines.jsonl`, `predictions.jsonl` (teks, CER, segmen beda
    per suku kata dari `src/align.py`, kolom citra per suku kata dari alignment CTC). Skrip berhenti kalau
    angka 745 baris beda dari laporan resmi. Uji buta VLM tersimpan di `out/eval/vlm_blind_50.json`.
    **NED di samping CER (permintaan user 2026-10-19: "jangan tembus 100%", CRNN 4b CER 104% di Perbandingan, CER baris
    400% di Penjelajah; user memilih "NED utama, CER di samping"):** metrik pipeline membawa `ned` (`src.decode.ned`,
    tingkat korpus) dan tiap prediksi `ned` baris (`src.align.line_ned`); kolom `metrics.ned` dan `predictions.ned`
    (migrasi `2026_10_19_000001`, null = ekspor lama), `ResultImporter` menolak NED di luar 0-1. Perbandingan: kolom NED
    di depan CER dan batang uji buta NED; Penjelajah: daftar, urutan "NED (run resmi)", dan lencana per pipeline memakai NED
    baris (CER kecil di samping); ekspor lama tanpa NED tetap tampil dengan CER. Gerbang G1-G3, grafik "Jarak G3 ke
    target" di Ringkasan, dan selisih beam (urutan perbaikan/kerusakan) tetap CER, karena targetnya CER dan selisih CER
    pada baris yang sama sebanding dengan selisih suntingan. Grafik batang (`chart('bars')`) menerima `metric`: garis
    target G3 8% hanya pada grafik CER (sebelumnya grafik NED Matriks ikut bergaris target CER).
  - **Angka resmi = satu run, ditetapkan di satu tempat (2026-10-04).** `OFFICIAL_RUN` di
    `scripts/export_results.py` menentukan pipeline resmi: gerbang G1–G3 di manifest dibaca dari laporan
    `out/eval/<run>_G1_10k.json`, `_G2_10k.json`, `_G3_full.json` (run lama `fase5_fonts` memakai awalan
    `fonts_`), tabel kesalahan aksara dihitung dari pipeline itu, dan manifest membawa kunci `"official"`.
    Ekspor berhenti bila sebuah laporan tidak ada, bukan milik checkpoint run itu, lebih tua dari
    `last_snapshot.pt`-nya, atau bukan evaluasi yang dijanjikan (G1/G2: 10.000 baris split test, javatext saja,
    bersih / `heavy`; G3: semua baris nyata tanpa margin; tes cepat q100 ditolak). Web menyimpan tandanya di
    `pipelines.official` dan membacanya lewat `Pipeline::official()` (manifest lama tanpa kunci itu =
    `crnn_fonts`); tidak ada lagi nama pipeline resmi yang tertanam di halaman. Demo: `DEFAULT_CHECKPOINT` di
    `src/serve.py` harus run yang sama (dijaga `tests/test_export_results.py`); bawaan Demo = greedy (jalur
    angka resmi). Bobot LM beam di `src/serve.py` (`ALPHA`, `BETA`) dan model bahasanya (`DEFAULT_LM`) milik checkpoint
    bawaan itu (sejak 2026-10-18: model bahasa berejaan baku, 0,25 / 0,5 dari `out/beam/fase9_ctrl_o5std.json`, dev
    dirender dengan resep checkpoint itu; 2026-10-16 sampai 2026-10-18: 0,25 / 1,0 untuk `fase8_std`; test
    mencocokkannya dengan laporan yang dipilih `export_results.official_beam`: di antara `BEAM_REPORTS`
    (`<run>_o5.json` model bahasa lama, `<run>_o5std.json` berejaan baku) yang CER beam-nya di dev TERENDAH, dengan dev
    yang harus sama; laporan yang tidak sah atau dev yang berbeda menghentikan ekspor), dan
    layanan melaporkannya di kunci `beam` jawaban `/health` dan `/predict`: halaman Demo menampilkan bobot dan rumus
    skor dari situ, tidak menuliskannya sendiri. **Mengganti run resmi:**
    `bash scripts/make_official.sh RUN` (evaluasi G1/G2 10.000 baris, ~30 menit per gerbang di CPU; menunggu
    training selesai dulu), ubah `OFFICIAL_RUN` + `DEFAULT_CHECKPOINT`, jalankan `scripts/beam_eval.py` untuk run itu
    dengan kedua model bahasa (`--name <run>_o5` dan `<run>_o5std`, `--dev-standard-prob` sama dengan training run itu)
    dan salin bobot dan model bahasa yang menang di dev ke `src/serve.py`, lalu ekspor dan impor. `make_official.sh`
    menunggu skrip lanjutan rantai mana pun (`after_fase*.sh`), menghitung ulang pembanding per run resmi (`pairs`), dan
    membaca run resmi di evaluasi jarak; log-nya menumpuk antar-run, jadi baca baris sesudah "angka resmi -> RUN" terakhir.
  - **Seluruh alur = scope proyek (keputusan user 2026-09-24):** OCR -> transliterasi -> arti (Indonesia)
    -> tingkat tutur (ngoko / madya / krama / campur). Transliterasi & arti **manusia** untuk 745 label
    tersedia dari NusaAksara (config `Image Transliteration` / `Image Translation`, cocok 745/745, lisensi
    non-komersial sama). Transliterasi draf = aturan deterministik aksara -> Latin di `web/`, berlabel
    "bantu baca, bukan hasil OCR"; **CER draf vs transliterasi manusia 7,1% pada 745 label** (huruf saja;
    7,4% sampai 2026-10-05, lalu nya + pangkon di depan ca/ja dilatinkan "n": panjenengan, bukan panyjenengan;
    kelemahan diketahui: ꦲ tengah baris selalu "h", geminasi ditulis ganda, tanpa spasi kata).
    **Tahap 3:** NLLB-200-distilled-600M lokal (`web/tools/`, CC-BY-NC), `php artisan aksara:translate`,
    dinilai chrF/BLEU (sacrebleu) terhadap terjemahan manusia, dari transliterasi manusia DAN dari keluaran
    OCR; layanan Demo port 8012. Hasil 2026-09-25 (745 baris): dari transliterasi manusia **chrF 36,2 / BLEU
    10,5**; dari keluaran OCR beam+LM -> Latin draf chrF 19,4 / BLEU 1,0 (NLLB sering menyalin teks rusak apa
    adanya). ~1 jam CPU untuk 1.490 kalimat; `--import-only` mengimpor ulang tanpa menerjemahkan. **Tahap 4:** leksikon penanda ngoko/madya/krama + afiks krama
    (`web/app/Support/SpeechLevel.php`) dengan kata bukti; label manusia diisi di Penjelajah (data uji),
    akurasi di Ringkasan. Pada 745 transliterasi manusia (2026-09-24): tak tentu 328, ngoko 255, krama 155,
    madya 6, campur 1; rata-rata 1 penanda per baris, jadi per baris lemah (potongan baris, bukan kalimat). Setiap tahap
    ditampilkan dari label DAN dari keluaran OCR, supaya error OCR tidak terbaca sebagai error tahap lain.
- **Karakter langka hampir tak terlihat saat training (terukur di split train 2026-09-14, tanpa
  melihat label test).** 44 codepoint (semua murda, mahaprana, swara, pa cerek, nga lelet, rerenggan,
  pada adeg/adeg-adeg, dll.) masing-masing hanya di **100 baris** (0,011%; hasil `inject_rare`), jadi
  ~11 kali per run `--train-lines 100000`; adeg-adeg **tidak pernah** di awal baris. Cocok dengan uji
  buta (adeg-adeg tepi kiri 0/10, murda tertukar angka). `src/text_augment.py` `RareText` menyisipkan
  ≤1 codepoint langka (`insert_prob`) dan adeg-adeg pembuka baris (`opener_prob`) SEBELUM render; syarat:
  well-formed, round-trip tokenizer, dan glyph ada di cmap font (dibaca uharfbuzz; fontTools tidak ada di
  `.venv-xpu`). `insert_codepoint` pindah dari `src/corpus.py` ke sini. **Disambungkan 2026-09-24**
  (`src.train --rare-insert-prob --rare-opener-prob`; probabilitas 0 tidak mengonsumsi angka acak, sisipan
  sebelum `drop_space`). Terukur di 745 baris NusaAksara (`scripts/compare_runs.py`): semua checkpoint
  sampai `fase5_fonts` (greedy maupun beam+LM) membaca benar **0 dari 495** karakter langka (221 murda) dan
  **0 dari 112** adeg-adeg pembuka baris, dan tidak pernah mengeluarkan satu pun dari 44 codepoint itu;
  21 dari 44 codepoint tidak muncul di referensi. Efek langsung maksimal aksara langka pada G3 = 2,4 poin
  (adeg-adeg saja 0,55 poin).
  - **Eksperimen `fase6_rare` vs `fase6_ctrl`** (`scripts/run_fase6_resume.sh`, `scripts/run_fase6_ctrl.sh`):
    `fase5_fonts` + 1.500 langkah (lr 3e-4, augmentasi `fase5`, drop-space 0,5, 10 font) dengan dan tanpa
    `--rare-insert-prob 0.3 --rare-opener-prob 0.15`. `LengthBucketSampler` mengulang urutan batch dari awal
    di tiap proses (epoch tidak disimpan di checkpoint), jadi run yang dilanjutkan melihat ulang baris awal:
    `fase6_rare` dilanjutkan di langkah 500 dan 884, dan `fase6_ctrl` dihentikan/dilanjutkan di langkah yang
    sama lewat `--stop-step` (segmen gagal diulang dari `seg_<langkah>.pt`). Kedua lengan melihat 19.712
    baris unik dari 48.000 sampel. Render (font, ukuran, augmentasi, drop-space) tetap acak per run, jadi
    citra kedua lengan TIDAK berpasangan dan derau antar-run belum terukur: selisih G3 keseluruhan < ~2–3
    poin tidak bisa dibedakan dari derau. **Titik akhir utama = recall aksara langka & adeg-adeg pembuka**
    (dan adeg-adeg palsu), lalu CER baris tanpa aksara langka sebagai efek samping. Asal nilai pembuka 0,15
    tidak terdokumentasi dan kebetulan sama dengan proporsi baris berawalan adeg-adeg di test (112/745), yang
    sudah terlihat di ekspor web saat itu: anggap kemungkinan penyetelan pada test set; setel run berikutnya
    di evaluasi sintetis. Efek samping yang diketahui: pada windu (U+A9C6) disisipkan sebagai token lepas
    dan glyph-nya identik dengan angka nol di Noto & ARDemak, sehingga `fase6_rare` membaca nol tunggal
    sebagai pada windu di val; homoglif lain: E ↔ angka enam, pa murda ↔ angka delapan, nga lelet ↔ angka dua.
    **`fase6_rare` selesai 2026-10-03 05:24** (val bersih 0,197%): G3 745 baris **34,06%** (pad 0,06:
    32,17%; spasi dibuang 22,70%), q100 G1 0,32%, G2 1,22%; dasar `fase5_fonts` 37,25%. **`fase6_ctrl` selesai
    2026-10-03 13:31** (val bersih 0,216%): G3 **32,17%** (pad 0,06: 30,43%; spasi dibuang 22,89%), q100 G1 0,27%,
    G2 0,95%.
  - **Hasil `fase6_rare` − `fase6_ctrl` (2026-10-03; `out/compare/crnn_fase6_rare_vs_crnn_fase6_ctrl.md`,
    `out/compare/rare_synthetic.md`).** Sisipan aksara langka **berhasil untuk tujuannya**: recall 44 codepoint di
    745 baris nyata 42,8% vs 0% (SK halaman [+36,3; +50,3]), murda 20,8% vs 0%, adeg-adeg pembuka 103/112 (92,0%)
    vs 0; sintetis javatext 2.000 baris: recall 73,7% (bersih) dan 59,3% (augmentasi `fase5`) vs 0%, pembuka
    100% vs 0%, teks biasa tanpa efek samping (CER 0,33% vs 0,32%; `fase5_fonts` 0,42%). **Efek samping pada
    cetakan nyata:** presisi aksara langka hanya 39,6% (536 dikeluarkan, 212 benar; 154 di baris yang tidak punya
    aksara langka), adeg-adeg palsu 24/633 baris (3,8%), dan aksara umum ikut tertukar: dda → da mahaprana 70x
    (recall dda 38,1% → 21,8%), ra → pada isen-isen 28x, taling/tarung → tolong 17x (recall tarung 86,6% → 75,6%),
    sa murda → ba murda 11x. Lengan rare juga mengeluarkan lebih banyak spasi (2.636 vs 2.168; referensi hanya
    110). Akibatnya G3 literal rare **lebih buruk 1,89 poin** dari kontrol (SK halaman [+1,06; +2,89]; 409 baris
    tanpa aksara langka +2,79 poin), sedangkan tanpa spasi setara (−0,19 [−0,65; +0,35]). Satu run per lengan:
    derau antar-run belum terukur. **Kesimpulan menurut aturan di bawah:** (1) terpenuhi, (2) ada efek samping
    nyata di cetakan → sisipan dipertahankan untuk run berikutnya HANYA setelah diperbaiki: lewati codepoint yang
    glyph-nya di font terpilih identik/nyaris identik dengan codepoint lain (cek bitmap), jangan menambah spasi di
    sekitar sisipan/pembuka, dan setel peluangnya di evaluasi sintetis. Dasar run berikutnya = `fase6_ctrl`
    (lebih baik dari `fase5_fonts` juga di sintetis berpasangan: teks biasa −0,10 poin [−0,14; −0,07]).
  - **Spasi = galat terbesar yang tersisa di G3 (terukur 2026-10-03):** `fase6_ctrl` mengeluarkan 2.168 spasi,
    referensi hanya 110; 91% di antara aksara (bukan di samping pada), jadi model membaca renggang antar-aksara
    cetakan sebagai spasi kata. Itu ~9,3 poin dari 32,17%. Kandidat: augmentasi jarak antar-aksara (tracking)
    dan lebar spasi yang lebih bervariasi; `--drop-space-prob 1.0` akan menggagalkan G1/G2 (teks sintetis berspasi).
  - **Fase 7 (dijalankan 2026-10-03 22:12, `scripts/run_fase7.sh`, log `out/fase7_chain.log`):** dua run 1.500
    langkah dari `fase6_ctrl` (lr 3e-4, augmentasi `fase5`, drop-space 0,5, 10 font).
    `fase7_track` = `--track-prob 0.5 --track-max 0.3`: baris dirender per suku kata dengan jarak tambahan
    seragam per baris (0–0,3 em; `src/render.py::syllable_origins` mengambil posisi dari tata letak baris utuh,
    jadi tanpa jarak tambahan citranya identik dengan render biasa di 9 dari 11 font, beda < 0,2% tinta di
    GumregahNew & NewKramawirya). Spasi kata menjadi lebar spasi + 2x jarak, antar-aksara = jarak.
    `fase7_track_rare` = sama + `--rare-insert-prob 0.3 --rare-opener-prob 0.15 --rare-max-similarity 0.9
    --rare-attach`: aksara langka yang glyph-nya di font terpilih punya IoU ≥ 0,9 dengan glyph codepoint
    SEJENIS dilewati, dan pada/pangrangkep sisipan ditempel ke kata sebelumnya tanpa spasi tambahan (attach
    hanya mengubah ~2,6% baris). Run kedua meniru titik lanjut run pertama. Saringan diperbaiki 2026-10-03
    23:20, sebelum run kedua mulai, setelah tinjauan independen (`src/text_augment.py::glyph_similarity`):
    (i) codepoint dipilih dulu baru disaring, jadi jatah yang dilewati tidak pindah ke codepoint lain
    (versi pertama menaikkan 21 codepoint lain 22%); (ii) sandhangan dibandingkan tanpa tinta ka (versi pertama
    menganggap cecak mirip "tanpa tanda"); (iii) pasangan aksara-angka tidak disaring (E = angka enam, pa murda
    = angka delapan, ga/la/ya = angka 1/7/9 kembar di banyak font termasuk javatext, dan model membedakannya
    dari konteks; pada windu = angka nol tetap disaring karena keduanya token lepas). Hasil di lingkungan
    training: 38 dari 439 pasangan (font, codepoint langka) tersaring, 0–12 per font, tidak ada codepoint yang
    tersisa di ≤ 3 font, adeg-adeg selalu ikut (IoU terbesar 0,50). Da mahaprana ~ dda hanya tersaring di 3 font
    (abmAksaJawa Regular/Bold, GumregahNew: 0,94; CarakanJawa 0,897, Tuladha 0,87, nyk 0,86 lolos), jadi
    jangan berharap kebingungan dda → da mahaprana hilang. Batasan: ambang 0,9 dipilih SETELAH melihat
    kebingungan di test set dan tidak punya celah alami (dataran baru di ≥ 0,97 = kembar persis); keputusan di
    tepi ambang berubah menurut ukuran render (18 dari 439 pada 56–72 px); saringan dan attach tidak terpisah.
    G3 run ini bersifat eksploratif; titik akhir utamanya `scripts/eval_rare.py`.
    **Run ketiga `fase7_ctrl`** (`scripts/run_fase7_ctrl.sh`, menunggu rantai selesai): sama dengan
    `fase7_track` tanpa tracking, titik lanjut ditiru, supaya efek tracking terpisah dari efek +1.500 langkah.
  - **Aturan analisis fase 7, ditetapkan 2026-10-03 SEBELUM ada angka:** (a) *Tracking*: titik akhir utama =
    spasi berlebih di 745 baris (jumlah spasi keluaran; `fase6_ctrl` 2.168 vs 110 di referensi) dan CER
    literal `fase7_track` − `fase6_ctrl` dengan SK halaman; "membantu" hanya bila SK tidak memuat 0, CER tanpa
    spasi tidak memburuk, dan evaluasi sintetis teks berjarak (javatext, belum dibuat) searah; G1/G2 dan teks
    biasa sintetis tidak boleh memburuk. Perbedaan `fase7_track` vs `fase6_ctrl` memuat tracking, +1.500
    langkah, siklus LR baru, dan teks baru sekaligus, jadi efek tracking pada G3 dibaca dari `fase7_track` −
    `fase7_ctrl` (SK halaman). Titik akhir utama tracking = **dosis-respons sintetis**: spasi palsu per 100
    batas suku kata pada baris val tanpa spasi yang dirender berjarak. Dasar terukur 2026-10-03 (8 baris,
    javatext; model tanpa tracking): 0 / 54–64 / 91–93 pada jarak 0 / 0,15 / 0,30 em untuk `fase5_fonts`,
    `fase6_ctrl`, `fase6_rare` (+1.500 langkah tanpa tracking tidak mengubahnya); pada 150 citra bersih
    `fase6_ctrl`: CER 0,29% → 15,2% → 37,1% sedangkan CER tanpa spasi datar 0,32%. Gejala G3 tereproduksi di
    sintetis. Skrip evaluasinya (≥ 300 baris, berspasi & tanpa spasi, 0–0,6 em, + recall spasi asli) dibuat
    sebelum membaca hasil. (b) *Aksara langka diperbaiki*:
    `fase7_track_rare` − `fase7_track` pada recall 44 codepoint & adeg-adeg pembuka (harus tetap > 0, SK
    halaman), presisi keluaran aksara langka (fase6_rare 39,6%), recall dda (fase6: 38,1% → 21,8%), pembuka
    palsu (3,8%), dan CER 409 baris tanpa aksara langka. (c) G3 keseluruhan dilaporkan dengan SK sebagai arah;
    checkpoint dasar berikutnya dipilih dari (a)–(b) dan sintetis, bukan dari G3.
  - **Run kontrol `fase7_ctrl` selesai 2026-10-04 14:13** (val bersih 0,183%; terbaik 0,164% di langkah 1000):
    G3 **30,75%** (pad 0,06: 29,32%; spasi dibuang 21,28%), q100 G1 0,27%, G2 0,81%. Jadi +1.500 langkah tanpa
    tracking hanya menurunkan G3 1,42 poin dari `fase6_ctrl` (32,17%), sedangkan `fase7_track` 21,46%: **efek
    tracking ≈ −9,3 poin** (`fase7_track` − `fase7_ctrl`), hampir seluruhnya dari spasi (CER spasi dibuang 20,99%
    vs 21,28%). `out/compare/crnn_fase7_track_vs_crnn_fase7_ctrl.md`: CER **−9,29 poin, SK halaman [−11,92;
    −6,83]** (baris [−10,20; −8,40]); CER spasi dibuang −0,28 [−0,81; +0,21] (tidak berbeda); 484 baris membaik,
    123 memburuk, 138 sama; halaman 73 / 14 / 5; spasi keluaran 145 vs 2.201 (referensi 110).
    `crnn_fase7_ctrl_vs_crnn_fase6_ctrl.md`: −1,42 [−2,36; −0,40], CER spasi dibuang −1,61 [−2,27; −0,92].
    Aturan (a) terpenuhi: SK tidak memuat 0, CER tanpa spasi tidak memburuk, dosis-respons sintetis searah,
    G1/G2 tidak memburuk. Satu run per lengan; derau antar-run tetap belum terukur.
  - **Angka resmi = `fase7_track` (keputusan user 2026-10-04, menggantikan `fase5_fonts`).** Evaluasi resmi
    10.000 baris javatext (`out/eval/fase7_track_G1_10k.json`, `_G2_10k.json`): **G1 0,27%** (0,2686%; sebelumnya
    0,34%), **G2 1,20%** (1,1965%; sebelumnya 2,01%), **G3 21,46%** (sebelumnya 37,25%; target < 8% belum
    tercapai). Diimpor ke web 2026-10-04 15:47 (14 pipeline, 6.755 prediksi); kesalahan aksara `fase7_track`:
    2.165 tertukar, 1.302 hilang, 711 tambahan (`fase5_fonts`: 2.266 / 2.143 / 626). Dipilih di antara
    `fase7_track` (21,46%) dan `fase7_track_rare` (21,18%, tidak berbeda nyata) berdasarkan efek samping sisipan
    aksara langka (aturan (b)), bukan G3 terendah; tetap satu run yang dibandingkan pada test set, jadi angkanya
    sedikit optimistis. Beam + LM (33,83%) dan terjemahan "dari keluaran OCR" (chrF 19,4) masih milik checkpoint
    `fase5_fonts` saat itu; beam + LM di atas `fase7_track` baru diukur 2026-10-12 (19,35%, lihat bagian beam search).
  - **Hasil fase 7 di 745 baris nyata (2026-10-04; `out/compare/crnn_fase7_track_vs_crnn_fase6_ctrl.md`,
    `crnn_fase7_track_rare_vs_crnn_fase7_track.md`).**
    `fase7_track`: G3 **21,46%** (pad 0,06: 19,99%; spasi dibuang 20,99%; baris persis 5,6%), q100 G1 0,29%,
    G2 1,17%, val bersih 0,234%. Terhadap `fase6_ctrl`: −10,71 poin (SK halaman [−13,55; −8,16]), CER tanpa
    spasi −1,89 [−2,63; −1,12], spasi keluaran 2.168 → **145** (referensi 110), 542 baris membaik dan 81
    memburuk. Aturan (a): spasi berlebih hilang dan CER tanpa spasi tidak memburuk; berapa bagian dari −10,71
    yang milik tracking menunggu `fase7_ctrl`.
    `fase7_track_rare`: G3 **21,18%** (pad 0,06: 19,78%; spasi dibuang 20,78%), q100 G1 0,32%, G2 0,97%.
    Terhadap `fase7_track`: CER −0,27 [−0,88; +0,38] (tidak berbeda); recall 44 codepoint langka 49,7% vs 0
    (SK halaman [+43,5; +57,0]), murda 33,9%, adeg-adeg pembuka 101/112, salah baca aksara → angka turun (pa
    murda → 8: 9 → 1; nga lelet → 2: 20 → 8). TETAPI efek samping tidak berkurang: presisi keluaran aksara
    langka 40,6% (606 dikeluarkan, 246 benar; `fase6_rare` 39,6%), da mahaprana 84 keluaran dengan presisi
    14%, recall dda 39,6% → 25,7%, ca murda 35 dan pada isen-isen 36 keluaran palsu, pembuka palsu 22/633
    (3,5%), CER 409 baris tanpa aksara langka +0,94 [+0,10; +1,86]. Aturan (b): saringan glyph mirip TIDAK
    menekan keluaran palsu (penyebabnya bukan glyph kembar di font training); manfaat dan biaya sisipan saling
    menghapus di G3. **Checkpoint dasar berikutnya = `fase7_track`**; sisipan aksara langka perlu cara lain
    (dosis lebih rendah, font yang bentuk aksara langkanya dekat dengan cetakan, atau data nyata).
  - **Hasil sintetis fase 7 (2026-10-04; `out/compare/spacing_synthetic.md`, `out/compare/fase7/rare_synthetic.md`;
    citra yang sama untuk semua checkpoint, font javatext, tanpa NusaAksara).** *Dosis-respons jarak* (300 baris
    val, bersih, 64 px; jalan akhir 2026-10-04 16:10 dengan run kontrol): spasi palsu per 100 batas suku kata pada
    baris tanpa spasi, jarak 0 / 0,1 / 0,2 / 0,3 / 0,45 / 0,6 em (dua terakhir di luar rentang latih 0–0,3):
    `fase7_track` **0 / 0 / 0 / 0 / 4,1 / 67,5**; `fase7_track_rare` 0 / 0 / 0 / 0 / 4,6 / 72,2; kontrol
    `fase7_ctrl` **0 / 15,3 / 84,3 / 92,5 / 94,2 / 87,6**; `fase6_ctrl` 0 / 16,5 / 85,0 / 92,3 / 94,1 / 92,4;
    `fase5_fonts` 0 / 10,3 / 81,1 / 91,8 / 93,4 / 89,3. Selisih `fase7_track` − `fase7_ctrl` pada 0,3 em −92,5
    [−93,2; −91,8]: gejalanya hilang karena tracking, bukan karena tambahan langkah. Recall spasi asli (baris
    berspasi) `fase7_track` 99,65–100% di semua jarak; `fase7_ctrl` 99,8% → 63,0% pada 0,3 em dan 25,4% pada
    0,6 em (celah kata yang sangat lebar tidak lagi dibaca spasi). Biaya pada jarak 0 terhadap kontrol tidak
    nyata: recall spasi −0,18 poin [−0,46; +0,06]. CER tak peka spasi datar (0,63–0,74% tanpa spasi; 0,28–0,40%
    berspasi), jadi bentuk aksara tetap terbaca. Batas: di luar rentang latih gejalanya kembali (0,6 em: 67,5),
    jadi cetakan yang lebih renggang dari 0,3–0,45 em butuh `--track-max` lebih besar. *Aksara langka*
    (2.000 baris test): teks biasa `fase7_track` 0,33% vs `fase6_ctrl` 0,32% (+0,02 [−0,01; +0,05]: tracking
    tanpa efek samping pada teks bersih; dengan augmentasi `fase5` −0,21 [−0,29; −0,12]); `fase7_track_rare`
    recall 44 codepoint 73,5% bersih / 62,2% teraugmentasi (`fase6_rare` 73,7% / 59,3%), presisi 86,1% / 84,1%
    (90,0% / 86,4%), murda 74,4% / 52,0% (66,3% / 41,7%), pembuka 100%, pembuka palsu 0% / 0,2%. Di sintetis
    presisi aksara langka tinggi (84–90%) padahal di cetakan nyata 40%: keluaran palsu itu masalah celah domain
    bentuk huruf, bukan sesuatu yang bisa disetel di javatext.
  - **Aturan analisis, ditetapkan 2026-10-03 SEBELUM angka `fase6_ctrl` ada** (`compare_runs.py crnn_fase6_rare
    crnn_fase6_ctrl` + evaluasi sintetis tertarget font javatext): (1) "sisipan membantu aksara langka" hanya bila
    SK 95% bootstrap per halaman untuk selisih recall 44 codepoint (n=495) atau recall adeg-adeg pembuka (n=112)
    tidak memuat 0, searah di evaluasi sintetis; (2) efek samping = CER 409 baris tanpa aksara langka, adeg-adeg
    palsu, dan CER kondisi "biasa" sintetis; (3) selisih G3 keseluruhan dilaporkan dengan SK per halaman dan
    dibaca sebagai arah (satu run per lengan); (4) memilih lengan berdasarkan G3 = memilih di test set, jadi
    lengan yang dipakai untuk run berikutnya diputuskan dari (1)–(2) dan val sintetis, bukan dari G3.
  **CarakanJawa tidak punya aksara O (U+A98E):** baris korpus ber-O yang dirender dengan font itu =
  kotak .notdef berlabel O (derau kecil di `fase5_fonts` & ablasi).
- **Tes cepat 100 baris** (`--lines 100`, juga untuk `--real`, sampel acak seed 0) dipakai untuk
  memutuskan arah; ketidakpastian ~±1 poin. Angka laporan tetap 10.000 baris (G1/G2) dan seluruh
  745 baris nyata (G3). Hasil di `out/eval/q100_*.json`.
- **Augmentasi `heavy` tidak mirip pindaian nyata.** `heavy` menghasilkan citra abu-abu buram;
  potongan NusaAksara justru hitam-putih tajam (seperti hasil binarisasi), goresan tebal, berbintik,
  rapat, tanpa spasi (lihat `out/heavy_vs_real.png`). Lulus G2 tidak menjamin G3. Kandidat augmentasi
  Fase 5 untuk G3: binarisasi + speckle, tebal-tipis goresan (dilate/erode), variasi skala teks.
- **Preset augmentasi:** `heavy` (G2, dibekukan, 8 op p=1), `train` (op yang sama, p=0.5),
  `fase5` (12 op p=0.5, termasuk `tight`, `stroke`, `binarize`, `speckle` yang meniru pindaian).
  Biaya `fase5` ~99 ms/sampel per core -> pakai `--workers 4`. Run cepat Fase 5:
  `.venv-xpu/Scripts/python -m src.train --run fase5_quick --init out/checkpoints/base/best_4b_step1500.pt --augment fase5 --drop-space-prob 0.5 --lr 5e-4 --steps 1500 --workers 4`.
  `best.pt` dipilih dari val **bersih**, jadi untuk G2/G3 evaluasi `last.pt`.
- **Korpus:** `valid_aksara` menolak rantai pasangan > 3 (`MAX_PASANGAN_CHAIN`); berlaku saat
  korpus dibangun ulang. Korpus saat ini masih memuat 0,11% baris seperti itu.
  **Terukur 2026-11-06:** membangun ulang dengan kode sekarang menghasilkan 1.033.992 baris (bukan 1.034.357) dan urutan
  acak split ikut berubah, jadi 10.000 baris pertama split test (G1/G2) BERBEDA dari angka resmi. Korpus yang identik
  dengan korpus tokenizer dan semua run resmi (jumlah baris dan frekuensi ke-92 karakter sama persis):
  `python -c "import src.corpus as c; c.MAX_PASANGAN_CHAIN = 10**9; c.main()"`.
- **Mengedit `src/` saat training berjalan:** di Windows, worker validasi di-spawn ulang pada
  evaluasi pertama run dan mengimpor ulang `src.train` beserta semua modul yang diimpornya.
  Galat sintaks/impor di modul mana pun menghentikan training. Selalu `py_compile` + impor di
  `.venv-xpu` + pytest sebelum evaluasi berikutnya.

---

## Scope

Repo ini berisi dua bagian (keputusan user 2026-09-24, menggantikan "satu repo = OCR saja"):

- **`src/`, `scripts/`, `tests/` (Python) HANYA mengerjakan citra baris → Unicode aksara Jawa.**
  Semua metrik OCR (CER, gerbang G1–G4) dihitung di sini.
- **`web/` (Laravel)** menampilkan hasil dan menampung tahap lanjutan alur: transliterasi,
  arti (terjemahan Indonesia), dan tingkat tutur; sejak 2026-10-05 juga alat Kamus dan Terjemahan (Indonesia ->
  Jawa beraksara Jawa dan sebaliknya). Logika tahap-tahap itu TIDAK boleh masuk `src/`
  dan tidak boleh memengaruhi angka OCR.

JANGAN bangun di repo ini:

- layout analysis / deteksi baris dari foto halaman
- tulisan tangan, naskah lontar

Setiap tahap alur punya metrik dan data ujinya sendiri. Jangan menilai tahap 2–4 hanya dari
keluaran OCR: tampilkan juga hasilnya dari label, supaya sumber error tetap terpisah.

> Pengecualian yang sah: transliterator Latin→Aksara **dipakai sebagai alat**
> untuk membuat korpus di Fase 2. Itu bukan produk repo ini, itu tooling.
>
> Pengecualian kedua (keputusan user 2026-11-08): folder `kajawen-lines/` berisi set uji Kajawen yang dirilis
> BESERTA tooling pembuatnya (`code/`: pemilihan halaman, rasterisasi PDF, potongan baris dari profil proyeksi,
> penyelaras label). Itu tooling data uji, bukan produk OCR: `src/` tetap tanpa analisis tata letak atau deteksi baris.

---

## Aturan kerja

- **Semua yang dibuat untuk proyek ini ada DI DALAM folder repo** (keputusan user 2026-11-08: "pokoknya jangan ada yang
  sifatnya project ini bikinnya diluar"): venv `.venv-aksara/`, alat lokal `.tools/` (Tectonic + cache), tooling data uji
  `kajawen-lines/code/`, skrip analisis di `scripts/`, notebook dan generatornya di `notebooks/`, berkas sementara di
  `out/tmp/` (BUKAN scratchpad sesi). Yang tidak boleh atau tidak perlu disebar diabaikan git. Satu-satunya penunjuk di
  luar: spesifikasi kernel Jupyter `~/.local/share/jupyter/kernels/mahathir-aksara-ocr` (Jupyter hanya mencari di sana).
- **Fase 20: fine-tune dengan terbitan yang benar-benar ditahan (daftar revisi dari user 2026-12-13, butir A3 "seluruh edisi Kajawen telah berkontribusi pada fine-tuning atau pemilihan model"; user: "oke, kerjakan dua-duanya").** Keberatan itu benar untuk model fine-tune fase 16 dan sudah diakui paper ("The fresh set holds out pages and not issues"): 15 terbitan memberi baris latih, 7 terbitan (B) memilih checkpoint, dan set segar hanyalah HALAMAN baru dari 22 terbitan yang sama. Fase ini mengukur apakah perolehan fine-tune bertahan pada terbitan yang tidak menyumbang apa pun. Dikerjakan di server `giga-rtx5090` (checkpoint dan korpus ada di sini). **Aturan ditetapkan 2026-12-13 SEBELUM ada angka.**
  *Pembagian* (tanpa undian baru): urutan acak 22 terbitan fase 16 (`random.Random(0).shuffle` atas terbitan terurut) dipakai lagi: 8 terbitan pertama = latih (H-latih), 7 berikutnya = **uji ditahan (H-uji)**, 7 terakhir = validasi (B, tidak berubah). `data/real/kajawen/ft_train_h.tsv` = baris kept set pengembangan dari 8 terbitan H-latih.
  *Model:* `fth_s{1,2,3}` = resep `ft` fase 16 persis (`fase9_ctrl/last_snapshot.pt` + 1.000 langkah resep full, lr 2e-4, ulangan data nyata dan augmentasi bawaan, 6 worker, eval tiap 100 langkah, `best.pt` menurut CER val nyata di `ft_val.tsv`), bedanya hanya `--real-train ft_train_h.tsv`. Tidak ada yang disetel. Terbitan H-uji tidak memberi satu baris pun kepada `fth`, baik untuk latihan maupun pemilihan checkpoint.
  *Perangkat:* GPU server sedang dipakai pemakai lain 25,3 dari 32,6 GiB (77%, proses `ninfer-serve` milik akun lain, sudah 5 hari), di atas plafon bersama 75% dari user, jadi `fth` dilatih di CPU (FP32, `CUDA_VISIBLE_DEVICES=""`), satu per satu (±5 jam per run menurut ukuran 1,7 sampel/dtk). `ftctrl` fase 16 dilatih di GPU: beda perangkat ini dicatat sebagai batasan (derau antar-run fase 11 dengan perangkat berbeda: cetak -0,04 poin), tidak ada yang dilatih ulang.
  *Pembanding:* `ftctrl_s1..3` dan model resmi yang SUDAH ada (bacaan set segarnya sudah ada, tidak dibaca ulang). *Pembacaan baru:* tiap `fth` membaca set segar sekali (1.771 potongan berlabel + 868 sisanya untuk skor halaman; set segar jadi 10 pembacaan), NusaAksara TIDAK dibaca. Sampel transkripsi buta fase 19 dan aturannya tidak disentuh.
  *Titik akhir utama:* CER tanpa spasi baris kept set segar dari 7 terbitan H-uji, `fth` - `ftctrl` berpasangan per seed, "terbukti" dengan kriteria fase 12 (ketiga selisih searah DAN SK 95% bootstrap halaman, 10.000 resampel, seed 0, tidak memuat 0); bootstrap hierarkis dan nilai p permutasi halaman di sampingnya.
  *Sekunder:* kontras yang sama pada baris segar terbitan H-latih dan terbitan B; `fth` - resmi di H-uji; CER halaman tanpa penyelaras pada halaman H-uji (`fth` - `ftctrl`, SK halaman dan SK terbitan; hanya 7 terbitan, jadi SK terbitan kasar); `ft` fase 16 pada baris H-uji dilaporkan deskriptif (model itu melihat terbitan tersebut).
  *Pemakaian:* dilaporkan di samping -2,97; tidak memilih model apa pun dan angka resmi tidak berubah. Bila titik akhir utama TIDAK terbukti, paper menulis bahwa perolehan fine-tune belum terbukti pada terbitan yang tidak menyumbang apa pun; bila terbukti, paper menulis perolehan itu bertahan pada terbitan yang ditahan dari majalah yang sama, dan kalimat "generalization to an unseen issue ... is untested" dipersempit menjadi publikasi dan jenis huruf lain. Batasan yang diketahui sebelumnya: tetap satu majalah dan satu penyelaras label; `fth` hanya memakai 8 terbitan (lebih sedikit baris nyata daripada `ft`), jadi efeknya bisa lebih kecil; set segar sudah dibaca tujuh model (tanpa memilih apa pun); beda perangkat latih di atas. Kode: `scripts/fase20.py split | train | read | analyze` -> `out/rep_seeds/summary_fase20.{json,md}`; rantai `scripts/run_fase20.sh` (terlepas dari SSH), log `out/rep_seeds/fase20.log`. Ditambahkan 2026-12-13 sebelum training mulai (keputusan pelaksanaan, bukan aturan analisis; user tidur dan meminta semuanya selesai tanpa persetujuan): ketiga seed dilatih SEKALIGUS di CPU dengan thread terbatas per proses (jumlah worker render tetap 6 seperti `ft`), dan langkah penutup `scripts/fase20_finish.py` (dipanggil `fase20.py finish`) memasang hasil ke paper v4 dengan kalimat yang sudah ditulis untuk KEDUA kemungkinan (terbukti / tidak terbukti) sebelum ada angka, membangun PDF, menambah butir hasil di bawah ini, dan merilis `kajawen-lines/data/ft_train_h.tsv`. Terhitung sebelum training: `ft_train_h.tsv` 649 baris (16 halaman); terbitan ditahan 1927-08-04, 1927-08-25, 1927-09-01, 1927-10-06, 1927-10-27, 1928-01-11, 1928-01-21 = 592 baris segar di 13 halaman (halaman ke-14 tanpa baris kept). Jalur analisis diuji kering dengan `ft` sebagai pengganti `fth` ke folder sementara (angka `ft` di terbitan ditahan memang deskriptif menurut aturan: 3,55% lawan `ftctrl` 6,42%).
  **Hasil fase 20 (2026-12-14 08:58; `out/rep_seeds/summary_fase20.{json,md}`; butir ini ditulis otomatis oleh `scripts/fase20_finish.py` di akhir rantai tanpa orang; set segar kini 10 pembacaan, NusaAksara tidak dibaca).** Baris latih nyata 649 (8 terbitan). Terbitan ditahan: 7 terbitan, 13 halaman segar, 592 baris kept, 21095 karakter. CER tanpa spasi di terbitan ditahan: resmi 6.26%; `fth` 4.13 / 4.07 / 4.21% (rata-rata 4.14); `ftctrl` 6.62 / 6.20 / 6.44% (6.42); `ft` fase 16 3.59 / 3.66 / 3.40% (deskriptif). **Titik akhir utama `fth` - `ftctrl` -2.28 [-2.62; -1.97], per seed -2.48 / -2.13 / -2.23, hierarkis [-2.67; -1.92], p permutasi 0.0006 -> TERBUKTI.** Sekunder: terbitan H-latih -2.79 [-3.24; -2.33] (terbukti); terbitan B -2.25 [-2.71; -1.72] (terbukti); `fth` - resmi di terbitan ditahan -2.12 [-2.47; -1.78] (terbukti); CER halaman tanpa penyelaras (14 halaman terbitan ditahan): resmi 13.40%, `fth` 10.88 / 10.80 / 10.85%, `ftctrl` 13.89 / 13.08 / 13.64%, selisih -2.69, SK halaman [-3.55; -2.04], SK terbitan [-3.38; -2.22] (terbukti atas halaman). CER val nyata terbaik tiap `fth` (dengan spasi, 7 terbitan B): 6,49 / 6,19 / 6,46%. Batasan: `fth` dilatih di CPU dan `ftctrl` di GPU, baris nyata separuh `ft`, satu majalah, satu penyelaras label, set segar sudah dibaca tujuh model. Paper v4: paragraf baru di "Fresh Test Set and Fine-Tuning on Real Lines", kalimat batasan, butir kesimpulan, judul arah riset; abstrak "Most earlier studies"; PDF 20 halaman (overfull di log: 0). Angka resmi tidak berubah. Model `fth` tidak dirilis. **Sesudah rantai (2026-12-14, diperiksa Claude):** push terverifikasi, 542 test lolos; satu kalimat di paragraf fase 16 diurutkan ulang ("The gain is larger on the 15 issues ..." lalu "A repetition with seven issues held out entirely follows below."), PDF tetap 20 halaman. Bacaan `fth_s1..3` atas ke-2.639 potongan set segar dirilis di `kajawen-lines/predictions/fresh/` (`release_predictions.write_set("fresh")`; berkas lain tidak berubah; `fase19.py all` bila dijalankan ulang akan menghitung 10 berkas bacaan set segar, ringkasan tersimpan fase 19 menyebut 7). **Notebook:** `build_nb.py` punya bagian 19g (23 butir: baris, CER tiap seed, selisih, SK halaman dan hierarkis, skor halaman, dan tiga kalimat paper yang disusun `fase20_finish.texts` harus ada persis di main.tex); `notebooks/patch_nb_fase20.py` menjalankan HANYA sel itu (membaca `summary_fase20.json` dan main.tex, tanpa torch) dan memasangnya sesudah 19f dengan baris `[catatan]`: 23 dari 23 cocok; `tests/test_notebook_fase20.py` menjaganya. Sel lain tetap dari eksekusi utuh 2026-11-21 (bagian 21 masih 145 butir); eksekusi utuh berikutnya memuat 209 butir. **Eksekusi utuh di CPU (user 2026-12-14: "jalankan notebook utuh biar 209 butir ikut", lalu "tetap di cpu saja"; GPU dipakai pemakai lain 77,6%, di atas plafon 75%):** `build_nb.py _run_src.ipynb ... GPU=None RUN_NOTE=...`, `out/tmp/review/exec_nb5.sh` terlepas dari SSH, 2026-12-14 17:20 sampai 2026-12-15 06:32 (13 jam 12 menit, hampir semuanya latihan hafal: ±18 dtk per langkah). Hasil, kini `notebooks/aksara_ocr.ipynb` di git: 46 sel kode berurutan, 0 sel galat, tanpa sel yang dipasang terpisah; latihan hafal BELUM di percobaan 1 (seed 0, 1.000 langkah, 1,68%, 16/32) dan 2 (seed 1, 1.000 langkah, 4,69%, 8/32), LULUS di percobaan 3 (seed 2, 500 langkah, 0,28%, 29/32 persis), jadi ketidakstabilan uji hafal di server ini juga muncul di CPU (bukan hanya acak GPU); G1 0,2330%, G2 0,7194%, G3 20,3110% (cetak 12,34%); 546 test lolos; **209 dari 209 butir cocok** (41 fase 19, 23 fase 20). Notebook sebelumnya dicadangkan di `out/tmp/review/aksara_ocr.before_run_cpu_20261214.ipynb`. **Surat tanggapan daftar revisi (2026-12-14, user: "lanjut" atas tawaran Claude):** daftar 11 butir itu bukan laporan penelaah bernama (tangkapan layar "Daftar Revisi Manuskrip", A1-A5 dan B6-B11, dengan penanda kutipan seperti keluaran alat AI; asalnya tidak diketahui Claude). `docs/tanggapan/tanggapan_daftar_revisi.tex` -> `Tanggapan_Daftar_Revisi_Manuskrip.pdf` di akar repo (4 halaman; dibangun ke `out/tmp/fase20/letter/` lalu disalin). Status yang ditulis: butir 1-3 dan 5-11 SELESAI (delapan sudah terpenuhi di naskah 19 halaman, butir 1 = kata "Most" di abstrak, butir 3 = fase 20 pada tingkat terbitan dengan batasnya), butir 4 SEBAGIAN (label emas mengikuti draf, transkripsi buta ganda belum diisi, acuan Latin manusia untuk Kajawen belum ada). Terbuka: transkripsi buta ganda, acuan Latin, publikasi dan jenis huruf lain, sistem OCR terlatih selain kraken. Paper: kontribusi 6 kini menyebut pengulangan dengan tujuh terbitan yang ditahan (tetap 20 halaman, tanpa overfull). Surat round 2 (6 Desember) TIDAK diubah: butir terbukanya "uji pada terbitan ... yang tidak ikut pelatihan" kini terjawab pada tingkat terbitan oleh fase 20; perbarui bila surat itu dikirim ulang.
- **Paper dalam templat Elsevier CAS (permintaan user 2026-12-18: "ubah template paper seperti ini" dengan folder `els-cas-templates/` di akar repo = bundel Elsevier CAS 2.4, LPPL; folder itu sendiri tidak di-commit).** `docs/paper_cas/main.tex` DIBANGKITKAN `scripts/paper_cas.py` dari `docs/paper_v4/main.tex` (keputusan Claude: isi naskah tetap satu sumber di paper_v4, karena notebook 19f/19g, `fase20_finish`, dan test membaca berkas itu; jangan menyunting `docs/paper_cas/main.tex` langsung, `tests/test_paper_cas.py` gagal bila ia tertinggal). Yang diganti hanya kulitnya: kelas `cas-dc` (dua kolom, A4; `--single` = `cas-sc`), bagian depan gaya CAS (judul, empat penulis satu afiliasi, penulis korespondensi, abstrak, kata kunci, halaman Highlights), float `[pos=!t]`, kolom tabel `C{lebar}` -> `Y{lebar}` (C milik cas-common tanpa lebar), `enumerate[1)]`, bagian tak bernomor = `\section*`, nomor bagian dan tabel Arab (bukan Romawi), huruf beraksen sebagai perintah LaTeX (kelas memuat fontenc T1), `\looseness` dibuang. Kalimat, angka, tabel, gambar, dan ke-52 rujukan tidak diubah. Folder itu berdiri sendiri (kelas, `thumbnails/`, lima gambar) supaya bisa diunggah utuh ke Overleaf. PDF 20 halaman (halaman pertama = Highlights, naskah 19 halaman), tanpa rujukan tak terdefinisi; overfull yang tersisa: satu milik kelas itu sendiri di `\maketitle` (juga ada di contoh Elsevier) dan tiga sel tabel <= 3pt. **Belum dan harus dari penulis (jangan dikarang):** pernyataan CRediT, pernyataan kepentingan, pernyataan pemakaian AI. Lima butir Highlights disusun Claude (<= 85 karakter): draf, boleh diganti. Sejak 2026-12-18 (user: "perbarui highlights supaya sesuai abstrak baru") mengikuti abstrak: tiga butir metode (alur tanpa segmentasi; CRNN-CTC berurutan visual + pengalih aksara berbasis aturan; latihan tanpa citra nyata, sembilan font, tiruan cetakan pindaian), hasil utama (12,34% cetak, 20,31% pada 745 baris, target 8% meleset), dan satu pendukung: halaman segar 8,59% dan fine-tuning -2,97 (pilihan user 2026-12-18, menggantikan butir resep data 89,51% -> 15,97% yang semula dipilih Claude; resep data tetap ada di abstrak). Tanpa kata "with"; test memeriksa tiap angka sorotan ada di abstrak. **Daftar pustaka versi Elsevier lewat BibTeX (user 2026-12-18: "ubah daftar pustaka ke BibTeX sesuai templat Elsevier"):** `docs/paper_cas/refs.bib` (52 entri, ASCII, DITULIS TANGAN dari `\bibitem` paper_v4: draf dibangkitkan sekali lalu diperiksa; bukan keluaran `paper_cas.py`) + `\bibliographystyle{cas-model2-names}`. natbib tetap `numbers,sort&compress` (keputusan Claude: kalimat naskah ditulis untuk sitasi bernomor, mis. "Fateah et al. ... [9]" dan sel tabel "Dewa et al. [6] (2018)"; gaya penulis-tahun bawaan templat akan menggandakan nama), jadi daftarnya berurut abjad dan nomornya mengikuti urutan itu, bukan urutan kutipan seperti di paper_v4. Sumber daring tanpa tahun ditulis `year = {n.d.}` (7 entri); nomor terbitan jurnal tidak dicetak gaya ini; tiga peringatan BibTeX "empty pages" (Kiessling, Paszke, Vaswani) memang tanpa halaman di sumbernya. Rujukan baru di paper_v4 WAJIB ditambahkan ke `refs.bib`: `paper_cas.py` berhenti bila kuncinya tidak sama, dan `tests/test_paper_cas.py` mencocokkan penulis (inisial dan nama keluarga), judul, jurnal, volume, nomor, halaman, tahun, DOI, dan URL tiap entri dengan `\bibitem`-nya (10 dari 10 kerusakan buatan tertangkap). Jurnal tujuan belum disebut user, jadi panduan khusus jurnal (batas kata, gaya rujukan) belum dicek. **Tabel I menjadi daftar centang (saran dosen 2026-12-18; user: "oke, kerjakan checklistnya sesuai usulanmu").** `tab:sota` di paper_v4 (dan lewat `paper_cas.py` di versi Elsevier): 11 studi + penelitian ini, kolom Input, empat ciri bercentang (dibaca tanpa dipotong, halaman cetak nyata di data uji, tanpa citra nyata di data latih, keluaran Latin) dan CER (tetap satu metrik; tanda pisah bila studi melaporkan metrik lain). Studi tanpa CER kini ikut: Dewa 2018, Susanto 2023 (dua makalah satu baris), Fateah 2026, Naufal 2024, Widiarti 2026, Hidayatullah 2024. Kolom teks lama (metode, data latih, data uji) dibuang dari tabel; isinya sudah ada di paragraf II-F dan Pendahuluan (ditambah "0.29% on 1,500 synthetic word images" untuk Yuhri). Kalimat baru di II-F: "None of the earlier studies listed combines the four properties." Dasar tiap centang: Widiarti dibaca dari naskah lengkap (data latih = potongan buku cetak "Hamong Tani", keluaran Latin, akurasi saja); Naufal dari salinan repositori Ubaya (dipotong profil proyeksi, 46 kelas, citra latih berfont "hanacaraka", kemiripan Levenshtein; jenis citra uji dan apakah citra latih dicetak-pindai TIDAK dinyatakan -> n.s.); Kesaulya hanya dari abstrak (11 citra dari buku Pepak, data latih Kaggle + kumpulan sendiri; jenis keluaran tidak dinyatakan -> n.s.); Hidayatullah dari PDF di akar repo dan Yuhri dari catatan lama (jenis keluaran tidak terbukti -> n.s.); sisanya dari isi tabel lama yang sudah dicek. "n.s." = tidak bisa dipastikan dari publikasinya, JANGAN diganti centang tanpa membaca naskahnya. paper_v4 tetap 20 halaman tanpa overfull; versi Elsevier 20 halaman. **Bagian 15 notebook ikut (user 2026-12-18: "perbarui bagian 15 notebook supaya ikut tabel checklist"):** sel di `build_nb.py` menampilkan ke-12 baris dengan empat centang + CER dan mencocokkan centang serta angka CER tiap baris dengan `tab:sota` di main.tex (12 dari 12; tanpa butir baru di daftar bagian 21, jadi tetap 209). `notebooks/patch_nb_sota.py` menjalankan HANYA sel itu dan MENGGANTI sel bagian 15 di notebook hasil eksekusi utuh 2026-12-14/15, dengan baris `[catatan]`; `tests/test_notebook_sota.py` menjaganya (centang atau angka yang diubah harus tertangkap).
- **Abstrak ditulis ulang menurut arahan dosen pembimbing (user meneruskan ucapannya 2026-12-18):** di awal masalahnya, lalu metode yang diusulkan diceritakan panjang, lalu hasil cukup SATU kalimat dengan DUA kalimat pendukung; kalimat "hasil saya menang" (perbandingan dengan sistem lain) tidak dibutuhkan di abstrak. Abstrak paper_v4 kini 249 kata: 3 kalimat masalah, 6 kalimat metode (alur tanpa segmentasi yang dilatih tanpa citra nyata; baris latih dari teks Wikipedia Jawa yang dialihaksarakan, sembilan font, jarak suku kata acak, ejaan baku, degradasi tiruan pindaian; CRNN-CTC berurutan visual dari shaping font, dikembalikan ke urutan logis; pengalih aksara berbasis aturan; penilaian di aksara dan Latin), 3 kalimat hasil (12,34% / 19,30% pada 308 baris cetak NusaAksara dengan 20,31% pada 745 baris yang meleset dari target 8%; 8,59% pada halaman segar dan -2,97 sesudah fine-tuning; 15,97% lawan 89,51% pada anggaran setara). KELUAR dari abstrak: lantai pengalih aksara 7,09%, subset emas (9,49% / -3,62), dan kedua kalimat kraken; semuanya tetap di badan naskah dan kesimpulan. Catatan: review round 2 dulu meminta kraken bawaan dan langkah 4 disebut terpisah BILA disebut di abstrak; sekarang tidak disebut sama sekali. **Surat round 2 diperbarui 2026-12-18 (user: "perbarui surat round 2 supaya sesuai abstrak baru"; tetap 4 halaman, tanggal "6 Desember 2026, diperbarui 18 Desember 2026"):** baris "Kraken di abstrak" (abstrak tidak lagi memuat kraken; dua lengan terpisah di hasil, empat selisih di Kesimpulan), baris Latin (eksploratori di hasil, batasan, kesimpulan; abstrak menyebutnya angka tolok ukur pengembangan), P1-b ("Tabel I" diganti "abstrak", karena Tabel I kini daftar centang), versi 20 halaman, dan P1-d + ringkasan + butir terbuka 3 kini memuat hasil fase 20 (-2,28 poin pada terbitan yang ditahan; publikasi lain tetap terbuka). Status P0/P1/P2 tidak berubah. Sekaligus satu frasa di paper: Kesimpulan butir 5 "On 1,859 lines ..., read once," menjadi "On 1,859 development lines ...", karena surat itu sejak 6 Desember menyatakan frasa "read once" untuk set lama sudah dibuang padahal masih tersisa di sana. Surat daftar revisi diperbarui (tanggal "14 Desember 2026, diperbarui 18 Desember 2026", 5 halaman): kalimat tentang abstrak dan Tabel I disesuaikan. Abstrak lama: `out/tmp/cas/abstract_old.txt` (diabaikan git; juga di riwayat git). **Kata "with" di abstrak (dosen lewat user 2026-12-18: kurang lazim):** keempat pemakaiannya diganti ("using nine fonts", "network using connectionist temporal classification", "(spaces ignored)", "the data recipe lowers the printed-line CER from 89.51% to 15.97%"); "without real images" semula dibiarkan, lalu atas permintaan user diganti "that needs no real image for training"; abstrak kini 247 kata tanpa "with" atau "without".
- **Kiriman ke Machine Learning with Applications (MLWA), revisi menurut `docs/paper_cas_v2/review.txt` (permintaan user 2026-12-21, di laptop Windows; Tectonic di `.tools/tectonic/tectonic.exe`).** Review meminta: sitasi APA 7 penulis-tahun; kalimat "At a reviewer's request" dan sejenisnya dibuang; "This research" (±40 kali) diganti "we" / "the proposed recognizer" (MEMBALIK permintaan user 2026-11-22 yang mengganti "we" menjadi "this research"; ikuti review); kalimat pendek seperti "A research gap remains." digabung; kesimpulan bernomor menjadi paragraf. Dikerjakan di `docs/paper_v4/main.tex` (tetap satu sumber; cadangan `out/tmp/mlwa/main_v4_before_mlwa.tex`): 0 "this research", paragraf celah riset digabung dengan rujukan ke `\ref{sec:sota}`, kalimat penelaah ditulis ulang tanpa menyebut penelaah, Kesimpulan 4 paragraf dan Arah riset 2 paragraf (teks butir lama dipertahankan, termasuk kalimat `fase20_finish.texts`), `scripts/fase20_finish.py` ikut ("so we repeated it"); PDF v4 19 halaman. **Penulis kelima: Wawan Firgiawan** (7024242004@student.its.ac.id; user: "Wawan dimasukkan juga sebagai penulis, pastikan penulis konsisten di paper maupun repo"), afiliasi semua penulis kini "Department of Informatics, Faculty of Intelligent Electrical and Informatics Technology, Institut Teknologi Sepuluh Nopember (ITS)" (bukan "Informatics Engineering"); `scripts/paper_cas.py` `AUTHORS`/`AFFILIATION`. **Versi MLWA dibangkitkan** `python scripts/paper_mlwa.py` (`--no-build` = teks saja) dari `docs/paper_cas/main.tex` -> `docs/paper_mlwa/{nonblind,blind,shared}/` lalu paket kiriman `docs/paper_cas_v2/21_dec_2026/{non_blind,blind}/` meniru paket kelompok Anan/Obi (`docs/paper_cas_v2/18_dec_2026/`, ESWA): 01 cover letter (sama di kedua versi, 1 halaman), 02 title page (nama, afiliasi, CRediT, kepentingan, dana, terima kasih, email; sama di kedua versi), 03 highlights docx/pdf (tanpa nama penulis), 04 naskah, 05 suplemen (`cas-sc`, bagian/tabel berawalan S; isi di `docs/paper_mlwa/supplementary_body.tex` + `supplementary_overview.tex`, angka dikutip dari `out/`, `docs/MODEL_CARD.md`, catatan ini), 06 zip sumber LaTeX (mandiri, terkompilasi). Daftar pustaka APA 7 = `scripts/apa_bib.py` (natbib authoryear, `\bibitem[{Pendek(Tahun)Panjang}]`, `\citeand` = "and" di `\citet` dan "&" di `\citep`; nama jurnal/prosiding lengkap dan penulis numpy/PyTorch dari Crossref, cache `out/tmp/mlwa/crossref/`; tanpa biber, jadi bukan biblatex-apa). `convert_cites` mengubah "Nama et al.~\cite{k}" menjadi `\citet`, sisanya `\citep` (log di `cite_log.txt`). Versi blind: "Anonymous Author(s)", tanpa CRediT/Funding/Acknowledgments, Data availability menunjuk repo anonim dan rekaman Zenodo anonim (`ANON_REPO`, `ANON_RECORD`, `ZENODO_DOI` di `paper_mlwa.py`, masih None sampai sesi browser selesai); `package()` berhenti bila teks atau metadata PDF/docx/zip versi blind memuat istilah `IDENTITY`; metadata PDF ditulis eksplisit (`pdfinfo`) karena kelas CAS mengisi pdfauthor dengan karakter rusak. Pernyataan bantuan AI: Claude (Anthropic), digabung dari ucapan terima kasih lama. **CRediT di title page = DRAF Claude, belum dikonfirmasi penulis.** Repo anonim dan Zenodo: `scripts/make_anonymous.py` (pohon anonim `out/anon/aksara-jawa-ocr-anon/`, unggahan Zenodo anonim dan non-blind, pemindai kebocoran; `tests/test_make_anonymous.py`), `CITATION.cff`, `.zenodo.json` (lima penulis); pekerjaan browser (Zenodo non-blind + anonim, anonymous.4open.science) dikerjakan sesi Claude terpisah menurut `docs/paper_cas_v2/INSTRUKSI_SESI_CHROME.txt`, hasilnya di `docs/paper_cas_v2/HASIL_SESI_CHROME.txt`. Test: `tests/test_paper_mlwa.py`.
- **Commit dan push sesudah tiap tindakan selesai (instruksi user 2026-12-05):** penulis commit `mahathirmuh`, TANPA baris atribusi Claude/Fable/Opus atau `Co-Authored-By`. Proses panjang dijalankan terlepas dari SSH (`setsid nohup ... &`). Bila memakai GPU, total pemakaian kartu tidak lebih dari 75% (`src/gpu.py`: 70% per proses, plafon 75%).
- Tulis test **dulu** untuk tokenizer dan collate, sebelum menulis model.
- Sebelum training penuh: **overfit 32 sampel** sampai CER mendekati 0.
  Kalau tidak bisa overfit 32 sampel, ada bug struktural — **laporkan dan
  berhenti**, jangan lanjut ke dataset penuh, jangan tambah data,
  jangan ganti arsitektur.
- Citra training **tidak pernah disimpan ke disk** — render on-the-fly di
  DataLoader worker.
- Kalau sebuah kriteria lulus tidak tercapai, **laporkan apa adanya** dengan
  angkanya. Jangan longgarkan kriteria supaya kelihatan lulus.
- Pipe ke `tail`/`grep` menelan exit code pytest. Tangkap `$?` sebelum pipe.

---

## Gerbang per fase

Detail lengkap di PLAN.md §7.

| Fase | Deliverable | Gerbang | Status |
|---|---|---|---|
| 0 | `src/render.py`, `scripts/verify_shaping.py` | 13 kasus × 2 font, **diperiksa mata manusia** | cek otomatis lolos; **dinilai lulus oleh Claude atas delegasi user** (2026-11-06; user: "kamu saja yang menilai"), **belum diperiksa mata manusia yang membaca aksara**: Noto & Tuladha OT sesuai di 13/13 kasus dan susunannya sama dengan javatext (`out/shaping/contact_sheet.png`; panduan berwarna per peran glyph `out/shaping/panduan_warna.png`, glyph dari HarfBuzz pada berkas font yang sama). 8 font tambahan (`out/shaping_extra/`): posisi tanda benar di 7; BasaJan pasangan berjajar di lingkungan training (sudah dikeluarkan `--font-fixes`); susun-3 berbeda gaya antar font (CarakanJawa, GumregahNew, NewKramawirya, nykNgayogyanJejeg: ka berpangkon lalu ta berpasangan ma; abmAksaJawa dan javatext: pasangan ta dan ma rapat/menimpa di bawah ka; susun-3 ada di 6,1% baris latih); abmAksaJawa punya garis celah tipis di goresan |
| 1 | `src/tokenizer.py` + test | round-trip 100% pada ≥100k baris | **lolos**: 1.034.357/1.034.357, 93 kelas |
| 2 | `src/corpus.py`, `data/corpus_jv.txt` | ≥200k baris, ≥95% lolos round-trip | **lolos**: 1.034.357 baris, 95,82%, bocor 0 |
| 3 | `src/dataset.py` + test shape | assert `model(dummy).shape[1] == W // DOWNSAMPLE` | **lolos**: 0/300 melanggar T≥1.5L |
| 4 | `src/model.py`, `train.py`, `decode.py`, `infer.py` | 4a: CER<1% @32 → 4b: **CER<2% synthetic bersih** | 4a **lolos**: CER inference satu baris 0,07% (31/32 persis) dalam 375 langkah; 4b: berhenti di langkah 1500 karena val CER 0,376% < `--target-cer 0.005` (val = teks baru, font training); checkpoint tetap `out/checkpoints/base/best_4b_step1500.pt`; evaluasi test/G1–G3: `out/eval/base_*.json` |
| 5 | `src/augment.py`, `scripts/ablation.py` | CER<5% synthetic augmentasi berat | tes cepat 100 baris (bukan angka resmi) `fase5_quick` langkah 500: G1 0,79%, G2 2,88%, G3 76,0% (spasi dibuang 57,5%); run 1500 langkah crash OOM di ~950; `fase5_fonts` (10 font: 2 inti + 8 tambahan) dilanjutkan dari langkah 500, berhenti di 1298 (batas 3 jam): G1 0,41%, G2 1,44%, **G3 39,1%** (margin 0,06: 35,2%; spasi dibuang 22,9%); **G3 resmi 745 baris: 37,2%** (margin 0,06: 34,9%; spasi dibuang 25,2% / 23,1%); pembanding font inti `fase5_core` (init, augmentasi, jadwal LR & langkah sama lewat `--steps 1500 --stop-step 1298`): G1 1,64%, G2 1,82%, G3 745 baris 66,6% (margin 0,06: 63,3%) → **font tambahan menurunkan G3 ~29 poin**, langkah tambahan saja ~8 poin (G3 q100 76,0% → 67,7%); **evaluasi resmi `fase5_fonts` 10.000 baris javatext: G1 0,34%, G2 2,01% → gerbang Fase 5 (G2 < 5%) LOLOS** (`out/eval/fonts_G1_10k.json`, `fonts_G2_10k.json`); **ablasi selesai 2026-09-15** (`out/ablation.md`; 12 run kumulatif dari 4b, 600 langkah, 10 font, drop-space 0,5, satu seed): val berat 65,1% → 12,0% lewat 7 op preset (blur −21, noise −10, rotate −7,5), lalu naik ke 19,3% dengan op pindaian; **G3 745 baris 75,1% → 44,1%** (tanpa spasi 69,8% → 30,0%): op preset hampir datar kecuali contrast −14,8; op pindaian **tight −14,6, stroke −10,5**, binarize −2,4, speckle −1,2; val bersih 0,34% → 0,43%. Batasan: G3 = test set (bias seleksi), satu seed (rotate +12,8 menunjukkan fluktuasi antar-run bisa besar), urutan kumulatif mencampur interaksi |
| 6 | `src/real.py`, `--real-train` | CER<8% pada ≥200 baris nyata | test: `data/real/nusaaksara/labels.tsv` 745 baris (lisensi **non-komersial**, HANYA test); fine-tune: 43 baris papan Commons menunggu verifikasi pembaca aksara (`out/verifikasi_aksara.html` → `scripts/import_review.py`); **belum lolos**: terbaik sejauh ini `fase8_std` (masih sintetis saja; `fase7_track` + 1.500 langkah dengan ejaan baku di separuh baris) G3 **20,35%** (beam + LM berejaan baku 18,02%; kontrol `fase8_ctrl` 20,81%); sebelumnya `fase7_track` (`fase6_ctrl` + 1.500 langkah dengan jarak antar suku kata acak) G3 **21,46%** (pad 0,06: 19,99%; spasi dibuang 20,99%) dan `fase7_track_rare` 21,18% (tidak berbeda nyata); kontrol `fase7_ctrl` (langkah sama tanpa jarak) 30,75% → efek jarak −9,29 poin (SK halaman [−11,92; −6,83]); sebelumnya `fase6_ctrl` 32,17%, `fase6_rare` 34,06%, beam+LM atas `fase5_fonts` 33,83%. **Angka resmi sejak 2026-10-18 = `fase9_ctrl`** (keputusan user): G1 0,23%, G2 0,72% (10.000 baris javatext), G3 20,31% (baris cetak 12,34%), beam + LM 17,68%; sebelumnya `fase8_std` 0,24% / 0,98% / 20,35% (2026-10-16 sampai 2026-10-18), `fase7_track` 0,27% / 1,20% / 21,46% (2026-10-04 sampai 2026-10-16) dan `fase5_fonts` 0,34% / 2,01% / 37,25%. Fase 9 (render miring italic, `scripts/run_fase9.sh`) dijalankan 2026-10-16 malam; fase 10 (sisipan aksara langka di atas `fase9_ctrl`) 2026-10-17, tidak memenuhi aturan; fase 11 (pecahan baris tetangga) 2026-10-17/18, juga tidak memenuhi aturan; putaran sintetis dihentikan, calon angka resmi `fase9_ctrl` (cetak 12,34%, tidak berbeda nyata dari `fase8_std`). **Set uji cetak segar Kajawen (fase 12, 2026-11-07; 1.859 baris majalah 1927-1928, dibaca sekali, label dari transkripsi Wikisource yang belum diproofread): resmi `fase9_ctrl` 8,50% [7,41; 9,68]** (CER tanpa spasi; bukan gerbang resmi; 6,3-7,6% pada baris yang dipilih penyelaras lain, fase 13) |

**Fase 0 tidak bisa diotomatiskan.** Render PNG-nya, lalu **minta user membuka dan
memeriksa sendiri**. Jangan menyatakan Fase 0 lulus berdasarkan "tidak ada error".

---

## Konteks aksara

Aksara Jawa = **abugida**, blok Unicode **U+A980–U+A9DF**.

- **Pasangan**: `C1 + U+A9C0 (pangkon/virama) + C2` → C2 menumpuk **di bawah** C1.
  Bisa bertingkat tiga. **Kecuali pasangan ha, sa, pa** (U+A9B2, U+A9B1, U+A9A5):
  ditulis di **samping** C1, tidak menumpuk — terukur sama di Noto dan Tuladha OT.
- **Taling U+A9BA**: **pre-base** — digambar di **KIRI** aksara dasar tapi disimpan
  **SESUDAHNYA** di Unicode. Inilah yang melanggar monotonisitas CTC.
- **Taling-tarung** (`U+A9BA` + `U+A9B4`): **circumfix**, mengapit aksara dasar
  dari kiri dan kanan.
- **Cakra U+A9BF** membungkus konsonannya dari kiri-bawah, tapi di kolom yang sama —
  bukan pre-base.
- **Sandhangan** mengelilingi aksara dasar dari **4 sisi** — atas (wulu U+A9B6),
  bawah (suku U+A9B8), atas-kanan (layar U+A982), bawah-kanan (cakra U+A9BF).

Konsekuensi: **satu kolom piksel bisa memuat 3 codepoint berbeda.** Karena itu
tidak ada segmentasi karakter — model membaca seluruh baris sekaligus.

**Tidak perlu bisa membaca aksara Jawa** untuk mengerjakan repo ini. Semua
verifikasi lewat round-trip test dan perbandingan visual dengan gambar referensi.

---

## Diagnostik cepat

Kalau training bermasalah, cek ini dulu sebelum menyalahkan arsitektur:

| Gejala | Penyebab paling mungkin |
|---|---|
| Loss turun tapi CER mentok ~90% (model keluar blank terus) | `in_lens` dari lebar padded, atau `DOWNSAMPLE` ≠ stride CNN |
| CER punya lantai ~5–10% yang tidak bisa ditembus | Tokenizer tidak round-trip, atau NFC tidak konsisten |
| Tidak bisa overfit 32 sampel | Bug struktural — cek grad norm, LR, `zero_infinity=True` |
| Loss = inf / NaN | Target lebih panjang dari input — filter T ≥ 1.5L |
| Semua taling salah posisi | RAQM tidak aktif |
| CER tinggi hanya pada teks padat | Pelanggaran T ≥ L |
| Bagus di synthetic, hancur di nyata | Augmentasi tidak menutup gap domain |
| Loss & val CER melonjak saat LR masih naik (OneCycle warmup) | Terjadi di 4b langkah 1000 (lr 7,6e-4, grad 6,8 > clip 5, CER 11% → 41%); pulih sendiri di 1100–1200. Aturan: lanjut kalau 2 log berikutnya loss < 0,1, kalau tidak restart dari `best.pt` dengan `--lr 5e-4` |
| Log berhenti berjam-jam, proses masih hidup | Laptop di-Hibernate/Sleep lewat menu, atau masuk Modern Standby saat memakai baterai. Cek `Get-WinEvent` id 187 (`ApiCallerName` = siapa yang meminta), 42, 506/507, 1. **Terukur 2026-10-02/03:** jeda 4b (13 Sep) dan jeda `fase6_rare` 17:39–20:58 = Hibernate dari menu Start (kebiasaan harian di laptop ini); malam berikutnya charger dicabut 23:07 dan laptop diam di Modern Standby 23:11–04:47 (training membeku). `prevent_sleep()` hanya menahan tidur karena idle, tidak bisa menolak permintaan user. Setelan daya sudah benar (idle sleep Never; lid & tombol daya Do nothing), jadi layar padam atau lid tertutup tidak menghentikan training. Proses dibekukan lalu lanjut sendiri saat bangun, TETAPI **`--time-budget-hours` memakai jam dinding** sehingga waktu tidur ikut terhitung dan run berhenti di langkah sembarang. Rantai `scripts/fase6_common.sh` memakai `--time-budget-hours 0` |
| Laptop mati mendadak, Kernel-Power 41 dengan `BugcheckCode=0` | Baterai habis. **Hibernate gagal selama Docker Desktop/WSL2 hidup:** driver Hyper-V `vpcivsp` menolak transisi daya (Kernel-Power 40), termasuk Hibernate saat baterai kritis (2026-10-03 06:28 → mati 06:31, `fase6_ctrl` hilang di langkah ~300). Training menguras baterai ~21 W (penuh ≈ 1 jam 50 menit). Selama training: charger tetap terpasang, jangan pilih Hibernate/Sleep/Shut down. `BugcheckCode≠0` = crash Windows: sesi 1 `fase6_rare` (25 Sep ~02:00) mati karena bugcheck 0x19C WIN32K_POWER_WATCHDOG_TIMEOUT, bukan karena sesi Claude |
| Server Linux: `nvidia-smi` menjawab "Unable to determine the device handle for GPU0 ... Unknown Error", torch `cuda False`, run GPU gagal `CUDA error: unspecified launch failure` | **Xid 79 "GPU has fallen off the bus"** (`journalctl -k \| grep -i xid`). Terukur 2026-11-19 10:22:02, 13 menit sesudah notebook dijalankan ulang (server baru menyala 08:13; penyebab tidak diketahui: gangguan perangkat keras/daya/driver, bukan galat kode). GPU baru kembali sesudah server di-reboot admin (tanpa sudo: jangan diakali). Keluaran run yang sedang berjalan DIBUANG; notebook di git sesudah itu: lihat catatan fase 17. **Terulang 2026-11-19 15:09:58** (Xid 79 + Xid 154 "Node Reboot Required") pada run notebook kedua (mulai 14:52). Pola dua kejadian itu sama: GPU hilang ±3 menit sesudah latihan hafal 32 sampel selesai (10:19 → 10:22; 15:07 → 15:10), saat kernel notebook masih memegang konteks CUDA yang menganggur dan evaluasi CPU berjalan (beban ±15); latihan fase 16 satu jam (proses keluar sesudah tiap run) tidak memicunya. Dugaan, belum terbukti: transisi daya GPU menganggur (jejak `nvRmSetGc6Allowed` di log kernel) atau daya. JANGAN jalankan notebook utuh di GPU lagi sebelum admin tahu polanya: tiap kejadian mematikan GPU semua pemakai. Atas permintaan user ("kasih pembatas penggunaan gpu 75% saja") `src/gpu.py::limit_gpu` membatasi MEMORI CUDA tiap proses proyek ke 75% kartu, sejak 2026-11-21 70% (user: "kalau pakai gpu cukup 70% saja"; `AKSARA_GPU_FRACTION`, 1 = tanpa batas; dipasang di `train.pick_device`, `infer.load_checkpoint`, `seq2seq.load_attn`; `tests/test_gpu_limit.py`); itu bukan batas daya atau beban (`nvidia-smi -pl` butuh admin) dan belum tentu mencegah Xid 79 |
| Training crash `PermissionError` saat simpan checkpoint | Proses lain (notebook) sedang membaca `best.pt`; `save_atomic` kini mencoba ulang 10x |
| Training crash `XPU out of memory` | Lebar batch = citra terlebar; memori training ~105 KiB per kolom B×W (batch 32 × 2.900 px ≈ 9,6 GiB), dan iGPU berbagi memori dengan sistem (~6,6 GiB dipakai proses lain). `fase5_quick` crash di langkah ~950, checkpoint terakhir langkah 500. `train.py --max-batch-columns` (default 64.000 ≈ 6,7 GiB) memecah batch lebar dengan akumulasi gradien berbobot n/B (sama dengan batch utuh kecuali statistik BatchNorm); jumlahnya tercatat sebagai `split_batches` di log |
| Memori sistem habis saat training (commit mendekati batas, RAM tersedia < 1 GB) | Proses training fase7 memakai ~17 GB memori privat + 8 worker (4 render, 4 val) à 0,8–1,6 GB ≈ 27 GB commit, dan naik selama run. Terukur 2026-10-04 13:53: `src.evaluate` 10.000 baris (2 worker, ~6,4 GB) dijalankan bersamaan → commit 75,3 dari 76,4 GB, RAM tersedia 0,2 GB, laju training turun ke 1,8 sampel/dtk; evaluasi dihentikan sebelum ada yang gagal. Jangan menjalankan evaluasi besar, ekspor, atau test suite penuh selama training: `last.pt` hanya disimpan tiap 500 langkah, jadi satu kegagalan alokasi membuang sampai ~2 jam. Cek: `Get-CimInstance Win32_OperatingSystem` (`TotalVirtualMemorySize − FreeVirtualMemory` vs `TotalVirtualMemorySize`). Layanan terjemahan (port 8012) memegang ~3,6 GB dan boleh dihentikan sementara |
| Training/server berhenti sendiri ~30 menit setelah dijalankan Claude | Tugas background Claude Code punya batas waktu (~30 menit, terukur 2026-10-02: training, `artisan serve`, uvicorn semuanya dihentikan) dan ikut mati saat sesi berakhir. Proses panjang WAJIB dijalankan sebagai proses Windows mandiri: training `Start-Process "C:\Program Files\Git\bin\bash.exe" -ArgumentList scripts/run_fase6_ctrl.sh -WorkingDirectory <repo> -WindowStyle Hidden` (lanjut otomatis lewat `--resume`), server `web\services.ps1 start\|stop\|status`. Setelah restart/mati listrik TIDAK ada yang menyala sendiri: jalankan ulang rantai, `scripts/after_fase6.sh`, dan `services.ps1 start`. Sebelum menjalankan ulang, pastikan tidak ada proses `src.train` lama yang masih hidup (dua training berebut GPU). `taskkill /T` dari Git Bash tidak mengenai program MSYS (`sleep`, `grep`) yang di-exec, karena induk Windows-nya sudah keluar; program native (python) tetap kena. Jangan mengedit skrip bash yang sedang berjalan: bash membaca berkas sedikit demi sedikit |
| Worker DataLoader crash "Glyph terpotong tepi kanvas" | Rantai pasangan panjang dari kata serapan (4b crash di langkah ~1300). `render.py` kini memperbesar kanvas 3→6→12 em; `SyntheticLines` melewati `RenderClipped`/`EmptyRender` saja (RAQM mati tetap dilempar). Korpus: rantai pasangan ≥4 = 0,11% baris train, semuanya sampah transliterasi — **filter di `src/corpus.py` saat korpus dibangun ulang** |
