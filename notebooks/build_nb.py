"""Bangun notebook end-to-end proyek aksara-jawa-ocr: python build_nb.py OUT.ipynb"""

import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

cells = []


def M(src: str) -> None:
    cells.append(new_markdown_cell(src.strip("\n")))


def C(src: str) -> None:
    cells.append(new_code_cell(src.strip("\n")))


# ----------------------------------------------------------------------------------------------------------------------
M(r'''
# OCR Aksara Jawa Cetak — notebook lengkap paper
### CRNN-CTC urutan visual + transliterasi Latin, data latih sintetis. Mengikuti `docs/paper_v4/main.tex`. Server Linux + GPU NVIDIA: lingkungan, render, tokenizer, korpus, dataset, model, training, evaluasi, inferensi
__RUN_NOTE__
| Identitas | Isian |
|---|---|
| Nama / NRP / kelas | ... |
| Mata kuliah / dosen | ... |
| Repo | `github.com/mahathirmuh/aksara-jawa-ocr` (commit dicetak di bagian 1) |
| Mesin | dicetak di bagian 1 (CPU, GPU, driver, versi paket) |

Notebook ini **memanggil modul dan CLI repo** (`src/`, `scripts/`), tidak menyalin kodenya, supaya angka di sini sama dengan angka dari baris perintah. Rincian keputusan desain dan riwayat eksperimen ada di `CLAUDE.md`, rencana fase di `PLAN.md`.

| Bagian | Isi | Waktu (uji cepat, RTX 5090 + i7-12700) |
|---|---|---|
| 0 | Aturan main | – |
| 1 | Konfigurasi dan cek lingkungan | detik |
| 2 | Fase 0: render dan shaping (RAQM) | detik |
| 3 | Fase 1: tokenizer, urutan visual dan logis | detik |
| 4 | Fase 2: korpus Wikipedia Jawa, cek identik, G4 | __T_CORPUS__ (sekali) |
| 5 | Fase 3: dataset sintetis, collate, augmentasi | detik |
| 6 | Fase 4: model CRNN | detik |
| 7 | Fase 4a: overfit 32 sampel | __T_OVERFIT__ |
| 8 | Training di GPU (proses terpisah dari kernel) | 2–4 menit per resep 1.500 langkah (terukur) |
| 9 | Evaluasi G1, G2, G3 | __T_EVAL__ |
| 10 | Inferensi, beam search + model bahasa karakter | __T_LM__ |
| 11 | Test suite (pytest) | __T_TEST__ |
| 12 | Alih aksara ke Latin dan CER Latin (paper: Tabel III, V, Gambar 4) | menit |
| 13 | Uji statistik: bootstrap per halaman, uji permutasi (paper: III-D) | detik |
| 14 | Perbandingan dengan metode lain (paper: Tabel VI) | detik |
| 15 | Tabel state of the art (paper: Tabel I) | detik |
| 16 | Faktor resep latih, tiga seed per lengan (paper: Tabel VII) | detik; ±3 jam bila diulang |
| 17 | Set uji cetak kedua: Kajawen | detik |
| 18 | kraken dan pengenal lain pada data yang sama | detik; ±5 jam bila diulang |
| 19 | Dari mana sisa galat (paper: Diskusi) | detik |
| 19b | Analisis untuk menjawab review paper (fase 15) | detik |
| 19c | Set uji segar Kajawen, fine-tune pada baris nyata, koreksi Holm (fase 16) | detik; ±1 jam bila diulang |
| 19d | Audit oleh pembaca aksara: label Kajawen dan pemilahan halaman (fase 17) | detik |
| 19e | Subset emas Kajawen: 132 potongan acak sebelum saringan, dilabeli pembaca kedua (fase 18) | detik |
| 19f | Review round 2: tiga model pada subset emas, kebocoran teks, audit berbobot, manifes potongan (fase 19) | detik |
| 19g | Fine-tune dengan tujuh terbitan yang ditahan dari latihan dan pemilihan checkpoint (fase 20) | detik; ±10 jam di CPU bila diulang |
| 20 | Gambar dan PDF paper | menit |
| 21 | Pencocokan angka paper dengan hasil hitung ulang | detik |
| 22 | Ringkasan dan langkah berikutnya | – |

**Peta ke paper** (`docs/paper_v4`): III-A Dataset → bagian 4, 17; III-B Urutan visual → bagian 3; III-C Metodologi → bagian 2, 5–8, 10, 12; III-D Pengukuran → bagian 9, 12, 13; skenario 1–2 → bagian 9, 12; skenario 3 → bagian 14; skenario 4 → bagian 16; skenario 5 → bagian 18; Tabel I SOTA → bagian 15.
''')

M(r'''
## 0. Aturan main

**Tugas:** citra satu baris aksara Jawa **cetak** → string Unicode (blok U+A980–U+A9DF), urutan logis, NFC. Model dilatih **hanya dari baris sintetis** (teks korpus yang dirender dengan font lalu dirusak); data nyata hanya untuk uji.

**Invariant** (CLAUDE.md; tidak diubah tanpa diskusi):
1. Tinggi citra `H = 96`, bukan 32: tumpukan pasangan butuh ruang vertikal.
2. Render wajib lewat RAQM. Tanpa RAQM gambar tetap keluar tanpa galat, tetapi pasangan tidak menumpuk dan taling salah posisi.
3. Blank CTC = indeks 0; charset mulai dari 1.
4. `input_lengths` dihitung dari lebar citra **asli**, bukan lebar sesudah padding.
5. `DOWNSAMPLE` (4) sama dengan stride lebar CNN; diperiksa dengan assert pada keluaran model.
6. Semua string dinormalisasi NFC sebelum di-encode dan sebelum CER dihitung.
7. Training memakai urutan **visual**; decode mengembalikan ke urutan **logis**. CER selalu pada urutan logis.
8. Aturan reorder diturunkan dari HarfBuzz (uharfbuzz), tidak ditulis tangan.

**Gerbang** (PLAN.md §1.2) dan angka resmi sekarang (checkpoint `fase9_ctrl`, decode greedy):

| Gerbang | Data | Target | Resmi |
|---|---|---:|---:|
| G1 | 10.000 baris sintetis bersih, font Javanese Text (`javatext.ttf`) | < 2% | 0,23% |
| G2 | sama, augmentasi `heavy` | < 5% | 0,72% |
| G3 | 745 baris nyata NusaAksara (308 cetak, 437 tulisan tangan) | < 8% | 20,31% (cetak 12,34%) |
| G4 | round-trip tokenizer pada seluruh korpus | 100% | 100% |

Dengan beam search + model bahasa karakter, G3 resmi turun ke 17,68% (cetak 10,77%), tetapi jalur angka resmi tetap greedy.

**Data dan angka di notebook ini:**
- NusaAksara berlisensi **non-komersial** dan **hanya** dipakai sebagai test. Bawaannya (`SHOW_NUSAAKSARA = False`) keluaran notebook hanya memuat angka agregat; bila diubah ke True, keluaran bisa memuat citra dan labelnya, jadi notebook itu jangan di-commit atau disebar (folder `notebooks/` repo sudah ada di `.gitignore`).
- Angka hanya sebanding dengan angka resmi bila checkpoint, font uji (javatext), dan jumlah barisnya sama. Selain itu angkanya **uji cepat / proksi** dan ditandai begitu.
- Training dijalankan sebagai **proses terpisah** dengan log, supaya tidak ikut mati saat kernel di-restart.
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 1. Konfigurasi dan cek lingkungan

Ubah sel konfigurasi di bawah lalu jalankan semua sel. Bawaannya aman untuk "Run All": ukuran laporan (±1 jam, evaluasi di CPU), tanpa training panjang; eksperimen berjam-jam hanya berjalan bila `RUN_EXPERIMENTS = True`.

**Kernel:** pilih *Aksara Jawa OCR – Mahathir (.venv-aksara, RTX 5090)*. Bila venv itu belum ada, buat dari root repo dengan:

```bash
python3 -m venv /home/s2_giga/mahathir/trial/aksara-jawa-ocr/.venv-aksara
/home/s2_giga/mahathir/trial/aksara-jawa-ocr/.venv-aksara/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
/home/s2_giga/mahathir/trial/aksara-jawa-ocr/.venv-aksara/bin/pip install "Pillow==12.3.0" -r requirements.txt scipy pandas ipykernel nbformat nbclient nbconvert nodejs-wheel-binaries
/home/s2_giga/mahathir/trial/aksara-jawa-ocr/.venv-aksara/bin/python -m ipykernel install --user --name mahathir-aksara-ocr --display-name "Aksara Jawa OCR – Mahathir (.venv-aksara, RTX 5090)"
```

- RTX 5090 (arsitektur sm_120) butuh torch yang dibangun untuk CUDA 12.8 ke atas.
- Pillow dikunci ke 12.3.0, yang membawa HarfBuzz 14.2.1: sama dengan lingkungan training di laptop (`.venv-xpu`), karena hasil shaping bisa berbeda antar versi (BasaJan).
- `nodejs-wheel-binaries` memberi Node.js di dalam venv untuk transliterasi korpus.
- `scipy` dipakai `scripts/eval_neighbor.py` tetapi tidak tercantum di `requirements.txt`. Di laptop paket itu datang dari site-packages sistem (`.venv` dibuat dengan `--system-site-packages`); tanpa paket itu 2 test gagal.
- **TF32 dimatikan** (`NVIDIA_TF32_OVERRIDE=0`, diset di sel setup). Di GPU NVIDIA, cuDNN memakai TF32 untuk konvolusi dan LSTM secara bawaan, sedangkan model resmi dilatih dengan FP32 di iGPU Intel. Biayanya kecil karena bottleneck training di sini adalah render di CPU (lihat bagian 7).

**Repo harus bisa ditulis** (korpus, checkpoint, dan laporan ditulis ke `data/` dan `out/`). Bila repo dimiliki `root`, perbaiki sekali di terminal: `sudo chown -R $USER:$USER /home/s2_giga/mahathir/trial`.
''')

C(r'''
# === Konfigurasi ===
QUICK = False              # False: ukuran laporan, angkanya sebanding dengan paper (G1/G2 10.000 baris, G4 seluruh korpus, LM 300.000 baris, semua test; ±1 jam). True: uji cepat (±10 menit)
BUILD_CORPUS = True        # bangun data/splits bila belum ada (unduh 37 MB + transliterasi Node.js, < 1 menit di mesin ini)
CORPUS = "laptop"          # "laptop": identik dengan korpus semua run resmi (G1/G2 sebanding). "terbaru": kode sekarang (lihat bagian 4)
RUN_OVERFIT = True         # Fase 4a: overfit 32 sampel (beberapa menit)
LAUNCH = None              # None = tidak meluncurkan training. Nama resep dari bagian 8: "smoke", "base", "lanjutan", ...
WAIT_FOR_TRAINING = False  # True: sel pemantau bagian 8 menunggu sampai training yang diluncurkan selesai
CHECKPOINT = None          # None = dipilih otomatis di bagian 9 (model resmi bila ada); atau path ke berkas .pt
GPU = 0                    # indeks GPU untuk training dan inferensi. None = tanpa GPU: kernel dan semua subproses di CPU (latihan hafal jadi berjam-jam)
KERNEL_GPU = True          # False: kernel notebook di CPU dan hanya subproses (training, evaluasi, test) yang memakai GPU, jadi tidak ada konteks CUDA yang menganggur di antara sel
WORKERS = 8                # worker render DataLoader saat training: render on-the-fly di CPU adalah bottleneck
MY_IMAGE = None            # path PNG/JPG satu baris aksara Jawa milik Anda untuk dicoba di bagian 10
SHOW_NUSAAKSARA = False    # True: tampilkan contoh citra dan label NusaAksara di bagian 9 (lisensi non-komersial: jangan sebar notebook yang memuatnya)
RUN_BASELINE_READ = True   # bagian 12: baca NusaAksara sekali dengan baseline yang dilatih ulang di server (rep_base), bila belum pernah
RUN_EXPERIMENTS = False    # True: jalankan ulang eksperimen berjam-jam (replikasi, urutan logis, penyelaras, kraken) di bagian 16 dan 18
BUILD_PDF = True           # bagian 20: bangun PDF paper dengan Tectonic bila ada di .tools/
REPO_DEFAULT = "/home/s2_giga/mahathir/trial/aksara-jawa-ocr"
''')

C(r'''
import base64, csv, difflib, getpass, hashlib, html, io, json, os, platform, random, shutil, signal, subprocess, sys, time, unicodedata
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from IPython.display import HTML, display
from PIL import Image

# FP32 penuh di GPU NVIDIA. cuDNN memakai TF32 (mantissa 10 bit) untuk konvolusi DAN LSTM secara bawaan, sedangkan model
# resmi dilatih di iGPU Intel dengan FP32. Diset sebelum CUDA dimuat; berlaku untuk kernel ini dan semua subproses.
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
if GPU is None or not KERNEL_GPU:   # GPU disembunyikan dari kernel ini (sebelum torch dimuat); subproses mengikuti SUBPROCESS_ENV
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def find_repo() -> Path:
    """Repo = folder berisi src/train.py dan PLAN.md: env AKSARA_REPO, lalu folder kerja dan induknya, lalu REPO_DEFAULT."""
    here = Path.cwd().resolve()
    for c in [os.environ.get("AKSARA_REPO", ""), *map(str, (here, *here.parents)), REPO_DEFAULT]:
        if c and (Path(c) / "src" / "train.py").is_file() and (Path(c) / "PLAN.md").is_file():
            return Path(c).resolve()
    raise FileNotFoundError("Repo aksara-jawa-ocr tidak ditemukan: isi REPO_DEFAULT di sel konfigurasi")


REPO = find_repo()
os.chdir(REPO)                                  # CLI repo dijalankan dari root repo
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))               # paket src
if str(REPO / "scripts") not in sys.path:
    sys.path.append(str(REPO / "scripts"))      # verify_shaping, eval_slant

PY = sys.executable                             # python kernel ini dipakai juga untuk semua subproses
try:
    import nodejs_wheel                         # Node.js di dalam venv (pip install nodejs-wheel-binaries)
    NODE_HOME = Path(nodejs_wheel.__file__).parent
    os.environ["PATH"] = f"{NODE_HOME / 'bin'}{os.pathsep}{os.environ['PATH']}"
except ImportError:
    NODE_HOME = None
os.environ["PATH"] = f"{Path(PY).parent}{os.pathsep}{os.environ['PATH']}"
SUBPROCESS_ENV = {"PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": "" if GPU is None else str(GPU)}


def npm_cmd() -> list[str]:
    """Skrip bin/npm di wheel Node.js patah (rujukan relatif ke ../lib), jadi npm-cli.js dipanggil lewat node."""
    if NODE_HOME is not None:
        return [str(NODE_HOME / "bin" / "node"), str(NODE_HOME / "lib" / "node_modules" / "npm" / "bin" / "npm-cli.js")]
    if shutil.which("npm"):
        return ["npm"]
    raise RuntimeError("npm tidak ada: pip install nodejs-wheel-binaries di venv kernel ini")


def _writable(p: Path) -> bool:
    while not p.exists():
        p = p.parent
    return os.access(p, os.W_OK)


WRITE_DIRS = [REPO, REPO / "data", REPO / "out", REPO / "scripts" / "translit"]
WRITABLE = all(_writable(p) for p in WRITE_DIRS)


def need_write(what: str) -> None:
    if not WRITABLE:
        bad = [str(p) for p in WRITE_DIRS if not _writable(p)]
        raise PermissionError(f"{what} menulis ke repo, tetapi folder ini tidak bisa ditulis user {getpass.getuser()}: "
                              f"{bad}\nPerbaiki sekali di terminal:  sudo chown -R $USER:$USER {REPO}")


def run(cmd, cwd=None, env=None, tail: int = 0) -> list[str]:
    """Jalankan perintah dan tampilkan keluarannya (semua, atau `tail` baris terakhir); raise bila gagal."""
    cmd = [str(c) for c in cmd]
    shown = " ".join(cmd)
    print("$", shown if len(shown) < 400 else shown[:400] + " ...")
    proc = subprocess.Popen(cmd, cwd=cwd or REPO, env={**os.environ, **SUBPROCESS_ENV, **(env or {})},
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    for line in proc.stdout:
        lines.append(line.rstrip("\n"))
        if not tail:
            print(line, end="", flush=True)
    code = proc.wait()
    if tail:
        print("\n".join(lines[-(40 if code else tail):]))
    if code:
        raise RuntimeError(f"perintah gagal (exit {code}): {shown[:200]}")
    return lines


JV_STYLE = "font-family:'Noto Sans Javanese','Javanese Text',sans-serif;font-size:22px;line-height:1.6"


def _img_html(img: Image.Image, max_h: int = 72) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return (f'<img style="height:{min(img.height, max_h)}px" '
            f'src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">')


def show_rows(headers, rows, jv_cols=()) -> None:
    """Tabel HTML. Sel PIL.Image jadi gambar; kolom `jv_cols` berisi teks aksara Jawa yang di-shape oleh peramban
    (matplotlib tidak bisa men-shape aksara Jawa, jadi teks aksara tidak pernah ditulis di dalam grafik)."""
    head = "".join(f"<th style='text-align:left'>{html.escape(h)}</th>" for h in headers)
    body = []
    for row in rows:
        cells = []
        for i, v in enumerate(row):
            if isinstance(v, Image.Image):
                cells.append(_img_html(v))
            elif i in jv_cols:
                cells.append(f'<span style="{JV_STYLE}">{html.escape(str(v))}</span>')
            else:
                cells.append(html.escape(str(v)))
        body.append("<tr>" + "".join(f"<td style='text-align:left;vertical-align:middle'>{c}</td>" for c in cells) + "</tr>")
    display(HTML(f"<table><tr>{head}</tr>{''.join(body)}</table>"))


def cp(codepoints: str) -> str:
    """'A98F A9BA' -> teks. Codepoint ditulis eksplisit supaya notebook tidak bergantung pada kemampuan membaca aksara."""
    return "".join(chr(int(h, 16)) for h in codepoints.split())


def cp_names(s: str) -> str:
    return " · ".join(unicodedata.name(ch, f"U+{ord(ch):04X}").replace("JAVANESE ", "").lower() for ch in s)


RESULTS: dict[str, tuple] = {}   # diisi sel-sel berikutnya, diringkas di bagian 12
print(f"repo: {REPO}\nbisa ditulis: {WRITABLE}\npython: {PY}")
''')

C(r'''
import numpy as np, torch, PIL, uharfbuzz
from PIL import features
from src.render import assert_raqm

assert_raqm()   # raise bila RAQM mati: tanpa RAQM shaping salah SECARA SENYAP


def sh(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return (r.stdout or r.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"- ({e.__class__.__name__})"


def feat(name: str):
    try:
        return features.version(name)
    except Exception:
        return None


def cpu_model() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def meminfo_gib(key: str) -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 2**20
    return float("nan")


CUDA = torch.cuda.is_available()
DEVICE = torch.device(f"cuda:{GPU}" if CUDA else "cpu")
if CUDA:
    props = torch.cuda.get_device_properties(GPU)
    gpu_text = (f"{props.name}, {props.total_memory / 2**30:.0f} GiB, sm_{props.major}{props.minor}, driver "
                f"{sh(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader', '-i', str(GPU)])}; "
                f"dipakai sekarang {sh(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader', '-i', str(GPU)])}")
else:
    gpu_text = ("tidak dipakai (GPU = None): semua dijalankan di CPU" if GPU is None else
                "TIDAK ADA: training akan sangat lambat di CPU" if KERNEL_GPU else
                f"kernel di CPU (KERNEL_GPU = False); subproses memakai GPU {GPU}: "
                f"{sh(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader', '-i', str(GPU)])}")
ENV_INFO = {
    "commit": sh(["git", "-c", f"safe.directory={REPO}", "-C", str(REPO), "log", "-1", "--format=%h %ad %s", "--date=short"]),
    "repo bisa ditulis": "ya" if WRITABLE else f"TIDAK -> sudo chown -R $USER:$USER {REPO}",
    "OS": platform.platform(),
    "CPU / RAM": f"{cpu_model()} ({os.cpu_count()} thread) / {meminfo_gib('MemTotal'):.0f} GiB, tersedia {meminfo_gib('MemAvailable'):.0f} GiB",
    "GPU": gpu_text,
    "Python": f"{platform.python_version()} ({PY})",
    "torch": f"{torch.__version__}, CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}, "
             f"TF32 {'MATI (FP32 penuh)' if os.environ.get('NVIDIA_TF32_OVERRIDE') == '0' else 'bawaan cuDNN (aktif)'}",
    "Pillow": f"{PIL.__version__}: RAQM {feat('raqm')}, HarfBuzz {feat('harfbuzz')}, FriBiDi {feat('fribidi')}",
    "uharfbuzz / numpy": f"{uharfbuzz.__version__} / {np.__version__}",
    "Node.js": sh([str(NODE_HOME / "bin" / "node") if NODE_HOME else "node", "--version"]),
}
for k, v in ENV_INFO.items():
    print(f"{k:18} {v}")
''')

C(r'''
FONTS = sorted(p for p in (REPO / "fonts").glob("*") if p.suffix.lower() in {".ttf", ".otf"})
EXTRA = sorted(p for p in (REPO / "fonts" / "extra").glob("*") if p.suffix.lower() in {".ttf", ".otf"})
JAVATEXT = next((p for p in [REPO / "fonts" / "heldout" / "javatext.ttf", Path.home() / ".fonts" / "javatext.ttf",
                             Path("C:/Windows/Fonts/javatext.ttf")] if p.exists()), None)
SPLITS = REPO / "data" / "splits"
REAL_LABELS = REPO / "data" / "real" / "nusaaksara" / "labels.tsv"
CKPT_DIR = REPO / "out" / "checkpoints"
OFFICIAL_CKPT = CKPT_DIR / "fase9_ctrl" / "last_snapshot.pt"
OFFICIAL_LM = REPO / "data" / "charlm" / "o5_n300000_ds0.5_std0.5.pkl"


def n_lines(p: Path) -> int:
    with p.open(encoding="utf-8") as f:
        return sum(1 for _ in f)


have_splits = (SPLITS / "train.txt").exists()
status = [
    ("tokenizer", (REPO / "data" / "tokenizer.json").exists(), "data/tokenizer.json (ikut repo)"),
    ("font inti", len(FONTS) >= 2, ", ".join(p.name for p in FONTS)),
    ("font tambahan (8)", len(EXTRA) >= 8, f"{len(EXTRA)} di fonts/extra" + ("" if EXTRA else
        ": salin dari laptop (tidak disebar; sumber di fonts/extra/SOURCES.md). Tanpa ini resep model resmi tidak bisa ditiru persis")),
    ("font uji javatext", JAVATEXT is not None, str(JAVATEXT) if JAVATEXT else
        "font Windows; lisensinya melarang redistribusi. Bila Anda memutuskan menyalinnya, taruh di fonts/heldout/javatext.ttf. "
        "Tanpa ini G1/G2 di bagian 9 hanya proksi"),
    ("korpus data/splits", have_splits, " / ".join(f"{n} {n_lines(SPLITS / f'{n}.txt'):,}" for n in ("train", "val", "test"))
        if have_splits else "dibangun di bagian 4"),
    ("NusaAksara (G3)", REAL_LABELS.exists(), f"{n_lines(REAL_LABELS) - 1} baris" if REAL_LABELS.exists() else
        "salin data/real/nusaaksara/ dari laptop (non-komersial, HANYA test)"),
    ("checkpoint resmi fase9_ctrl", OFFICIAL_CKPT.exists(), str(OFFICIAL_CKPT.relative_to(REPO))
        + ("" if OFFICIAL_CKPT.exists() else ": salin dari laptop, atau latih sendiri di bagian 8")),
    ("model bahasa resmi", OFFICIAL_LM.exists(), str(OFFICIAL_LM.relative_to(REPO))
        + ("" if OFFICIAL_LM.exists() else ": dibangun di bagian 10 (butuh korpus)")),
]
for name, ok, note in status:
    print(f"{'✓' if ok else '✗'} {name:28} {note}")
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 2. Fase 0 — render dan shaping

Teks aksara Jawa harus di-*shape* (tabel OpenType GSUB/GPOS) supaya **pasangan** menumpuk di bawah aksara sebelumnya, **taling** pindah ke kiri, dan **sandhangan** menempel di tempatnya. Pillow melakukannya hanya lewat **RAQM** (libraqm + HarfBuzz). Kalau RAQM mati, Pillow tetap merender tanpa galat dan glyph hanya berjajar: kegagalan senyap yang baru ketahuan sesudah berjam-jam training. Karena itu `src/render.py` memeriksa RAQM secara eksplisit.

Di bawah: 13 kasus uji Fase 0 (`scripts/verify_shaping.py`) untuk kedua font inti, ditambah kolom pembanding **tanpa shaping**, yaitu render yang SALAH, supaya bedanya terlihat.

> **Gerbang Fase 0 hanya lulus lewat pemeriksaan mata manusia, dan itu belum dilakukan.** Periksa tiap baris terhadap teks "yang harus terlihat": taling di kiri ka, pasangan ta di bawah ka, susun tiga tidak bertabrakan, pangkon terlihat di akhir kata, pasangan pa di samping.
''')

C(r'''
from PIL import ImageFont
import verify_shaping as vs
from src.render import DEFAULT_SIZE, load_font

core_fonts = [(p, load_font(p, DEFAULT_SIZE)) for p in FONTS]
basic = ImageFont.truetype(str(FONTS[0]), DEFAULT_SIZE, layout_engine=ImageFont.Layout.BASIC)
columns = [(f"{p.stem}\n(RAQM)", f) for p, f in core_fonts] + [(f"{FONTS[0].stem}\nTANPA shaping (salah)", basic)]

fig, axes = plt.subplots(len(vs.CASES), len(columns) + 1, figsize=(12, 1.2 * len(vs.CASES)),
                         gridspec_kw={"width_ratios": [1.5] + [1] * len(columns)})
for r, (name, cps, expect) in enumerate(vs.CASES):
    axes[r, 0].axis("off")
    axes[r, 0].text(0, 0.5, f"{name}  [{cps}]\n{expect}", va="center", fontsize=9)
    for c, (title, font) in enumerate(columns, start=1):
        ax = axes[r, c]
        ax.axis("off")
        img = vs.try_render(vs.to_text(cps), font)
        if img is not None:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        if r == 0:
            ax.set_title(title, fontsize=9)
fig.suptitle("Fase 0: kasus uji shaping, periksa dengan mata", y=1.0)
plt.tight_layout()
plt.show()
''')

C(r'''
from src.dataset import shaping_ok, space_ratio

# Cek otomatis (hanya kegagalan KASAR): tabel GSUB/GPOS, glyph tersedia, pasangan menumpuk, wulu di atas ka.
problems = 0
for path, font in core_fonts:
    print(f"== {path.name}")
    problems += vs.check_font(path, font)
RESULTS["Fase 0 cek otomatis"] = (f"{problems} masalah", "pemeriksaan mata manusia tetap wajib")
print(f"\nmasalah otomatis font inti: {problems}\n")

# Shaping bisa berbeda antar versi Pillow/HarfBuzz (BasaJan: menumpuk di Pillow 11.3, berjajar di 12.3).
# `--font-fixes` saat training mengeluarkan font yang pasangannya tidak menumpuk DI INTERPRETER YANG BERJALAN.
for path in FONTS + EXTRA:
    print(f"{path.name:30} pasangan menumpuk: {str(shaping_ok(str(path))):5}   lebar spasi / lebar ka: {space_ratio(str(path)):.2f}")
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 3. Fase 1 — tokenizer: urutan visual dan logis

CTC mengandaikan urutan target **monoton** terhadap kolom citra (kiri ke kanan). Unicode menyimpan **taling** (U+A9BA) *sesudah* aksara dasarnya, padahal digambar di *kiri*-nya. Karena itu model dilatih pada **urutan visual** (taling dipindah ke depan suku katanya), dan keluarannya dikembalikan ke **urutan logis** saat decode.

Tanda mana yang "pre-base" tidak ditulis tangan. HarfBuzz membentuk tiap suku kata korpus di beberapa font, dan tanda yang pada mayoritas kemunculannya diletakkan sebelum aksara dasar menjadi pre-base: hasilnya taling dan dirga mure. Tabel reorder per pola suku kata disimpan di `data/tokenizer.json` (ikut repo), dan setiap checkpoint membawa salinannya.
''')

C(r'''
from src.tokenizer import TOKENIZER_PATH, Tokenizer, nfc

tok = Tokenizer.load(TOKENIZER_PATH)
TOK_STATS = json.loads(TOKENIZER_PATH.read_text(encoding="utf-8"))["stats"]
print(f"kelas            : {tok.n_classes} (blank = 0, karakter 1..{len(tok.charset)})")
print("pre-base         : " + ", ".join(f"U+{ord(c):04X} {unicodedata.name(c).lower()}" for c in sorted(tok.prebase)))
print(f"korpus pembangun : {TOK_STATS['lines']:,} baris, {TOK_STATS['characters']:,} karakter")
print(f"pola reorder     : {TOK_STATS['reorder_patterns']} ({TOK_STATS['non_identity_patterns']} berbeda dari urutan logis)")
print(f"font konsensus   : {', '.join(TOK_STATS['fonts'])}")
print(f"cocok HarfBuzz   : {TOK_STATS['harfbuzz_agreement']:.2%} kemunculan suku kata")
print("sebelum aksara dasar (konsensus HarfBuzz):",
      ", ".join(f"{k.split(' ', 1)[1]} {v:.1%}" for k, v in list(TOK_STATS["before_base_rate"].items())[:4]))
''')

C(r'''
from src.render import render_line

EXAMPLES = {
    "ke: taling (pre-base)": cp("A98F A9BA"),
    "ko: taling-tarung": cp("A98F A9BA A9B4"),
    "kre: cakra + taling": cp("A98F A9BF A9BA"),
    "kta: pasangan": cp("A98F A9C0 A9A0"),
    "aksara jawa": cp("A9B2 A98F A9C0 A9B1 A9AB 0020 A997 A9AE"),
}
rows = []
for label, s in EXAMPLES.items():
    visual = tok.to_visual(s)
    ids = tok.encode(visual)
    back = tok.to_logical(tok.decode(ids))
    rows.append([label, s, render_line(s, FONTS[0], 48), cp_names(s), cp_names(visual), ids, back == nfc(s)])
show_rows(["contoh", "teks", "render (Noto)", "urutan logis (Unicode)", "urutan visual (target CTC)", "id", "round-trip"],
          rows, jv_cols=(1,))
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 4. Fase 2 — korpus Wikipedia Jawa

Data latih = teks korpus yang dirender saat training. Alur `src/corpus.py`:

1. Wikipedia bahasa Jawa snapshot 20231101 (parquet `wikimedia/wikipedia` di HuggingFace, 36,9 MB) → paragraf → kata.
2. Transliterasi Latin → aksara per kata dengan honocoroko (Node.js, `scripts/translit/translit.js`, sudah ditambal untuk konsonan penutup kata, digraf, dan aksara swara). Versi paketnya dikunci `package-lock.json`.
3. Baris 20–80 karakter di batas kata, filter round-trip Latin → aksara → Latin (CER ≤ 5%), dedup.
4. Split 90/5/5 **per artikel** supaya tidak ada teks yang bocor antar split, lalu sisipan baris sintetis supaya tiap codepoint langka muncul ≥ 100 kali.

Bangunnya deterministik. `data/tokenizer.json` mencatat jumlah baris dan frekuensi tiap karakter korpus yang dipakai membangunnya di laptop, jadi sel kedua memeriksa apakah korpus hasil bangun ulang di mesin ini **identik**. Sel ketiga menguji gerbang **G4** (round-trip tokenizer).

**Dua mode (`CORPUS` di sel konfigurasi).** Korpus laptop, yang dipakai tokenizer dan semua run resmi, dibangun **sebelum** `src/corpus.py` mendapat filter yang membuang kata berantai pasangan lebih dari 3 tingkat (`MAX_PASANGAN_CHAIN`; CLAUDE.md: "berlaku saat korpus dibangun ulang"). Terukur di mesin ini 2026-11-06:

| Mode | Cara | Hasil |
|---|---|---|
| `"laptop"` (bawaan) | `src.corpus` dengan `MAX_PASANGAN_CHAIN` dimatikan | 1.034.357 baris, frekuensi ke-92 karakter sama persis dengan `tokenizer.json`: **identik** |
| `"terbaru"` | `python -m src.corpus` apa adanya | 1.033.992 baris (365 lebih sedikit), urutan acak split ikut berubah |

G1/G2 dihitung pada **10.000 baris pertama split test**, jadi hanya mode `"laptop"` yang memberi baris uji sama dengan angka resmi. Rantai pasangan panjang yang dulu menghentikan training sudah ditangani di `src/render.py` (kanvas diperbesar) dan `SyntheticLines` (baris yang tetap terpotong dilewati).
''')

C(r'''
RAW_PARQUET = REPO / "data" / "raw" / "jvwiki-20231101.parquet"
PARQUET_URL = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.jv/train-00000-of-00001.parquet"
PARQUET_SHA256 = "177e6b2fcd538015d67deab0743e8b0ea72e6e1768bb2f88e68632e64fa627f7"   # oid LFS berkas itu di HuggingFace


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


if (SPLITS / "train.txt").exists():
    print("data/splits sudah ada: korpus tidak dibangun ulang")
elif not BUILD_CORPUS:
    print("BUILD_CORPUS = False dan data/splits belum ada: bagian yang butuh korpus dilewati")
else:
    need_write("Membangun korpus")
    if not RAW_PARQUET.exists():
        import urllib.request
        RAW_PARQUET.parent.mkdir(parents=True, exist_ok=True)
        part = RAW_PARQUET.with_suffix(".part")
        print("unduh", PARQUET_URL)
        urllib.request.urlretrieve(PARQUET_URL, part)
        part.rename(RAW_PARQUET)
    digest = sha256(RAW_PARQUET)
    if digest != PARQUET_SHA256:
        raise ValueError(f"sha256 parquet {digest} != {PARQUET_SHA256}: hapus {RAW_PARQUET} lalu ulangi")
    print(f"parquet OK: {RAW_PARQUET.stat().st_size / 1e6:.1f} MB, sha256 cocok")
    translit = REPO / "scripts" / "translit"
    if not (translit / "node_modules" / "@naandalist" / "honocoroko").exists():
        run([*npm_cmd(), "ci", "--no-audit", "--no-fund"], cwd=translit)   # versi persis dari package-lock.json
    started = time.time()
    if CORPUS == "laptop":
        # Perilaku src/corpus.py sebelum filter rantai pasangan > 3: identik dengan korpus semua run resmi.
        run([PY, "-c", "import src.corpus as c; c.MAX_PASANGAN_CHAIN = 10**9; c.main()"])
    elif CORPUS == "terbaru":
        run([PY, "-m", "src.corpus"])
    else:
        raise ValueError(f"CORPUS harus 'laptop' atau 'terbaru', bukan {CORPUS!r}")
    RESULTS["waktu korpus"] = (f"{(time.time() - started) / 60:.1f} menit", f"mode {CORPUS}")
    print(f"korpus (mode {CORPUS}) selesai dalam {(time.time() - started) / 60:.1f} menit")
''')

C(r'''
HAVE_CORPUS = (SPLITS / "train.txt").exists()
if not HAVE_CORPUS:
    print("korpus belum ada")
else:
    split_lines = {n: (SPLITS / f"{n}.txt").read_text(encoding="utf-8").splitlines() for n in ("train", "val", "test")}
    total = sum(map(len, split_lines.values()))
    counts = Counter()
    for lines in split_lines.values():
        for line in lines:
            counts.update(line)
    expected = {chr(int(k[2:], 16)): v for k, v in TOK_STATS["char_counts"].items()}
    diff = {f"U+{ord(ch):04X}": (counts.get(ch, 0), expected.get(ch, 0))
            for ch in set(counts) | set(expected) if counts.get(ch, 0) != expected.get(ch, 0)}
    same = total == TOK_STATS["lines"] and not diff
    print(" / ".join(f"{n} {len(v):,}" for n, v in split_lines.items()), f"= {total:,} baris")
    print(f"identik dengan korpus laptop (pembangun tokenizer, dipakai semua run resmi): {'YA' if same else 'TIDAK'} "
          f"(baris {total:,} vs {TOK_STATS['lines']:,}; karakter yang frekuensinya beda: {len(diff)})")
    if same:
        verdict = "G1/G2 memakai baris uji yang sama dengan angka resmi"
    elif total == 1_033_992:
        verdict = ("korpus mode 'terbaru' (filter rantai pasangan): baris uji G1/G2 BERBEDA dari angka resmi. "
                   "Untuk korpus laptop: hapus data/splits, set CORPUS = 'laptop', jalankan ulang sel sebelumnya")
    else:
        verdict = "beda yang tidak dikenal: periksa versi honocoroko/pyarrow, atau salin data/splits dari laptop"
    RESULTS["korpus identik dengan laptop"] = ("ya" if same else "TIDAK", verdict)
    print("  ->", verdict)
    if diff:
        print("   contoh beda (di sini, di tokenizer):", dict(list(diff.items())[:6]))
    stats_path = REPO / "data" / "corpus_stats.json"
    if stats_path.exists():
        cstats = json.loads(stats_path.read_text(encoding="utf-8"))
        print(f"lolos round-trip Latin -> aksara -> Latin: {cstats['roundtrip_pass_rate']:.2%} (gerbang Fase 2 >= 95%); "
              f"bocor antar split: {cstats['leaked_lines']}; baris sisipan aksara langka: {cstats['injected_total']:,}")
        hist = cstats["length_histogram"]
        plt.figure(figsize=(7, 2.6))
        plt.bar(list(hist), list(hist.values()))
        plt.title("Panjang baris korpus (karakter)")
        plt.ylabel("baris")
        plt.tight_layout()
        plt.show()
''')

C(r'''
if HAVE_CORPUS:
    all_lines = [line for lines in split_lines.values() for line in lines]
    sample = random.Random(0).sample(all_lines, 50_000) if QUICK else all_lines
    started = time.time()

    def codec_ok(s: str) -> bool:
        try:
            return tok.decode(tok.encode(s)) == nfc(s)
        except KeyError:   # karakter di luar charset
            return False

    bad_codec = [s for s in sample if not codec_ok(s)]
    bad_order = [s for s in sample if tok.to_logical(tok.to_visual(s)) != nfc(s)]
    rate = 1 - len(set(bad_codec) | set(bad_order)) / len(sample)
    RESULTS["G4"] = (f"{rate:.4%}", f"{len(sample):,} baris" + (" (uji cepat)" if QUICK else ", seluruh korpus"))
    print(f"G4 decode(encode(s)) == NFC(s) dan to_logical(to_visual(s)) == NFC(s) pada {len(sample):,} baris"
          f"{' (uji cepat; QUICK=False = seluruh korpus)' if QUICK else ''}: {rate:.4%} "
          f"-> {'LULUS' if rate == 1 else 'GAGAL'} ({time.time() - started:.0f} dtk)")
    if bad_codec or bad_order:
        print("contoh gagal:", (bad_codec + bad_order)[:3])
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 5. Fase 3 — dataset sintetis, collate, augmentasi

Citra latih **tidak pernah disimpan ke disk**: `SyntheticLines` merender tiap baris saat diminta worker DataLoader (font dan ukuran 56–72 px diundi), lalu `to_tensor` menskalakan ke tinggi 96 dan menormalkan kontras (latar → 0, tinta → 1). Sampel yang melanggar **T ≥ 1,5 L** (frame CTC = lebar/4 harus minimal 1,5 kali panjang target) dibuang, dan `collate` menghitung `in_lens` dari **lebar asli**, bukan lebar sesudah padding.
''')

C(r'''
from src.dataset import DOWNSAMPLE, H, TRAIN_FONTS, SyntheticLines, collate, to_tensor

VAL = split_lines["val"] if HAVE_CORPUS else list(EXAMPLES.values())
sample_ds = SyntheticLines(VAL[:6], tok, TRAIN_FONTS, deterministic=True, seed=1)
rows = []
for i in range(len(sample_ds)):
    img, text = sample_ds.sample(i)
    x = to_tensor(img)
    rows.append([i, img, text, f"{img.width}x{img.height} -> {x.shape[-1]}x{x.shape[-2]}", len(tok.encode(tok.to_visual(text)))])
show_rows(["#", "citra render", "label (urutan logis)", "ukuran -> tensor (tinggi 96)", "panjang target"], rows, jv_cols=(2,))

x = to_tensor(sample_ds.sample(0)[0])
plt.figure(figsize=(12, 1.6))
plt.imshow(x[0], cmap="magma")
plt.title(f"tensor masukan model {tuple(x.shape)}: tinta = 1, latar = 0")
plt.axis("off")
plt.show()
''')

C(r'''
check_ds = SyntheticLines(VAL[: 300 if QUICK else 2000], tok, TRAIN_FONTS, deterministic=True, seed=2)
items = [check_ds[i] for i in range(len(check_ds))]
kept = [b for b in items if b is not None]
print(f"dibuang filter T >= 1,5 L: {len(items) - len(kept)} dari {len(items)}")

X, Y, in_lens, tgt_lens = collate(kept[:8])
widths = [x.shape[-1] for x, _ in kept[:8]]
print("X (B, 1, H, W_pad) :", tuple(X.shape))
print("lebar asli         :", widths)
print("in_lens = lebar//4 :", in_lens.tolist())
print("panjang target     :", tgt_lens.tolist())
assert in_lens.tolist() == [max(1, w // DOWNSAMPLE) for w in widths], "in_lens harus dari lebar ASLI (invariant 4)"
assert all(t >= 1.5 * n for t, n in zip(in_lens.tolist(), tgt_lens.tolist()))
print("OK: in_lens dari lebar asli, semua sampel memenuhi T >= 1,5 L")
''')

M(r'''
**Augmentasi** (`src/augment.py`, ditulis sendiri dengan PIL/numpy). Preset `heavy` = 8 operasi dengan peluang 1 (definisi G2, dibekukan). Preset `fase5` = 12 operasi dengan peluang 0,5, termasuk empat operasi yang meniru potongan pindaian nyata (`tight`, `stroke`, `binarize`, `speckle`); preset ini dipakai model resmi.
''')

C(r'''
from src.augment import OPS, PHYSICAL_ORDER, build_augment

base_img, _ = SyntheticLines(VAL[:1], tok, [FONTS[0]], deterministic=True, seed=3).sample(0)
rows = [["tanpa augmentasi", base_img]]
rows += [[f"op {name}", OPS[name](base_img.copy(), random.Random(7), True)] for name in PHYSICAL_ORDER]
for preset in ("heavy", "fase5"):
    aug = build_augment(preset)
    rows += [[f"preset {preset}, undian {k}", aug(base_img.copy(), random.Random(k))] for k in (1, 2, 3)]
show_rows(["augmentasi", "citra"], rows)
''')

M(r'''
**Resep data model resmi** di luar augmentasi, semuanya dipilih lewat run kontrol dengan selang kepercayaan bootstrap per halaman (rinciannya di CLAUDE.md):
- **Buang spasi** (`--drop-space-prob 0.5`): 87% label nyata ditulis tanpa spasi.
- **Jarak antar suku kata** (`--track-prob 0.5 --track-max 0.3`, fase 7): cetakan direnggangkan antar aksara, dan tanpa ini model membaca renggang itu sebagai spasi. G3 turun 9,3 poin.
- **Ejaan baku** (`--standard-prob 0.5`, fase 8): korpus berejaan transliterasi, cetakan berejaan baku (nya di depan ca/ja, pa cerek, nga lelet, keret, pada pangkat). Bentuk ejaan baku yang terbaca naik dari 30% ke 75%.
''')

C(r'''
from src.spelling import standardize
from src.text_augment import font_codepoints
from src.tokenizer import is_well_formed

text = VAL[0]
show_rows(["jarak antar suku kata (em)", "citra tanpa spasi"],
          [[t, render_line(text.replace(" ", ""), FONTS[0], 56, tracking=t)] for t in (0.0, 0.15, 0.3)])

covered = font_codepoints(str(FONTS[0]))
valid = lambda t: is_well_formed(t) and tok.to_logical(tok.to_visual(t)) == t
LETTER_RULES = ("nya", "cerek", "lelet", "keret")   # aturan aksara; "pangkat" (deret angka) kurang menarik sebagai contoh
changed = next(((s, new) for s in VAL[:50000] if len(s) < 60 and standardize(s, covered, valid, only=LETTER_RULES) != s
                and (new := standardize(s, covered, valid)) != s), None)
if changed:
    s, new = changed
    show_rows(["ejaan", "teks", "citra"], [["korpus (translit.js)", s, render_line(s, FONTS[0], 56)],
                                            ["baku (src/spelling.py)", new, render_line(new, FONTS[0], 56)]], jv_cols=(1,))
    edits = Counter(f"{op}: [{cp_names(s[i1:i2])}] -> [{cp_names(new[j1:j2])}]"
                    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=s, b=new, autojunk=False).get_opcodes() if op != "equal")
    for edit, n in edits.items():
        print(edit + (f"  (x{n})" if n > 1 else ""))
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 6. Fase 4 — model CRNN

```
citra (1 x 96 x W)
  CNN 7 konvolusi + BatchNorm + ReLU   tinggi 96 -> 3, lebar W -> W/4 (hanya 2 MaxPool 2x2; sisanya memampatkan tinggi saja)
  proyeksi linear (256 kanal x 3 tinggi -> 256)   posisi vertikal tetap terbaca: sandhangan atas vs pasangan bawah
  BiLSTM 2 lapis x 256, dua arah, dengan packing  frame padding tidak pernah dibaca
  linear -> 93 kelas (blank = 0)
  CTC loss
```

Lebar adalah sumbu waktu CTC, jadi sengaja hanya diperkecil 4 kali. Packing LSTM wajib saat training dan evaluasi batch: tanpa packing, model belajar memancarkan simbol di frame padding, lalu inferensi satu baris mengeluarkan "pada lingsa" palsu. Pembanding Transformer dengan ukuran yang sama ada di `src/model.py` (`TransformerCTC`); dengan riwayat latihan yang sama ia 1,8 poin lebih buruk di baris cetak.
''')

C(r'''
from src.model import CRNN
from src.train import assert_downsample

model = CRNN(tok.n_classes)
for name, module in {"CNN": model.cnn, "proyeksi": model.proj, "BiLSTM": model.rnn, "keluaran": model.head}.items():
    print(f"{name:10} {sum(p.numel() for p in module.parameters()):>10,}")
n_params = sum(p.numel() for p in model.parameters())
print(f"{'total':10} {n_params:>10,}   (model resmi: 4,590,909)")

model = model.to(DEVICE).eval()
assert_downsample(model, DEVICE)   # invariant 5, diperiksa pada keluaran model SEBENARNYA
with torch.no_grad():
    logits = model(torch.zeros(3, 1, H, 800, device=DEVICE), torch.tensor([200, 150, 37]))
print(f"logits (B, T, kelas) = {tuple(logits.shape)}: lebar 800 -> T = 800 // {DOWNSAMPLE} = {800 // DOWNSAMPLE}; "
      f"tinggi fitur {H} -> {model.feat_height}")
RESULTS["parameter model"] = (f"{n_params:,}", "sama dengan model resmi" if n_params == 4_590_909 else "BEDA dari model resmi")
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 7. Fase 4a — overfit 32 sampel

Uji struktural sebelum training sungguhan: model yang benar menghafal 32 sampel sampai CER < 1% dalam beberapa ratus langkah. Kalau gagal, ada bug di pipeline (in_lens, DOWNSAMPLE, blank, tokenizer): **berhenti dan laporkan**, jangan tambah data atau ganti arsitektur. Di laptop (Intel iGPU) dicapai CER 0,07% dalam 375 langkah.

Training dijalankan lewat CLI `python -m src.train` (jalur yang sama dengan semua run resmi). Gerbang diukur dengan **inferensi satu baris**, bukan val batch saat training, karena hanya itu yang sama dengan pemakaian sebenarnya.

**Di RTX 5090 hasilnya bervariasi antar-run**, karena aritmetika GPU (CTC dan LSTM cuDNN) tidak deterministik. Terukur 2026-11-06 pada 32 baris pertama korpus laptop dengan perintah di bawah:

| Aritmetika | Run lulus (CER satu baris < 1%) | CER |
|---|---|---|
| FP32 (TF32 dimatikan, bawaan notebook ini) | 2 dari 2 (seed 0 dan 1) | 0,84% di langkah 475; 0,98% di langkah 625 |
| TF32 (bawaan cuDNN) | 2 dari 4 | lulus 0,91–0,98%; gagal 1,75–2,24% di langkah 1.000 |
| laptop, iGPU Intel, FP32 | 1 dari 1 | 0,07% di langkah 375 |

Training berhenti saat val batch < 0,3% (`--target-cer 0.003`): berhenti pada 1% terlalu dini, karena inferensi satu baris pada titik itu masih 1,1–1,3% (terukur 2026-11-09, tiga seed). Gerbangnya tetap CER inferensi satu baris < 1%. Sel di bawah mencoba sampai 3 kali dengan seed berbeda dan mencetak hasil tiap percobaan. Bila semuanya BELUM, perlakukan sebagai bug struktural sesuai CLAUDE.md: berhenti dan laporkan.
''')

C(r'''
from src.decode import cer
from src.infer import load_checkpoint, predict

OVERFIT_RUN = "nb_overfit32"
OVERFIT_TRIES = 3   # hasil di GPU bervariasi antar-run (tabel di atas), jadi sampai 3 percobaan dengan seed berbeda; semuanya dicetak


def read_log(run_name: str) -> list[dict]:
    path = CKPT_DIR / run_name / "log.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def plot_run(run_name: str) -> None:
    recs = read_log(run_name)
    train = [r for r in recs if "loss" in r]
    evals = [r for r in recs if "val_cer" in r]
    if not train and not evals:
        print(f"{run_name}: belum ada log")
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 3))
    ax[0].plot([r["step"] for r in train], [r["loss"] for r in train])
    ax[0].set(title=f"{run_name}: loss CTC", xlabel="langkah", yscale="log")
    ax[1].plot([r["step"] for r in evals], [max(100 * r["val_cer"], 1e-3) for r in evals], marker="o")
    ax[1].set(title=f"{run_name}: val CER (%)", xlabel="langkah", yscale="log")
    plt.tight_layout()
    plt.show()


def overfit_single_line(seed: int) -> tuple[float, int, int]:
    # Citra persis seperti saat overfit: 32 baris pertama split train, font inti, deterministik, seed yang sama.
    m32, t32 = load_checkpoint(CKPT_DIR / OVERFIT_RUN / "best.pt", DEVICE)
    ds32 = SyntheticLines(split_lines["train"][:32], t32, TRAIN_FONTS, deterministic=True, seed=seed)
    refs, hyps = [], []
    for i in range(len(ds32)):
        img, text = ds32.sample(i)
        refs.append(text)
        hyps.append(predict(img, m32, t32, DEVICE))
    return cer(refs, hyps), sum(r == h for r, h in zip(refs, hyps)), read_log(OVERFIT_RUN)[-1]["step"]


if not RUN_OVERFIT:
    print("RUN_OVERFIT = False: dilewati")
elif not HAVE_CORPUS:
    print("butuh korpus (bagian 4)")
else:
    need_write("Overfit 32")
    started = time.time()
    attempts = []
    for seed in range(OVERFIT_TRIES):
        if (CKPT_DIR / OVERFIT_RUN).exists():
            shutil.rmtree(CKPT_DIR / OVERFIT_RUN)   # hanya folder run milik notebook ini, supaya mulai dari nol
        run([PY, "-m", "src.train", "--run", OVERFIT_RUN, "--overfit", "32", "--epochs", "1000", "--eval-every", "25",
             "--log-every", "25", "--workers", "2", "--seed", str(seed), "--target-cer", "0.003"], tail=3)
        c, exact, steps = overfit_single_line(seed)
        attempts.append(c)
        print(f"percobaan {seed + 1} (seed {seed}): inferensi SATU BARIS pada 32 sampel, {steps} langkah: CER {c:.2%}, {exact}/32 persis "
              f"-> {'LULUS' if c < 0.01 else 'BELUM'} (target < 1%)")
        if c < 0.01:
            break
    plot_run(OVERFIT_RUN)
    passed = attempts[-1] < 0.01
    RESULTS["Fase 4a (overfit 32)"] = (f"{attempts[-1]:.2%}", f"percobaan ke-{len(attempts)} dari maks. {OVERFIT_TRIES}; target < 1% -> {'LULUS' if passed else 'BELUM'}")
    RESULTS["waktu overfit 32"] = (f"{(time.time() - started) / 60:.1f} menit", "")
    if not passed:
        print("BELUM di semua percobaan: ada bug struktural. Berhenti dan laporkan, jangan lanjut ke training penuh.")
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 8. Training di GPU

**Rantai model resmi** (ringkas dari CLAUDE.md; argumen persis tiap run tercatat di event `start` pada `out/checkpoints/<run>/log.jsonl` di laptop). Tiap run melanjutkan bobot run sebelumnya dengan siklus OneCycle baru:

| Run | Lanjut dari | Langkah | Yang berubah |
|---|---|---:|---|
| `base` (Fase 4b) | bobot acak | 1.500 | 50.000 baris, 2 font inti, tanpa augmentasi |
| `fase5_quick` | `base` | 500 | augmentasi `fase5`, buang spasi p 0,5, lr 5e-4 |
| `fase5_fonts` | `fase5_quick` | 1.298 | + 8 font tambahan (10 font) |
| `fase6_ctrl` | `fase5_fonts` | 1.500 | lr 3e-4 |
| `fase7_track` | `fase6_ctrl` | 1.500 | + jarak antar suku kata (p 0,5; 0–0,3 em) |
| `fase8_std` | `fase7_track` | 1.500 | + ejaan baku (p 0,5) |
| **`fase9_ctrl`** (resmi) | `fase8_std` | 1.500 | + `--font-fixes` (BasaJan dikeluarkan: 9 font) |

Total 9.298 langkah dengan batch 32. Font tambahan adalah perbaikan terbesar (G3 66,6% → 37,2%), dan **tidak ada di mesin ini** sampai disalin dari laptop.

**Resep di notebook ini** (sel berikut). Training diluncurkan sebagai proses terpisah (`start_new_session`): log ke `out/nb_logs/<run>.out`, metrik ke `out/checkpoints/<run>/log.jsonl`, tetap jalan walau kernel di-restart. Menjalankan ulang `launch()` untuk run yang sudah punya `last.pt` akan melanjutkannya (`--resume`).

- `launch("base")` lalu `monitor("base")`: seperti Fase 4b (dari bobot acak, tanpa augmentasi), berhenti saat val CER < 0,5%. __T_BASE__
- `launch("lanjutan")`: resep data `fase9_ctrl` (augmentasi `fase5`, buang spasi, jarak suku kata, ejaan baku, perbaikan font), 1.500 langkah dari `nb_base`. Bila `fonts/extra` berisi font, font itu ikut dipakai. Terukur di mesin ini dengan font inti saja: 3,8 menit (~240 sampel/dtk, render + augmentasi di 8 worker CPU), val bersih terbaik 0,40%. Untuk rantai yang lebih panjang, salin resepnya dengan `--run` baru dan `--init` checkpoint sebelumnya.

Sebagai perbandingan, 1.500 langkah di laptop (iGPU Intel) memakan ±2 jam. Dengan laju di atas, seluruh rantai resmi (9.298 langkah) diperkirakan ±25 menit di mesin ini; ini perkiraan, belum diukur.
- `stop("base")`: menghentikan seluruh grup proses (termasuk worker DataLoader). Progres sejak evaluasi terakhir hilang.
''')

C(r'''
NB_LOGS = REPO / "out" / "nb_logs"
PROCS: dict[str, subprocess.Popen] = {}
RECIPE_FROM_BASE = ["--train-lines", "100000", "--augment", "fase5", "--drop-space-prob", "0.5", "--track-prob", "0.5",
                    "--track-max", "0.3", "--standard-prob", "0.5", "--font-fixes", "--lr", "3e-4", "--steps", "1500",
                    "--eval-every", "250"] + (["--extra-fonts", "fonts/extra"] if EXTRA else [])
RECIPES = {
    # Uji jalur peluncuran dan pemantauan: beberapa menit.
    "smoke": ["--run", "nb_smoke", "--train-lines", "3000", "--val-lines", "200", "--steps", "100",
              "--eval-every", "50", "--log-every", "10"],
    # Seperti run `base` (Fase 4b): 50.000 baris, 2 font inti, tanpa augmentasi; OneCycle 3.000 langkah, berhenti dini
    # saat val CER < 0,5% (argumen persis run base di laptop tercatat di log-nya, tidak ada di sini).
    "base": ["--run", "nb_base", "--train-lines", "50000", "--steps", "3000", "--target-cer", "0.005", "--eval-every", "250"],
    # Resep data fase9_ctrl, lanjut dari nb_base (TANPA font tambahan bila fonts/extra kosong: bukan resep resmi persis).
    "lanjutan": ["--run", "nb_lanjutan", "--init", "out/checkpoints/nb_base/best.pt", *RECIPE_FROM_BASE],
}
if OFFICIAL_CKPT.exists():
    # Titik awal eksperimen baru: model resmi + 1.500 langkah resep yang sama (bandingkan selalu dengan run kontrol).
    RECIPES["dari_resmi"] = ["--run", "nb_dari_resmi", "--init", str(OFFICIAL_CKPT.relative_to(REPO)), *RECIPE_FROM_BASE]


def run_name(recipe: str) -> str:
    args = RECIPES[recipe]
    return args[args.index("--run") + 1]


def is_running(run_name_: str) -> bool:
    proc = PROCS.get(run_name_)
    if proc is not None:
        return proc.poll() is None
    pid_file = NB_LOGS / f"{run_name_}.pid"
    if not pid_file.exists():
        return False
    proc_dir = Path("/proc") / pid_file.read_text().strip()
    try:
        return proc_dir.joinpath("stat").read_text().split()[2] != "Z" and b"src.train" in proc_dir.joinpath("cmdline").read_bytes()
    except OSError:
        return False


def launch(recipe: str) -> None:
    need_write("Training")
    name = run_name(recipe)
    if is_running(name):
        print(f"{name} masih berjalan")
        return
    args = RECIPES[recipe]
    if "--init" in args and not (REPO / args[args.index("--init") + 1]).exists():
        print(f"bobot awal {args[args.index('--init') + 1]} belum ada: jalankan dulu run sebelumnya di rantai")
        return
    cmd = [PY, "-m", "src.train", *args, "--workers", str(WORKERS)]
    if (CKPT_DIR / name / "last.pt").exists():
        cmd.append("--resume")
    NB_LOGS.mkdir(parents=True, exist_ok=True)
    out = open(NB_LOGS / f"{name}.out", "a", encoding="utf-8")
    out.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(cmd)}\n")
    out.flush()
    proc = subprocess.Popen(cmd, cwd=REPO, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, **SUBPROCESS_ENV})
    PROCS[name] = proc
    (NB_LOGS / f"{name}.pid").write_text(str(proc.pid))
    print(f"diluncurkan {name} (pid {proc.pid}), keluaran {NB_LOGS / (name + '.out')}")


def stop(recipe: str) -> None:
    name = run_name(recipe)
    if not is_running(name):
        print(f"{name} tidak sedang berjalan")
        return
    os.killpg(int((NB_LOGS / f"{name}.pid").read_text()), signal.SIGTERM)
    print(f"{name} dihentikan; lanjutkan dengan launch({recipe!r})")


def monitor(recipe: str, wait: bool = False, every: int = 20) -> None:
    name = run_name(recipe)
    while wait and is_running(name):
        time.sleep(every)
    recs = read_log(name)
    events = [r.get("event") for r in recs if "event" in r]
    state = "BERJALAN" if is_running(name) else ("selesai" if events and events[-1] == "end" else "berhenti / belum mulai")
    print(f"{name}: {state}")
    trains = [r for r in recs if "loss" in r]
    evals = [r for r in recs if "val_cer" in r]
    if trains:
        t = trains[-1]
        print(f"  langkah {t['step']}: loss {t['loss']:.4f}, lr {t['lr']:.2e}, {t['samples_per_s']} sampel/dtk")
    if evals:
        e = evals[-1]
        print(f"  val CER {e['val_cer']:.3%} (terbaik {e['best_cer']:.3%}) di langkah {e['step']}, "
              f"{e['hours'] * 60:.1f} menit sejak proses mulai")
    out = NB_LOGS / f"{name}.out"
    if out.exists():
        print("  " + "\n  ".join(out.read_text(encoding="utf-8", errors="replace").splitlines()[-3:]))
    print("  GPU:", sh(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader", "-i", str(GPU)]))
    plot_run(name)


print("resep:", ", ".join(RECIPES))
if LAUNCH:
    launch(LAUNCH)
else:
    print("LAUNCH = None: tidak ada training yang diluncurkan. Contoh: launch('base'), lalu monitor('base')")
''')

C(r'''
if LAUNCH:
    started = time.time()
    monitor(LAUNCH, wait=WAIT_FOR_TRAINING)
    if WAIT_FOR_TRAINING:
        RESULTS[f"training {run_name(LAUNCH)}"] = (f"{(time.time() - started) / 60:.1f} menit", "")
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 9. Evaluasi G1, G2, G3

- **G1 / G2**: CLI `src.evaluate` pada split **test** korpus, dirender dengan font **javatext** yang tidak dipakai merender data latih (bersih untuk G1, augmentasi `heavy` untuk G2). Catatan: javatext ternyata **sekeluarga** dengan font latih tambahan CarakanJawa, jadi sejak `fase5_fonts` G1/G2 mengukur generalisasi di dalam keluarga huruf itu. Tanpa javatext, sel ini memakai font inti (font latih), sehingga angkanya hanya **proksi**.
- **G3**: semua 745 baris NusaAksara, greedy, tanpa margin. Rincian **cetak / tulisan tangan** dihitung dari pembagian halaman `scripts/eval_slant.py` (klasifikasi visual, belum diperiksa manusia). Tulisan tangan di luar scope proyek, tetapi tetap dihitung di G3 resmi.
- Evaluasi berjalan di **CPU** lewat CLI, jalur yang sama dengan angka resmi. Pada `QUICK=True` hanya 500 baris per gerbang.
''')

C(r'''
def pick_checkpoint() -> Path | None:
    if CHECKPOINT:
        return Path(CHECKPOINT)
    candidates = [OFFICIAL_CKPT, CKPT_DIR / "nb_dari_resmi" / "last.pt", CKPT_DIR / "nb_lanjutan" / "last.pt",
                  CKPT_DIR / "nb_base" / "best.pt", CKPT_DIR / "nb_smoke" / "last.pt", CKPT_DIR / OVERFIT_RUN / "best.pt"]
    return next((p for p in candidates if p.exists()), None)


CKPT = pick_checkpoint()
OFFICIAL = CKPT is not None and CKPT.resolve() == OFFICIAL_CKPT.resolve()
if CKPT is None:
    print("belum ada checkpoint: salin model resmi dari laptop, atau latih di bagian 8")
else:
    info = torch.load(CKPT, map_location="cpu", weights_only=False)
    a = info["args"]
    TAG = "fase9_ctrl" if OFFICIAL else a["run"]
    print(f"checkpoint : {CKPT}")
    print(f"run        : {a['run']}, langkah {info['step']}, val CER terbaik {info['best_cer']:.3%}, bobot awal {a.get('init') or 'acak'}")
    print(f"resep data : {a['train_lines']:,} baris, augmentasi {a['augment']}, font tambahan {a.get('extra_fonts') or '-'}, "
          f"buang spasi {a.get('drop_space_prob', 0)}, jarak {a.get('track_prob', 0)}, ejaan baku {a.get('standard_prob', 0)}, "
          f"perbaikan font {a.get('font_fixes', False)}")
    if not OFFICIAL:
        print("BUKAN model resmi: angka di bawah tidak sebanding dengan angka resmi")
''')

C(r'''
EVAL_LINES = 500 if QUICK else 10_000
if CKPT is not None and HAVE_CORPUS:
    need_write("Evaluasi")   # laporan ke out/eval/
    eval_fonts = [JAVATEXT] if JAVATEXT else FONTS
    comparable = OFFICIAL and JAVATEXT is not None and not QUICK
    note = ("sebanding dengan angka resmi" if comparable else
            "proksi: " + "; ".join(x for x in [
                None if JAVATEXT else "font uji = font latih (javatext tidak ada)",
                f"{EVAL_LINES} baris, bukan 10.000" if QUICK else None,
                None if OFFICIAL else f"checkpoint {TAG}, bukan model resmi"] if x))
    for gate, extra in (("G1", []), ("G2", ["--augment", "heavy"])):
        name = f"nb_{TAG}_{gate}_{EVAL_LINES}"
        run([PY, "-m", "src.evaluate", CKPT, "--lines", EVAL_LINES, "--fonts", *eval_fonts, *extra, "--name", name,
             "--workers", "4"], tail=len(eval_fonts) + 1)
        report = json.loads((REPO / "out" / "eval" / f"{name}.json").read_text(encoding="utf-8"))
        RESULTS[gate] = (f"{report['cer']:.2%}", note)
    print("\n" + note)
''')

C(r'''
from eval_slant import kind   # "cetak" / "tulisan tangan" menurut halaman (source_id nusaaksara_hal_<N>)

if CKPT is None or not REAL_LABELS.exists():
    print("G3 dilewati: butuh checkpoint dan data/real/nusaaksara/labels.tsv (salin dari laptop; non-komersial, HANYA test)")
else:
    need_write("Evaluasi")
    name = f"nb_{TAG}_G3"
    run([PY, "-m", "src.evaluate", CKPT, "--real", REAL_LABELS, "--name", name], tail=2)
    report = json.loads((REPO / "out" / "eval" / f"{name}.json").read_text(encoding="utf-8"))
    # Rincian cetak / tulisan tangan: prediksi per baris di CPU dengan praproses yang sama dengan CLI (src.infer.predict).
    model_cpu, tok_cpu = load_checkpoint(CKPT, "cpu")
    with REAL_LABELS.open(encoding="utf-8", newline="") as f:
        real_rows = list(csv.DictReader(f, delimiter="\t"))
    preds = [(row, nfc(row["text"]), predict(Image.open(REAL_LABELS.parent / row["image_path"]), model_cpu, tok_cpu))
             for row in real_rows]
    overall = cer([r for _, r, _ in preds], [h for _, _, h in preds])
    if abs(overall - report["cer"]) > 1e-9:   # praproses sama; beda hanya bila aritmetika CPU antar-proses berbeda
        print(f"PERINGATAN: CER di notebook {overall:.4%} != CLI {report['cer']:.4%}")
    groups = {}
    for row, ref, hyp in preds:
        groups.setdefault(kind(row["source_id"]), []).append((ref, hyp))
    RESULTS["G3"] = (f"{overall:.2%}", f"{len(preds)} baris" + ("" if OFFICIAL else f"; checkpoint {TAG}, bukan model resmi"))
    for k, pairs in sorted(groups.items()):
        pages = {row["source_id"] for row, _, _ in preds if kind(row["source_id"]) == k}
        c = cer([r for r, _ in pairs], [h for _, h in pairs])
        RESULTS[f"G3 {k}"] = (f"{c:.2%}", f"{len(pairs)} baris, {len(pages)} halaman")
        print(f"G3 {k:15} CER {c:.2%}  ({len(pairs)} baris, {len(pages)} halaman)")
    print(f"G3 semua           CER {overall:.2%}  (target < 8%; info: tanpa spasi di keluaran "
          f"{report['results']['semua']['cer_hyp_no_space']:.2%})")
    # Contoh baris: citra dan label NusaAksara. Bawaannya mati supaya notebook yang sudah dijalankan aman dibagikan.
    if SHOW_NUSAAKSARA:
        rng = random.Random(0)
        show_rows(["jenis", "citra", "label", "keluaran model", "CER baris"],
                  [[kind(row["source_id"]), Image.open(REAL_LABELS.parent / row["image_path"]).convert("L"), ref, hyp,
                    f"{cer([ref], [hyp]):.1%}"] for row, ref, hyp in rng.sample(preds, min(6, len(preds)))], jv_cols=(2, 3))
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 10. Inferensi, beam search, dan model bahasa karakter

- **Greedy** (jalur angka resmi): argmax per frame → collapse CTC → urutan logis. CLI: `python -m src.infer CKPT baris.png`.
- **Beam search + model bahasa** karakter 5-gram Witten-Bell (`src/beam.py`, `src/charlm.py`): skor = log P_CTC + α · log P_LM + β · panjang. Model bahasa dibangun hanya dari split **train**, dengan spasi dibuang p 0,5 dan ejaan baku p 0,5 seperti data latih. Bobot α = 0,25, β = 0,5, lebar beam 16 disetel di dev sintetis **untuk `fase9_ctrl`**; checkpoint lain perlu disetel ulang dengan `scripts/beam_eval.py`.
''')

C(r'''
LM_LINES = 20_000 if QUICK else 300_000
LM_PATH = REPO / "data" / "charlm" / f"o5_n{LM_LINES}_ds0.5_std0.5.pkl"
if HAVE_CORPUS and not LM_PATH.exists():
    need_write("Membangun model bahasa")
    started = time.time()
    run([PY, "-m", "src.charlm", "--order", "5", "--lines", LM_LINES, "--drop-space-prob", "0.5", "--standard-prob", "0.5"], tail=3)
    RESULTS["waktu model bahasa"] = (f"{(time.time() - started) / 60:.1f} menit", f"{LM_LINES:,} baris")
print(f"model bahasa: {LM_PATH.relative_to(REPO)} ({'ada' if LM_PATH.exists() else 'tidak ada'})")
''')

C(r'''
from src.augment import build_augment
from src.beam import greedy_ids, line_log_probs, prefix_beam_search
from src.charlm import CharLM
from src.render import EmptyRender, RenderClipped

ALPHA, BETA, WIDTH = 0.25, 0.5, 16   # setelan resmi untuk fase9_ctrl (src/serve.py)
if CKPT is not None and HAVE_CORPUS and LM_PATH.exists():
    lm = CharLM.load(LM_PATH)
    m_inf, t_inf = load_checkpoint(CKPT, DEVICE)
    heavy = build_augment("heavy")
    demo_font = JAVATEXT or FONTS[0]
    rng = random.Random(5)
    rows, refs, greedy_out, beam_out = [], [], [], []
    while len(rows) < 8:
        text = rng.choice(split_lines["test"])
        try:
            img = render_line(text, demo_font, 64)
        except (RenderClipped, EmptyRender):
            continue
        if len(rows) % 2:
            img = heavy(img, random.Random(len(rows)))   # separuh contoh dengan augmentasi berat
        with torch.no_grad():
            lp = line_log_probs(img, m_inf, DEVICE)
        g = t_inf.to_logical(t_inf.decode(greedy_ids(lp)))
        b = t_inf.to_logical(t_inf.decode(prefix_beam_search(lp, t_inf.charset, lm, ALPHA, BETA, WIDTH)))
        refs.append(text); greedy_out.append(g); beam_out.append(b)
        rows.append([img, text, g, b, f"{cer([text], [g]):.1%} / {cer([text], [b]):.1%}"])
    show_rows(["citra (" + demo_font.stem + ")", "label", "greedy", "beam + LM", "CER greedy / beam"], rows, jv_cols=(1, 2, 3))
    print(f"8 contoh: CER greedy {cer(refs, greedy_out):.2%}, beam + LM {cer(refs, beam_out):.2%} (contoh, bukan evaluasi)")

if MY_IMAGE and CKPT is not None:
    img = Image.open(MY_IMAGE)
    m_inf, t_inf = load_checkpoint(CKPT, DEVICE)
    with torch.no_grad():
        lp = line_log_probs(img, m_inf, DEVICE)
    show_rows(["citra Anda", "greedy", "beam + LM"],
              [[img.convert("L"), t_inf.to_logical(t_inf.decode(greedy_ids(lp))),
                t_inf.to_logical(t_inf.decode(prefix_beam_search(lp, t_inf.charset, CharLM.load(LM_PATH), ALPHA, BETA, WIDTH)))
                if LM_PATH.exists() else "-"]], jv_cols=(1, 2))
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 11. Test suite

`pytest` repo (433 test di laptop). Test yang butuh data yang tidak ada di mesin ini (font tambahan, checkpoint, laporan resmi, NusaAksara) dilewati otomatis. Pada `QUICK=True` hanya modul inti yang dijalankan dan test round-trip korpus penuh (~6 menit) dilewati.
''')

C(r'''
PYTEST_QUICK = ["tests/test_tokenizer.py", "tests/test_shapes.py", "tests/test_dataset.py", "tests/test_train.py",
                "tests/test_augment.py", "tests/test_beam.py", "tests/test_charlm.py", "tests/test_spelling.py",
                "tests/test_real.py", "tests/test_transformer_model.py"]
cmd = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--color=no", "-o", "addopts="]
cmd += [*PYTEST_QUICK, "-k", "not corpus_"] if QUICK else [
    # Dua test yang bergantung pada kondisi laptop, bukan pada kode: nama laporan gerbang resmi (di server berawalan linux_) dan
    # BasaJan yang hanya menumpuk di Pillow 11.3 (.venv laptop).
    "--deselect", "tests/test_export_datasets.py::test_real_card_is_internally_consistent",
    "--deselect", "tests/test_slant.py::test_known_font_defects_are_detected"]
started = time.time()
try:
    out = run(cmd, tail=4)
    RESULTS["pytest"] = (out[-1].strip("= "), ("modul inti" if QUICK else "semua") + f", {(time.time() - started) / 60:.1f} menit")
except RuntimeError as e:
    RESULTS["pytest"] = ("GAGAL", str(e)[:120])
    print(e)
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 12. Alih aksara ke Latin dan CER Latin (paper: Tabel III, Tabel V, Gambar 4)

Paper mengukur alur **baris → aksara → Latin**. Alih aksara memakai aturan per suku kata; sumber kebenarannya `web/app/Support/Transliterator.php`. Mesin ini tidak punya PHP, jadi `notebooks/nb_helpers.py` berisi porting Python-nya. Kodenya sengaja tidak di `src/` atau `scripts/`: alih aksara adalah tahap di luar OCR (aturan Scope di CLAUDE.md).

**CER Latin** = CER atas huruf saja (huruf kecil, spasi dan tanda baca dibuang) terhadap transliterasi manusia NusaAksara. Dengan label aksara yang benar sebagai masukan, CER Latin mengukur transliterator saja; selisih terhadap keluaran model adalah galat yang ditambahkan pengenalan.

Sel kedua mengunduh transliterasi manusia sekali (lisensi NusaAksara non-komersial; berkasnya diabaikan git). Tabel di bawah hanya berisi angka agregat.
''')

C(r'''
import re
sys.path.append(str(REPO / "notebooks"))
import nb_helpers as nb
from rapidfuzz.distance import Levenshtein
from rep_seeds import SEEDS, cer as rows_cer, hier_ci, load_pred, ned as rows_ned, paired, predict_run

PRED_DIR = REPO / "out" / "rep_seeds" / "pred"
KJ_PRED_DIR = REPO / "out" / "kajawen" / "pred"
CHECKS = []   # (butir, angka di paper, angka dihitung di sini) -> bagian 21


def check(label: str, paper: float, computed: float, digits: int = 2, tol: float = 0.0) -> None:
    CHECKS.append((label, paper, computed, digits, tol))


# Kesetaraan porting: semua kasus uji PHP harus sama persis.
php = (REPO / "web" / "tests" / "Unit" / "TransliteratorTest.php").read_text(encoding="utf-8")
pairs = re.findall(r"=> \['([^']*)', '([^']*)'\]", php)
beda = [(a, b, nb.to_latin(a)) for a, b in pairs if nb.to_latin(a) != b]
print(f"kasus uji PHP: {len(pairs)}, berbeda dari porting Python: {len(beda)}")
assert not beda, beda
RESULTS["porting transliterator"] = (f"{len(pairs)}/{len(pairs)} kasus", "sama dengan test PHP")
show_rows(["aksara", "render (Noto)", "Latin (porting)", "yang diharapkan test PHP"],
          [[a, render_line(a, FONTS[0], 40), nb.to_latin(a), b] for a, b in pairs[:8]], jv_cols=(0,))
''')

C(r'''
TRANSLIT = REPO / "data" / "real" / "nusaaksara" / "transliteration.json"
HAVE_REAL_PRED = REAL_LABELS.exists() and (PRED_DIR / "fase9_ctrl.jsonl").exists()
ann = nb.fetch_annotations(TRANSLIT) if REAL_LABELS.exists() else {}
print("transliterasi manusia NusaAksara:", len(ann), "berkas")

LM_FULL = REPO / "data" / "charlm" / "o5_n300000_ds0.5_std0.5.pkl"
BEAM_PRED = PRED_DIR / "fase9_ctrl_beam.jsonl"
if OFFICIAL_CKPT.exists() and LM_FULL.exists() and REAL_LABELS.exists():
    n = nb.read_beam(OFFICIAL_CKPT, LM_FULL, REAL_LABELS, BEAM_PRED)
    print("bacaan beam + LM model resmi:", f"{n} baris dibaca" if n else "sudah ada, tidak diulang")
if RUN_BASELINE_READ and (CKPT_DIR / "rep_base" / "last.pt").exists() and REAL_LABELS.exists():
    predict_run("rep_base")   # baseline yang dilatih ulang di server: resep sama dengan baseline paper, seed dan mesin lain


def latin_rows(name: str, source: str = "hyp") -> list[dict]:
    """Baris prediksi dengan edit Latin: `source` = 'hyp' (keluaran model) atau 'ref' (label aksara, transliterator saja)."""
    out = []
    for r in load_pred(name):
        ref = nb.letters_only(ann[Path(r["image"]).name])
        hyp = nb.letters_only(nb.to_latin(r[source]))
        out.append({"page": r["page"], "kind": r["kind"], "ref": ref, "edits": Levenshtein.distance(ref, hyp), "norm": max(len(ref), len(hyp))})
    return out


def pick(rows: list[dict], kind_: str) -> list[dict]:
    return rows if kind_ == "semua" else [r for r in rows if r["kind"] == kind_]


LATIN = {}
if HAVE_REAL_PRED:
    runs_latin = [("Label aksara benar (transliterator saja)", "fase9_ctrl", "ref"), ("Model yang diusulkan, greedy", "fase9_ctrl", "hyp")]
    if BEAM_PRED.exists():
        runs_latin.append(("Model yang diusulkan, beam + LM", "fase9_ctrl_beam", "hyp"))
    if (PRED_DIR / "rep_base.jsonl").exists():
        runs_latin.append(("Baseline dilatih ulang di server (rep_base), greedy", "rep_base", "hyp"))
    table = []
    for label, name, source in runs_latin:
        rows = latin_rows(name, source)
        script = None if source == "ref" else pick(load_pred(name), "cetak")
        LATIN[label] = {k: 100 * rows_cer(pick(rows, k)) for k in ("cetak", "tulisan tangan", "semua")}
        LATIN[label]["aksara"] = None if script is None else 100 * rows_cer(script)
        v = LATIN[label]
        table.append([label, "-" if v["aksara"] is None else f"{v['aksara']:.2f}%", f"{v['cetak']:.2f}%", f"{v['tulisan tangan']:.2f}%", f"{v['semua']:.2f}%"])
    table.insert(1, ["Baseline paper (checkpoint laptop, tidak ada di server)", "82.18%", "61.48%", "97.57%", "80.19%"])
    show_rows(["masukan transliterator", "CER aksara, cetak", "CER Latin, cetak", "CER Latin, tulisan tangan", "CER Latin, semua"], table)
    print("Catatan: baseline yang dilatih ulang di server memakai resep yang sama dengan baseline paper, tetapi seed dan mesinnya lain. "
          "Tanpa degradasi tiruan pindaian, CER model ini pada citra nyata sangat tidak stabil antar-run, jadi angkanya hanya pembanding kasar.")
    t = LATIN["Label aksara benar (transliterator saja)"]
    g = LATIN["Model yang diusulkan, greedy"]
    for k, paper in (("cetak", 7.09), ("tulisan tangan", 7.16), ("semua", 7.13)):
        check(f"CER Latin transliterator, {k}", paper, t[k])
    for k, paper in (("cetak", 19.30), ("tulisan tangan", 33.34), ("semua", 26.58)):
        check(f"CER Latin greedy, {k}", paper, g[k])
    check("CER aksara greedy, cetak", 12.34, g["aksara"])
    if "Model yang diusulkan, beam + LM" in LATIN:
        b = LATIN["Model yang diusulkan, beam + LM"]
        for k, paper in (("cetak", 16.62), ("tulisan tangan", 29.41), ("semua", 23.25)):
            check(f"CER Latin beam, {k}", paper, b[k])
        check("CER aksara beam, cetak", 10.77, b["aksara"])
    added = 100 * (g["cetak"] - t["cetak"]) / g["cetak"]
    check("porsi galat Latin dari pengenalan (%, hampiran)", 63, added, 0)
    print(f"galat Latin yang ditambahkan pengenalan pada baris cetak: {added:.1f}%")
''')

C(r'''
# Gambar 4 paper: CER aksara dan Latin pada baris cetak (baseline memakai angka paper dari checkpoint laptop).
if LATIN:
    g, t = LATIN["Model yang diusulkan, greedy"], LATIN["Label aksara benar (transliterator saja)"]
    b = LATIN.get("Model yang diusulkan, beam + LM")
    labels = ["Aksara benar", "Baseline\n(paper)", "Usulan,\ngreedy"] + (["Usulan,\nbeam + LM"] if b else [])
    script = [None, 82.18, g["aksara"]] + ([b["aksara"]] if b else [])
    latin = [t["cetak"], 61.48, g["cetak"]] + ([b["cetak"]] if b else [])
    colors = ["#c6efce", "#ffc7ce", "#ffeb9c", "#ffeb9c"]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for i in range(len(labels)):
        ax.axvspan(i - 0.5, i + 0.5, color=colors[i], alpha=0.75, lw=0)
        if script[i] is not None:
            ax.bar(i - 0.17, script[i], 0.34, color="#1f77d0", label="Aksara Jawa" if i == 1 else None)
        ax.bar(i + 0.17, latin[i], 0.34, color="#ee6c2f", label="Huruf Latin" if i == 1 else None)
        ax.text(i + 0.17, latin[i] + 1.2, f"{latin[i]:.1f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_ylabel("CER baris cetak (%)")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.show()
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 13. Uji statistik (paper: bagian III-D, persamaan 8)

Baris dari halaman yang sama tidak independen, jadi selang kepercayaan (SK 95%) dihitung dengan **bootstrap per halaman** (10.000 resampel) dan selisih dua sistem diuji dengan **uji permutasi berpasangan** antar halaman: tanda selisih edit per halaman ditukar acak, dan p = (1 + N) / (1 + B).

Pasangan yang bisa dihitung di mesin ini: beam + LM lawan greedy (keduanya model resmi, dibandingkan dengan angka paper), dan model resmi lawan baseline yang dilatih ulang di server. Baseline paper sendiri (checkpoint `base`) hanya ada di laptop.
''')

C(r'''
import numpy as np


def per_page(rows: list[dict]) -> dict[str, tuple[int, int]]:
    out = {}
    for r in rows:
        e, n = out.get(r["page"], (0, 0))
        out[r["page"]] = (e + r["edits"], n + len(r["ref"]))
    return out


def boot_delta(a: list[dict], b: list[dict], resamples: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Selisih CER a - b (poin) dan SK 95% bootstrap halaman."""
    pa, pb = per_page(a), per_page(b)
    pages = sorted(pa)
    ea, na = np.array([pa[p] for p in pages]).T
    eb, nb_ = np.array([pb[p] for p in pages]).T
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pages), (resamples, len(pages)))
    diff = ea[idx].sum(1) / na[idx].sum(1) - eb[idx].sum(1) / nb_[idx].sum(1)
    return 100 * (ea.sum() / na.sum() - eb.sum() / nb_.sum()), 100 * np.percentile(diff, 2.5), 100 * np.percentile(diff, 97.5)


def perm_p(a: list[dict], b: list[dict], resamples: int = 10_000, seed: int = 0) -> float:
    """Uji permutasi berpasangan dua sisi: tanda selisih edit per halaman ditukar acak (persamaan 8 paper)."""
    pa, pb = per_page(a), per_page(b)
    d = np.array([pa[p][0] - pb[p][0] for p in sorted(pa)])
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1, 1], size=(resamples, len(d)))
    return (1 + (np.abs((signs * d).sum(1)) >= abs(d.sum())).sum()) / (1 + resamples)


if HAVE_REAL_PRED and BEAM_PRED.exists():
    g, b = pick(load_pred("fase9_ctrl"), "cetak"), pick(load_pred("fase9_ctrl_beam"), "cetak")
    d, lo, hi = boot_delta(b, g)
    p = perm_p(b, g)
    print(f"beam + LM - greedy, CER aksara baris cetak: {d:+.2f} poin, SK 95% [{lo:+.2f}, {hi:+.2f}], p = {p:.4f}")
    check("beam - greedy, selisih CER cetak", -1.56, d)
    check("beam - greedy, SK bawah", -2.00, lo, tol=0.05)   # batas SK: boleh beda derau Monte Carlo (pembangkit acak lain)
    check("beam - greedy, SK atas", -1.13, hi, tol=0.05)
    if (PRED_DIR / "rep_base.jsonl").exists():
        base_s, off_s = pick(load_pred("rep_base"), "cetak"), g
        base_l, off_l = pick(latin_rows("rep_base"), "cetak"), pick(latin_rows("fase9_ctrl"), "cetak")
        for what, a_, b_, paper in (("aksara", off_s, base_s, "-69.85 [-73.98, -65.48]"), ("Latin", off_l, base_l, "-42.19 [-44.40, -39.73]")):
            d, lo, hi = boot_delta(a_, b_)
            print(f"usulan - baseline server, CER {what}: {d:+.2f} poin, SK 95% [{lo:+.2f}, {hi:+.2f}], p = {perm_p(a_, b_):.4f}"
                  f"   (paper, baseline laptop: {paper}, p < 0.001)")
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 14. Perbandingan dengan metode lain (paper: Tabel VI)

VLM zero-shot dan Tesseract membaca potongan NusaAksara yang sama sekali per metode. Keluaran mereka (`out/methods/`) ada di laptop, jadi tabel berikut menampilkan angka paper, dan menghitung ulang bila berkasnya ada di mesin ini. Baris CRNN selalu dihitung dari bacaan model resmi.
''')

C(r'''
PAPER_METHODS = [("Claude Opus 5.5", "VLM, zero-shot", 77.23, 83.61, 0.00), ("GPT-5.6 Sol", "VLM, zero-shot", 85.42, 94.13, 0.00),
                 ("GPT-4o", "VLM, zero-shot", 85.99, 111.97, 0.00), ("Tesseract 5 (model jav)", "OCR umum", 99.72, 109.33, 0.00)]
rows = []
if HAVE_REAL_PRED:
    for label, name in (("CRNN-CTC, greedy (usulan)", "fase9_ctrl"), ("CRNN-CTC, beam + LM (usulan)", "fase9_ctrl_beam")):
        if (PRED_DIR / f"{name}.jsonl").exists():
            r = pick(load_pred(name), "cetak")
            exact = 100 * sum(x["edits"] == 0 for x in r) / len(r)
            rows.append([label, "kami", f"{100 * rows_ned(r):.2f}%", f"{100 * rows_cer(r):.2f}%", f"{exact:.2f}%", "dihitung di sini"])
            if name == "fase9_ctrl":
                check("NED greedy, cetak", 12.22, 100 * rows_ned(r))
                check("baris persis greedy, cetak (%)", 11.69, exact)
            else:
                check("NED beam, cetak", 10.68, 100 * rows_ned(r))
                check("baris persis beam, cetak (%)", 14.94, exact)
METHODS_DIR = REPO / "out" / "methods"
rows += [[m, t, f"{n:.2f}%", f"{c:.2f}%", f"{e:.2f}%", "angka paper" + ("" if not METHODS_DIR.exists() else "; berkas ada di out/methods")] for m, t, n, c, e in PAPER_METHODS]
show_rows(["metode", "jenis", "NED", "CER", "baris persis", "asal angka"], rows)
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 15. Tabel state of the art (paper: Tabel I)

Tabel I paper berbentuk **daftar centang** (saran dosen pembimbing, 2026-12-18): tiap karya diperiksa terhadap empat ciri, yaitu dibaca tanpa dipotong jadi karakter, diuji pada halaman cetak nyata, dilatih tanpa citra nyata, dan keluarannya sampai huruf Latin. Kolom terakhir tetap satu metrik, **CER**: karya yang melaporkan metrik lain (akurasi, kemiripan Levenshtein) diberi tanda pisah. `n.s.` berarti tidak bisa dipastikan dari publikasinya dan `n/a` berarti sistemnya dipakai apa adanya tanpa dilatih. Tanda pisah bukan kritik, karena tiap karya punya tujuan lain, dan CER-nya berasal dari data yang berbeda sehingga **tidak bisa dibandingkan langsung**. Sel di bawah juga mencocokkan tiap baris dengan Tabel I di `docs/paper_v4/main.tex`.
''')

C(r'''
import re

YES, NO, NS, NA = "✓", "–", "n.s.", "n/a"
# (karya, masukan, tanpa dipotong, cetak nyata di data uji, tanpa citra nyata di data latih, keluaran Latin, CER, sumber)
SOTA = [
    ("Dewa dkk. 2018", "karakter tulisan tangan", NO, NO, NO, NO, NO, "doi:10.22146/ijccs.31144"),
    ("Susanto dkk. 2023 (dua makalah)", "karakter tulisan tangan", NO, NO, NO, NO, NO, "doi:10.11591/ijece.v13i6.pp6629-6636, doi:10.11591/ijai.v12.i3.pp1448-1458"),
    ("Fateah dkk. 2026", "karakter tulisan tangan", NO, NO, NO, NO, NO, "doi:10.11591/ijai.v15.i1.pp443-453"),
    ("Kesaulya dkk. 2022", "citra teks", NO, YES, NO, NS, "38,09%", "doi:10.1109/IES55876.2022.9888527"),
    ("Naufal dkk. 2024", "citra teks", NO, NS, NS, YES, NO, "doi:10.62527/joiv.8.3.2566"),
    ("Widiarti dkk. 2026", "halaman cetak", NO, YES, NO, YES, NO, "doi:10.48084/etasr.15502"),
    ("Hidayatullah dkk. 2024", "kata hasil render", YES, NO, YES, NS, NO, "Jurnal INTEK 7(2), 2024"),
    ("Yuhri dkk. 2026", "kata hasil render", YES, NO, YES, NS, "0,29%", "doi:10.29407/trcqtt87"),
    ("NusaAksara 2025", "baris", YES, YES, NO, YES, "di atas 100% untuk semua model", "doi:10.18653/v1/2025.acl-long.1377"),
    ("GlotOCR Bench 2026", "kalimat hasil render", YES, NO, NA, NO, "di atas 5% pada setiap kalimat (CER dibatasi 100%, spasi diabaikan)", "arXiv:2604.12978"),
    ("Ruldeviyani dkk. 2024 (Pegon)", "baris Pegon", YES, YES, NO, NO, "43% pada baris nyata, 15% sesudah fine-tune pada separuhnya", "doi:10.1016/j.heliyon.2024.e35959"),
    ("Penelitian ini", "baris", YES, YES, YES, YES, "12,34% cetak; 20,31% semua baris; Kajawen segar 8,59% (spasi diabaikan)", "bagian 9, 19c"),
]
show_rows(["karya", "masukan", "tanpa dipotong", "cetak nyata di data uji", "tanpa citra nyata di data latih", "keluaran Latin", "CER", "sumber"],
          [list(r) for r in SOTA])

# Baris yang sama di paper: empat centang dan angka CER tiap karya harus sama dengan Tabel I di main.tex.
tex = (REPO / "docs" / "paper_v4" / "main.tex").read_text(encoding="utf-8")
block = tex[tex.index(r"\label{tab:sota}"):]
block = block[block.index(r"\midrule"):block.index(r"\bottomrule")]
paper_rows = [[c.strip() for c in line.rstrip("\\ ").split(" & ")] for line in block.splitlines() if line.count(" & ") == 6]
mark = lambda c: {r"\checkmark": YES, "--": NO}.get(c, c)   # noqa: E731
numbers = lambda c: sorted(re.findall(r"\d+(?:\.\d+)?", c.replace(",", ".").replace(r"$^{a}$", "").replace(r"$^{\dagger}$", "")))   # noqa: E731
same = sum([mark(c) for c in p[2:6]] == list(n[2:6]) and (mark(p[6]) == NO) == (n[6] == NO) and numbers(p[6]) == numbers(n[6].split("(")[0] if n[0].startswith("GlotOCR") else n[6])
           for p, n in zip(paper_rows, SOTA))
print(f"\n{same} dari {len(SOTA)} baris sama dengan Tabel I di docs/paper_v4/main.tex ({len(paper_rows)} baris di paper)")
assert len(paper_rows) == len(SOTA) == same, "Tabel I di paper dan daftar di sel ini tidak sejalan"
full = [r[0] for r in SOTA if list(r[2:6]) == [YES] * 4]
print("karya yang memenuhi keempat ciri:", ", ".join(full))
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 16. Faktor resep latih: tiga seed per lengan (paper: skenario keempat, Tabel VII)

Desain "tinggalkan satu faktor": semua lengan mulai dari satu checkpoint dasar (`rep_base`), lalu 3.000 langkah dengan seed 1, 2, 3. Sebuah efek disebut **terbukti** bila ketiga selisih seed bertanda sama **dan** SK 95% bootstrap halaman atas rata-rata selisih tidak memuat 0. Aturan analisis ditulis sebelum training. Eksperimen ini ±3 jam di RTX 5090, jadi bawaannya sel ini hanya membaca hasil yang sudah ada; perintah untuk mengulangnya ada di bawah. Pilih `RUN_EXPERIMENTS = True` untuk menjalankannya dari notebook.
''')

C(r'''
if RUN_EXPERIMENTS:
    need_write("Eksperimen")
    run([PY, "scripts/rep_seeds.py", "run"], env={"NVIDIA_TF32_OVERRIDE": "0"}, tail=10)    # fase 12: rep_base + 5 lengan x 3 seed
    run([PY, "scripts/rep_seeds.py", "analyze"], tail=10)
    run([PY, "scripts/rep_seeds.py", "fase13"], env={"NVIDIA_TF32_OVERRIDE": "0"}, tail=10)  # urutan logis dan 2 penyelaras alternatif
    run([PY, "scripts/rep_seeds.py", "logical"], tail=10)
    run([PY, "scripts/rep_seeds.py", "hier"], tail=10)
    run(["bash", "scripts/run_fase15.sh"], tail=10)   # fase 15: rep_nodrop dan rep_bare x 3 seed, baca Kajawen, analisis
else:
    print("RUN_EXPERIMENTS = False: memakai hasil yang sudah ada di out/rep_seeds dan out/kajawen")
    print("Perintah: NVIDIA_TF32_OVERRIDE=0 python scripts/rep_seeds.py run; python scripts/rep_seeds.py analyze; "
          "NVIDIA_TF32_OVERRIDE=0 python scripts/rep_seeds.py fase13; python scripts/rep_seeds.py logical; python scripts/rep_seeds.py hier")
''')

C(r'''
RS, KJD = REPO / "out" / "rep_seeds", REPO / "out" / "kajawen"
HAVE_REP = (RS / "summary.json").exists() and (KJD / "summary.json").exists() and (RS / "summary_hier.json").exists()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def latin_mean(prefix: str) -> float:
    return float(np.mean([100 * rows_cer(pick(latin_rows(f"{prefix}_s{s}"), "cetak")) for s in SEEDS]))


def eff(e: dict, key: str = "ci95_pages") -> str:
    star = "*" if e.get("established") else ""
    return f"{100 * e['mean_diff']:+.2f}{star} [{100 * e[key][0]:+.2f}, {100 * e[key][1]:+.2f}]"


if HAVE_REP:
    S, KJ, HI = load_json(RS / "summary.json"), load_json(KJD / "summary.json"), load_json(RS / "summary_hier.json")["effects"]
    LOG = load_json(RS / "summary_logical.json")
    kj_mean = lambda p: 100 * float(np.mean([KJ["models"][f"{p}_s{s}"]["cer"] for s in SEEDS]))   # noqa: E731
    pr_mean = lambda a: 100 * float(np.mean(S["cer"][a]["cetak"]))   # noqa: E731
    table = [["Resep penuh", f"{pr_mean('full'):.2f}", "acuan", "-", f"{latin_mean('rep_full'):.2f}" if ann else "-", f"{kj_mean('rep_full'):.2f}", "acuan"]]
    names = {"nofonts": "Tanpa font tambahan", "notrack": "Tanpa jarak suku kata", "nostd": "Tanpa ejaan baku", "noscan": "Tanpa degradasi tiruan pindaian"}
    PAPER = {"nofonts": (28.81, 12.84, 12.53, 21.32, 11.15, 34.51), "notrack": (32.84, 16.88, 0.76, 10.38, 0.21, 22.56),
             "nostd": (16.31, 0.34, 0.35, 11.11, 0.95, 23.10), "noscan": (48.89, 32.93, 31.90, 19.27, 9.10, 49.28)}
    check("resep penuh, CER cetak rata-rata", 15.97, pr_mean("full"))
    check("resep penuh, CER Kajawen rata-rata", 10.17, kj_mean("rep_full"))
    if ann:
        check("resep penuh, CER Latin cetak rata-rata", 22.85, latin_mean("rep_full"))
    for arm, label in names.items():
        f, ns, k = S["factors"][arm], HI[f"rep_{arm} - rep_full"]["nusaaksara_printed_no_space"], KJ["effects"][f"{arm} - full"]
        lat = latin_mean(f"rep_{arm}") if ann else None
        table.append([label, f"{pr_mean(arm):.2f}", eff(f), f"{100 * ns['mean_diff']:+.2f}" + ("*" if ns.get("established") else ""),
                      "-" if lat is None else f"{lat:.2f}", f"{kj_mean(f'rep_{arm}'):.2f}", eff(k)])
        p = PAPER[arm]
        check(f"{arm}: CER cetak", p[0], pr_mean(arm))
        check(f"{arm}: selisih cetak", p[1], 100 * f["mean_diff"])
        check(f"{arm}: selisih tanpa spasi", p[2], 100 * ns["mean_diff"])
        check(f"{arm}: CER Kajawen", p[3], kj_mean(f"rep_{arm}"))
        check(f"{arm}: selisih Kajawen", p[4], 100 * k["mean_diff"])
        if lat is not None:
            check(f"{arm}: CER Latin cetak", p[5], lat)
    lf, ln, lk = LOG["logical_minus_full_printed"], HI["rep_logical - rep_full"]["nusaaksara_printed_no_space"], LOG["kajawen"]["logical_minus_full"]
    lg_cer = 100 * float(np.mean(LOG["cer"]["rep_logical"]["cetak"]))
    lg_kj = 100 * float(np.mean(LOG["kajawen"]["cer"]["rep_logical"]))
    table.append(["Urutan logis", f"{lg_cer:.2f}", eff(lf), f"{100 * ln['mean_diff']:+.2f}", f"{latin_mean('rep_logical'):.2f}" if ann else "-", f"{lg_kj:.2f}", eff(lk)])
    check("urutan logis: selisih cetak", -0.37, 100 * lf["mean_diff"])
    check("urutan logis: selisih Kajawen", 0.26, 100 * lk["mean_diff"])
    if (RS / "summary_fase15.json").exists():   # fase 15: tanpa buang spasi, dan resep baseline dengan anggaran yang sama
        F15 = load_json(RS / "summary_fase15.json")
        PAPER15 = {'nodrop': (16.29, 0.33, 0.18, 10.75, 0.58, 23.0), 'bare': (89.51, 73.55, 49.14, 47.89, 37.72, 65.93)}
        for arm, label in (("nodrop", "Tanpa buang spasi"), ("bare", "Tanpa semua bahan (anggaran sama)")):
            e15 = F15["effects"][f"rep_{arm} - rep_full"]
            p15, n15, k15 = e15["nusaaksara_printed"], e15["nusaaksara_printed_no_space"], e15["kajawen"]
            mean15, kj15 = 100 * float(np.mean(F15["cer"][f"rep_{arm}"]["cetak"])), 100 * float(np.mean(k15["cer"]))
            lat15 = latin_mean(f"rep_{arm}") if ann else None
            table.append([label, f"{mean15:.2f}", eff(p15), f"{100 * n15['mean_diff']:+.2f}" + ("*" if n15.get("established") else ""),
                          "-" if lat15 is None else f"{lat15:.2f}", f"{kj15:.2f}", eff(k15)])
            q = PAPER15[arm]
            check(f"{arm}: CER cetak", q[0], mean15)
            check(f"{arm}: selisih cetak", q[1], 100 * p15["mean_diff"])
            check(f"{arm}: selisih tanpa spasi", q[2], 100 * n15["mean_diff"])
            check(f"{arm}: CER Kajawen", q[3], kj15)
            check(f"{arm}: selisih Kajawen", q[4], 100 * k15["mean_diff"])
            if lat15 is not None:
                check(f"{arm}: CER Latin cetak", q[5], lat15)
        print(f"rep_base, CER cetak: {100 * F15['cer_rep_base_printed']:.2f}%; rep_bare - rep_base {100 * F15['effects']['rep_bare - rep_base']['nusaaksara_printed']['mean_diff']:+.2f} poin")
    show_rows(["lengan", "NusaAksara cetak, rata-rata", "selisih [SK 95%]", "selisih tanpa spasi", "CER Latin cetak", "Kajawen, rata-rata", "selisih [SK 95%]"], table)
    print("* = terbukti (ketiga selisih searah dan SK tidak memuat 0)")
    print(f"sebaran resep penuh antar-seed: SD {100 * S['full_printed_sd']:.2f} poin di cetak, {100 * KJ['full_sd']:.2f} poin di Kajawen")

    effects = [(names[a], 100 * S["factors"][a]["mean_diff"], 100 * KJ["effects"][f"{a} - full"]["mean_diff"]) for a in names]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    y = np.arange(len(effects))
    ax.barh(y + 0.18, [e[1] for e in effects], 0.34, color="#1f77d0", label="NusaAksara cetak")
    ax.barh(y - 0.18, [e[2] for e in effects], 0.34, color="#ee6c2f", label="Kajawen")
    ax.set_yticks(y, [e[0] for e in effects])
    ax.set_xlabel("kenaikan CER bila faktor dibuang (poin)")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.show()
else:
    print("hasil replikasi belum ada: jalankan RUN_EXPERIMENTS = True, atau salin out/rep_seeds dan out/kajawen")
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 17. Set uji cetak kedua: Kajawen (paper: bagian III-A3, hasil bagian IV-G)

Majalah *Kajawen* (1927–1928), domain publik; transkripsi sukarelawan di Wikisource. Label tiap baris dibuat oleh penyelaras CTC yang tidak pernah dievaluasi, dan tiap model membaca set ini **sekali**. Di bawah ini contoh barisnya dengan label dan bacaan model resmi, lalu hasil dan sensitivitasnya terhadap penyelaras. Kode dan data set ini ada di `kajawen-lines/`.
''')

C(r'''
KJ_DATA = REPO / "kajawen-lines" / "data"
HAVE_KJ = (KJ_PRED_DIR / "fase9_ctrl.jsonl").exists() and KJ_DATA.exists()
if HAVE_KJ:
    rows = [r for r in load_pred("fase9_ctrl", KJ_PRED_DIR, no_space=True) if r["status"] == "kept"]
    rng = random.Random(0)
    show_rows(["citra (domain publik)", "label", "bacaan model resmi", "CER baris"],
              [[Image.open(KJ_DATA / r["image"]).convert("L"), r["ref"], r["hyp"].replace(" ", ""), f"{100 * r['edits'] / max(1, len(r['ref'])):.1f}%"]
               for r in rng.sample(rows, 6)], jv_cols=(1, 2))
    print(f"{len(rows)} baris; {sum(len(r['ref']) for r in rows):,} karakter; CER tanpa spasi {100 * rows_cer(rows):.2f}%; NED {100 * rows_ned(rows):.2f}%")
    check("Kajawen, model resmi, CER tanpa spasi", 8.50, 100 * rows_cer(rows))
    RESULTS["Kajawen model resmi"] = (f"{100 * rows_cer(rows):.2f}%", f"{len(rows)} baris, spasi diabaikan")
''')

C(r'''
if HAVE_KJ and HAVE_REP:
    IB, PG, SN = load_json(KJD / "issue_bootstrap.json"), load_json(KJD / "page_level.json"), load_json(KJD / "sensitivity.json")
    o = IB["official"]
    print(f"model resmi: {100 * o['cer']:.2f}%  SK halaman [{100 * o['ci95_pages'][0]:.2f}, {100 * o['ci95_pages'][1]:.2f}]  "
          f"SK terbitan [{100 * o['ci95_issues'][0]:.2f}, {100 * o['ci95_issues'][1]:.2f}]")
    check("Kajawen SK halaman bawah", 7.41, 100 * o["ci95_pages"][0])
    check("Kajawen SK halaman atas", 9.68, 100 * o["ci95_pages"][1])
    check("Kajawen SK terbitan bawah", 7.14, 100 * o["ci95_issues"][0])
    check("Kajawen SK terbitan atas", 9.98, 100 * o["ci95_issues"][1])
    table = []
    for key, label in (("utama", "set utama (penyelaras resep penuh)"), ("alt_noscan", "penyelaras tanpa degradasi pindaian"), ("alt_nofonts", "penyelaras tanpa font tambahan")):
        s = SN["sets"][key]
        table.append([label, f"{s['lines']:,}", f"{100 * s['cer']['fase9_ctrl']:.2f}%" if "cer" in s else "-"])
    table.append(["irisan ketiga set (label sama)", f"{SN['intersection']['lines']:,}", f"{100 * SN['intersection']['cer']['fase9_ctrl']:.2f}%"])
    table.append(["seluruh halaman tanpa penyelaras (44 halaman)", "-", f"{100 * PG['official']['cer']:.2f}%"])
    show_rows(["set label", "baris", "CER model resmi"], table)
    check("Kajawen penyelaras noscan", 7.31, 100 * SN["sets"]["alt_noscan"]["cer"]["fase9_ctrl"])
    check("Kajawen penyelaras nofonts", 7.55, 100 * SN["sets"]["alt_nofonts"]["cer"]["fase9_ctrl"])
    check("Kajawen irisan", 6.32, 100 * SN["intersection"]["cer"]["fase9_ctrl"])
    check("Kajawen tanpa penyelaras (halaman)", 18.49, 100 * PG["official"]["cer"])
    print("CER model resmi di seluruh halaman menghitung juga judul, keterangan, potongan bukan teks, dan salah potong, "
          "jadi CER semua baris cetak halaman ini kemungkinan berada di antara dua angka tersebut.")
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 18. Pengenal lain yang dilatih pada data yang sama (paper: skenario kelima)

- **kraken 7.1** (toolkit OCR mapan): pelatih dan jaringan VGSL bawaannya, data latih dan anggaran sama dengan CRNN tiga seed. Lengan `w4` hanya mengubah pooling terakhir supaya langkah lebar 4, seperti CRNN. Skrip: `scripts/baseline_kraken.py`, venv `.venv-kraken/`.
- **Attention encoder-decoder** dan **Transformer + CTC**: laju belajar dan anggaran CRNN, tanpa penyetelan.

Menurut aturan yang ditulis sebelum training, titik akhir utama kraken adalah CER baris cetak NusaAksara, `kraken − CRNN` berpasangan per seed. Yang dibandingkan CRNN tiga seed (3.000 langkah), bukan model resmi (9.298 langkah).
''')

C(r'''
if RUN_EXPERIMENTS:
    need_write("Baseline kraken")
    run(["bash", "scripts/run_baseline_kraken.sh"], tail=15)
else:
    print("RUN_EXPERIMENTS = False: memakai hasil yang sudah ada. Perintah (+5 jam): bash scripts/run_baseline_kraken.sh")

if (RS / "summary_kraken.json").exists():
    K = load_json(RS / "summary_kraken.json")
    f2 = lambda xs: " / ".join(f"{100 * x:.2f}" for x in xs)   # noqa: E731
    r = K["reference"]
    table = [["CRNN (3 seed)", f2(r["cer_printed"]), "-", f2(r["cer_kajawen"]), "-", f2(r["cer_page"]), f2(r["synthetic"])]]
    labels = {"default": "kraken, jaringan bawaan", "w4": "kraken, langkah lebar 4"}
    expect = {"default": (-1.25, 2.04, 1.49), "w4": (-2.52, 1.14, 0.62)}
    for arch, label in labels.items():
        a, m = K["arms"][arch], K["arms"][arch]["minus_rep_full"]
        table.append([label, f2(a["cer"]["cetak"]), eff(m["printed"]), f2(a["cer_kajawen"]), eff(m["kajawen"]), f2(a["cer_page"]), f2(a["synthetic"])])
        check(f"{arch}: selisih cetak", expect[arch][0], 100 * m["printed"]["mean_diff"])
        check(f"{arch}: selisih Kajawen", expect[arch][1], 100 * m["kajawen"]["mean_diff"])
        check(f"{arch}: selisih halaman", expect[arch][2], 100 * m["page"]["issues"]["mean_diff"])
        print(f"{label}: tahap dasar berhenti di langkah {a['base']['last_step']}, val terbaik {100 * a['base']['best_val']:.2f}%; "
              f"SK hierarkis cetak [{100 * m['printed']['ci95_hier'][0]:+.2f}, {100 * m['printed']['ci95_hier'][1]:+.2f}]")
    show_rows(["model", "cetak s1/s2/s3", "selisih cetak [SK 95%]", "Kajawen s1/s2/s3", "selisih Kajawen [SK 95%]", "halaman Kajawen", "sintetis bersih"], table)
    print("* = terbukti (ketiga selisih searah dan SK tidak memuat 0)")
if (RS / "summary_attn.json").exists():
    A = load_json(RS / "summary_attn.json")
    am = A["attn_minus_crnn_printed"]
    print(f"\nattention: cetak {f2(A['cer']['attn_full']['cetak'])}%, selisih terhadap CRNN {eff(am)}")
    check("attention: CER cetak rata-rata", 34.77, 100 * float(np.mean(A["cer"]["attn_full"]["cetak"])))
    print("Transformer + CTC (rantai model resmi, satu run per tahap, laptop): 14,11% lawan 12,34% di baris cetak, +1,77 [+1,14; +2,35]")
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 19. Dari mana sisa galat (paper: Diskusi)

Sumber berkasnya `scripts/error_breakdown.py` dan `scripts/paper_analysis.py`: rincian suntingan per kelas tanda, diagnostik "teks yang sama dirender bersih", dan tumpang-tindih teks uji dengan teks latih.
''')

C(r'''
EB, PA = REPO / "out" / "compare" / "error_breakdown.json", REPO / "out" / "compare" / "paper_analysis.json"
if EB.exists():
    e = load_json(EB)
    classes = e["nusaaksara_printed"]["classes"]
    show_rows(["kelas", "suntingan", "porsi suntingan", "galat per karakter kelas ini"],
              [[k, v["edits"], f"{100 * v['share']:.0f}%", "-" if v["per_char"] is None else f"{100 * v['per_char']:.0f}%"] for k, v in sorted(classes.items(), key=lambda kv: -kv[1]["edits"])])
    check("porsi suntingan tanda atas, cetak (%)", 29, 100 * classes["tanda atas"]["share"], 0)
    ov = e["overlap_12gram"]
    print("12-gram label uji yang ada di teks latih: " + ", ".join(f"{k} {100 * v['gram_share']:.1f}%" for k, v in ov.items()))
    print(f"aksara langka di baris cetak: {e['rare_printed']['hits']} dari {e['rare_printed']['n']} terbaca")
if PA.exists():
    a = load_json(PA)
    print("baris cetak, teks yang sama dirender bersih:", ", ".join(f"{k} {100 * v['cetak']['cer']:.2f}%" for k, v in a["rendered"].items()),
          f"(citra nyata {100 * a['real']['cetak']['cer']:.2f}%, SK {100 * a['real']['cetak']['cer_ci'][0]:.1f}-{100 * a['real']['cetak']['cer_ci'][1]:.1f}%)")
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 19b. Analisis untuk menjawab review paper (fase 15)

Menjawab `Review_Paper_Aksara_Jawa_v3_ID.pdf`. Aturannya ditulis di CLAUDE.md sebelum ada angka. Tiap analisis menulis angka ringkas ke `out/review/` (tanpa teks label, transliterasi, atau citra NusaAksara); yang memakai alih aksara ada di `notebooks/nb_review.py`. Perintah: `python notebooks/nb_review.py pages|translit|corpus|spaces`, `python scripts/decode_ablation.py`. Pemilahan halaman kedua dibuat model AI lain dari lembar ber-ID acak, jadi bukan pemeriksaan manusia.
''')

C(r'''
REVIEW = REPO / "out" / "review"
review = {p.stem: load_json(p) for p in sorted(REVIEW.glob("*.json"))}
print("laporan:", sorted(review))
if "page_agreement" in review and "page_sensitivity" in review:
    pa, ps = review["page_agreement"], review["page_sensitivity"]
    print(f"pemilahan buta kedua: sama pada {pa['agree']} dari {pa['pages']} halaman, kappa {pa['kappa']:.2f}; bila halaman yang tidak disepakati mengikuti "
          f"pemilahan kedua: CER cetak {100 * pa['printed_cer_if_second']['script']:.2f}%, Latin {100 * pa['printed_cer_if_second']['latin']:.2f}%")
    show_rows(["halaman dibalik", "CER cetak rata-rata", "rentang 95%", "terburuk ke atas", "terburuk ke bawah"],
              [[k, f"{100 * e['any_page']['mean']:.2f}", f"[{100 * e['any_page']['p2.5']:.2f}, {100 * e['any_page']['p97.5']:.2f}]",
                f"{100 * e['worst_up']:.2f}", f"{100 * e['worst_down']:.2f}"] for k, e in ps["flip"]["script"].items()])
    check("pemilahan: halaman sama", 91, pa["agree"], 0)
    check("pemilahan: kappa", 0.97, pa["kappa"])
    check("pemilahan: CER cetak bila ikut pemilahan kedua", 13.31, 100 * pa["printed_cer_if_second"]["script"])
    check("pemilahan: CER Latin bila ikut pemilahan kedua", 20.19, 100 * pa["printed_cer_if_second"]["latin"])
    for k, lo, hi in (("1", 12.07, 14.05), ("5", 11.88, 15.51), ("9", 11.94, 16.54)):
        check(f"balik {k} halaman: batas bawah", lo, 100 * ps["flip"]["script"][k]["any_page"]["p2.5"])
        check(f"balik {k} halaman: batas atas", hi, 100 * ps["flip"]["script"][k]["any_page"]["p97.5"])
    check("balik 1 halaman: terburuk", 14.64, 100 * ps["flip"]["script"]["1"]["worst_up"])
    check("balik 9 halaman: terburuk", 20.69, 100 * ps["flip"]["script"]["9"]["worst_up"])
    check("balik 9 halaman: terendah", 9.55, 100 * ps["flip"]["script"]["9"]["worst_down"])
if "translit_conventions" in review:
    tc = review["translit_conventions"]
    names = {"E0_letters_only": "huruf saja", "E1_e_family": "+ keluarga e disamakan", "E2_doubled": "+ huruf ganda jadi satu", "E3_dh_th": "+ dh, th jadi d, t"}
    show_rows(["penyetaraan kumulatif", "transliterator saja, cetak", "greedy, cetak", "beam + LM, cetak"],
              [[label, *(f"{100 * tc['levels'][key][src]['printed']:.2f}" for src in ("transliterator_alone", "greedy", "beam_lm"))] for key, label in names.items()])
    for key, paper in (("E1_e_family", 6.00), ("E2_doubled", 4.22), ("E3_dh_th", 4.07)):
        check(f"7,09% sesudah {key}", paper, 100 * tc["levels"][key]["transliterator_alone"]["printed"])
    check("19,30% sesudah E3", 16.18, 100 * tc["levels"]["E3_dh_th"]["greedy"]["printed"])
    check("pengenalan saja, Latin, cetak", 13.25, 100 * tc["additivity"]["greedy"]["printed"])
    check("7,09% dengan angka dan tanda baca", 7.58, 100 * tc["with_digits_and_punctuation"]["transliterator_alone"]["printed"])
    print("kategori suntingan transliterator, cetak:", tc["edit_categories_printed"]["counts"])
    check("suntingan transliterator, cetak", 727, tc["edit_categories_printed"]["total_edits"], 0)
    check("suntingan huruf h", 282, tc["edit_categories_printed"]["counts"]["letter_h"], 0)
if "corpus_filter" in review:
    cf = review["corpus_filter"]
    print(f"penyaring round-trip: {cf['rejected']:,} dari {cf['candidates']:,} baris calon dibuang")
    check("baris dibuang penyaring (%)", 4.18, 100 * cf["rejected_share"])
    check("transliterator pada baris dibuang", 19.94, 100 * cf["rejected_sample"]["E3_dh_th"])
    check("transliterator pada baris lolos", 3.20, 100 * cf["kept_sample"]["E3_dh_th"])
if "spaces" in review:
    sp = review["spaces"]["rep_base"]
    check("rep_base: CER cetak", 102.86, 100 * sp["cer"])
    check("rep_base: CER cetak tanpa spasi keluaran", 74.81, 100 * sp["cer_output_spaces_removed"])
    check("rep_base: spasi keluaran", 3836, sp["output_spaces"], 0)
if "decode_ablation" in review:
    da = review["decode_ablation"]["printed"]
    show_rows(["cara membaca", "CER cetak", "selisih terhadap greedy", "SK 95% halaman"],
              [[k, f"{100 * da['cer'][k]:.2f}", f"{da['delta'][k]['points']:+.2f}" if k in da["delta"] else "acuan",
                f"[{da['delta'][k]['ci95'][0]:+.2f}, {da['delta'][k]['ci95'][1]:+.2f}]" if k in da["delta"] else "-"] for k in da["cer"]])
    for k, paper in {'beam_no_lm': -0.18, 'beam_lm_corpus': -1.43, 'beam_lm_standard': -1.56}.items():
        check(f"ablasi pendekodean: {k}", paper, da["delta"][k]["points"])
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 19c. Set uji segar, fine-tune pada baris nyata, dan koreksi Holm (fase 16; paper: skenario keenam)

Menjawab review simulasi Q1 (aturan di CLAUDE.md, ditulis sebelum ada angka). 44 halaman Kajawen lama menjadi set pengembangan; 44 halaman baru menjadi **set uji segar** yang dibaca sekali per model. `ft` = model resmi + 1.000 langkah dengan 1.199 baris nyata, `ftctrl` = sama tanpa baris nyata. Perintah: `bash kajawen-lines/code/run_fresh.sh`, lalu `python scripts/fase16.py holm|split|train|read|analyze`.
''')

C(r'''
F16_PATH, HOLM_PATH = RS / "summary_fase16.json", RS / "summary_holm.json"
if F16_PATH.exists():
    F16 = load_json(F16_PATH)
    cf, cn = F16["cer_fresh"], F16["cer_nusaaksara_printed"]
    mean100 = lambda xs: 100 * float(np.mean(xs))   # noqa: E731
    show_rows(["model", "set segar Kajawen (tanpa spasi)", "NusaAksara cetak"],
              [["model resmi (fase9_ctrl)", f"{100 * cf['fase9_ctrl']:.2f}", f"{100 * cn['fase9_ctrl']:.2f}"],
               ["+ 1.000 langkah tanpa baris nyata (rata-rata 3 seed)", f"{mean100(cf['ftctrl']):.2f}", f"{mean100(cn['ftctrl']):.2f}"],
               ["+ 1.000 langkah dengan 1.199 baris nyata (rata-rata 3 seed)", f"{mean100(cf['ft']):.2f}", f"{mean100(cn['ft']):.2f}"]])
    show_rows(["selisih", "rata-rata [SK 95% halaman]"], [[k, eff(e)] for k, e in F16["effects"].items()])
    print(f"set segar: {F16['fresh']['lines']} baris, {F16['fresh']['pages']} halaman, {F16['fresh']['chars']} karakter")
    check("set segar: baris", 1758, F16["fresh"]["lines"], 0)
    check("set segar: model resmi", 8.59, 100 * cf["fase9_ctrl"])
    check("set segar: fine-tune, rata-rata", 5.68, mean100(cf["ft"]))
    check("set segar: kontrol, rata-rata", 8.64, mean100(cf["ftctrl"]))
    check("set segar: ft - ftctrl", -2.97, 100 * F16["effects"]["ft - ftctrl (segar)"]["mean_diff"])
    check("set segar: ftctrl - resmi", 0.05, 100 * F16["effects"]["ftctrl - fase9_ctrl (segar)"]["mean_diff"])
    check("terbitan B: ft - ftctrl", -2.45, 100 * F16["effects"]["ft - ftctrl, terbitan B (tidak terlihat)"]["mean_diff"])
    check("terbitan A: ft - ftctrl", -3.22, 100 * F16["effects"]["ft - ftctrl, terbitan A (terlihat saat fine-tune)"]["mean_diff"])
    check("NusaAksara cetak: fine-tune, rata-rata", 10.89, mean100(cn["ft"]))
    check("NusaAksara cetak: kontrol, rata-rata", 12.50, mean100(cn["ftctrl"]))
    check("NusaAksara cetak: ft - ftctrl", -1.61, 100 * F16["effects"]["ft - ftctrl (NusaAksara cetak)"]["mean_diff"])
else:
    print("out/rep_seeds/summary_fase16.json tidak ada: jalankan scripts/fase16.py")
PAGE_PATH = RS / "summary_fase16_page.json"   # fase 18: set segar dinilai TANPA penyelaras (semua potongan tiap halaman lawan transkripsi halaman)
if PAGE_PATH.exists():
    PG = load_json(PAGE_PATH)
    pe = PG["effects"]["ft - ftctrl"]["issues"]
    show_rows(["CER halaman tanpa penyelaras, set segar", "nilai"],
              [["halaman / terbitan / potongan", f"{PG['pages']} / {PG['issues']} / {PG['crops']}"],
               ["model resmi [SK 95% terbitan]", f"{100 * PG['official']['cer']:.2f} [{100 * PG['official']['ci95_issues'][0]:.2f}; {100 * PG['official']['ci95_issues'][1]:.2f}]"],
               ["fine-tune, tiap seed", " / ".join(f"{100 * v:.2f}" for v in PG["cer"]["ft"])],
               ["kontrol, tiap seed", " / ".join(f"{100 * v:.2f}" for v in PG["cer"]["ftctrl"])],
               ["ft - ftctrl [SK 95% terbitan]", f"{100 * pe['mean_diff']:+.2f} [{100 * pe['ci95'][0]:+.2f}; {100 * pe['ci95'][1]:+.2f}], terbukti: {'ya' if pe['established'] else 'tidak'}"]])
    check("set segar, halaman: potongan", 2639, PG["crops"], 0)
    check("set segar, halaman: model resmi", 19.48, 100 * PG["official"]["cer"])
    check("set segar, halaman: ft - ftctrl", -3.23, 100 * pe["mean_diff"])
    check("set segar, halaman: ftctrl - resmi", 0.07, 100 * PG["effects"]["ftctrl - fase9_ctrl"]["issues"]["mean_diff"])
    assert pe["established"], "selisih fine-tune tingkat halaman tidak lagi terbukti"
else:
    print("out/rep_seeds/summary_fase16_page.json tidak ada: jalankan scripts/fase16.py page-read lalu page")
if HOLM_PATH.exists():
    HOLM = load_json(HOLM_PATH)["effects"]
    show_rows(["lengan | set", "selisih", "p permutasi", "p Holm per set (m=7)", "p Holm gabungan (m=14)", "terbukti (Holm)"],
              [[k, f"{100 * e['mean_diff']:+.2f}", f"{e['p_perm']:.4f}", f"{e['p_holm_set']:.4f}", f"{e['p_holm_joint']:.4f}", "ya" if e["established_holm"] else "tidak"] for k, e in HOLM.items()])
    check("Holm gabungan: jarak suku kata di Kajawen", 0.070, HOLM["notrack|kajawen"]["p_holm_joint"], 3)
    check("Holm gabungan: urutan logis di Kajawen", 0.053, HOLM["logical|kajawen"]["p_holm_joint"], 3)
    assert all(e["established"] == e["established_holm"] for e in HOLM.values()), "Holm per set mengubah status sebuah efek"
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 19d. Audit oleh pembaca aksara: label Kajawen dan pemilahan halaman (fase 17)

Syarat 3 review simulasi Q1. Lembar isian dibuat `python notebooks/nb_audit.py build` (sampel acak berlapis 298 baris Kajawen; 92 halaman NusaAksara ber-ID acak tanpa pemilahan kami), diisi seorang pembaca aksara Jawa, lalu dibaca `python notebooks/nb_audit.py read BERKAS`. Aturan analisisnya ditulis di CLAUDE.md sebelum ada jawaban. Yang ikut git hanya angka ringkas `out/audit/summary.json` dan putusan per baris Kajawen di `kajawen-lines/data/audit_labels.tsv`: berkas isiannya memuat potongan NusaAksara.
''')

C(r'''
AUDIT_PATH = REPO / "out" / "audit" / "summary.json"
if AUDIT_PATH.exists():
    AU = load_json(AUDIT_PATH)["checkers"][0]
    lab, pg = AU["labels"], AU["pages"]
    span = lambda x: f"[{100 * x[0]:.2f}; {100 * x[1]:.2f}]" if x else ""   # noqa: E731
    show_rows(["set", "baris", "sesuai", "tidak", "ragu", "baris berlabel salah, % [SK 95% halaman]", "bila ragu dihitung salah, %"],
              [[k, v["lines"], v["yes"], v["no"], v["unsure"], f"{100 * v['line_error_rate']:.2f} {span(v['line_error_rate_ci95_pages'])}",
                f"{100 * v['line_error_rate_unsure_as_wrong']:.2f}"] for k, v in lab.items()])
    print("jenis masalah baris yang tidak sesuai:", lab["all"]["problems"])
    print(f"label lama terhadap label pembetulan: {100 * lab['all']['label_cer']:.2f}% karakter pada {lab['all']['label_cer_lines']} baris yang diputuskan")
    print(f"model resmi pada {lab['segar']['model_cer_lines']} baris segar yang diputuskan: {100 * lab['segar']['model_cer_old_labels']:.2f}% (label lama), "
          f"{100 * lab['segar']['model_cer_fixed_labels']:.2f}% (label pembetulan)")
    ag, pc = pg["against_current"], pg["printed_cer"]
    print(f"halaman: {pg['decided']} dari {pg['pages']} diputuskan ({pg['printed']} cetak, {pg['handwritten']} tulisan tangan), "
          f"sama dengan pemilahan kami pada {ag['agree']} (kappa {ag['kappa']:.2f}); ragu {len(pg['unsure'])}")
    print(f"CER cetak: {100 * pc['current']['script']:.2f}% -> tanpa halaman ragu yang kami hitung cetak {100 * pc['unsure_removed_from_print']['script']:.2f}%, "
          f"dengan halaman ragu yang kami hitung tulisan tangan {100 * pc['unsure_added_to_print']['script']:.2f}%")
    check("audit: baris sampel", 298, lab["all"]["lines"], 0)
    check("audit: label sesuai", 285, lab["all"]["yes"], 0)
    check("audit: baris berlabel salah", 1.34, 100 * lab["all"]["line_error_rate"])
    check("audit: bila ragu dihitung salah", 4.36, 100 * lab["all"]["line_error_rate_unsure_as_wrong"])
    check("audit: label lama terhadap pembetulan", 0.11, 100 * lab["all"]["label_cer"])
    check("audit: model resmi, label lama", 7.67, 100 * lab["segar"]["model_cer_old_labels"])
    check("audit: model resmi, label pembetulan", 7.55, 100 * lab["segar"]["model_cer_fixed_labels"])
    check("audit: halaman yang diputuskan", 89, pg["decided"], 0)
    check("audit: halaman sama dengan pemilahan kami", 89, ag["agree"], 0)
    check("audit: CER cetak tanpa halaman ragu", 12.08, 100 * pc["unsure_removed_from_print"]["script"])
    check("audit: CER cetak dengan dua halaman contoh", 12.64, 100 * pc["unsure_added_to_print"]["script"])
else:
    print("out/audit/summary.json tidak ada: jalankan notebooks/nb_audit.py read pada berkas yang sudah diisi")
''')

M(r'''
## 19e. Subset emas Kajawen: baris yang diundi sebelum saringan penyelaras (fase 18)

Baris uji Kajawen adalah baris yang bisa dilabeli penyelaras, jadi lebih mudah daripada sisanya. Untuk mengukurnya, 132 potongan diundi acak dari semua 2.639 potongan halaman set segar SEBELUM saringan apa pun (`python notebooks/nb_gold.py build`, seed 2; aturan analisis di CLAUDE.md ditulis sebelum ada label). Pembaca aksara Jawa kedua melihat tiap potongan dengan label penyelaras sebagai draf, tanpa status saringan, lalu menerima draf atau menulis labelnya. `python notebooks/nb_gold.py read BERKAS` menghitung CER model resmi pada baris emas; yang ikut git hanya ringkasan `out/audit/gold_summary.json` dan putusan per potongan di `kajawen-lines/data/fresh/gold_subset.tsv`.
''')

C(r'''
GOLD_PATH = REPO / "out" / "audit" / "gold_summary.json"
if GOLD_PATH.exists():
    GD = load_json(GOLD_PATH)
    span = lambda x: f"[{100 * x[0]:.2f}; {100 * x[1]:.2f}]" if x else ""   # noqa: E731
    show_rows(["kelompok", "potongan", "baris emas", "karakter", "CER model resmi tanpa spasi, % [SK 95% halaman]", "CER draf penyelaras, %", "draf persis, %"],
              [[name, v["crops"], v["gold_lines"], v["gold_chars"], f"{100 * v['model_cer']:.2f} {span(v['model_cer_ci95_pages'])}",
                f"{100 * v['draft_cer']:.2f}", f"{100 * v['draft_exact']:.1f}"]
               for name, v in (("semua", GD["all"]), ("lolos saringan", GD["kept"]), ("ditolak saringan", GD["rejected"]))])
    print("jenis potongan:", GD["all"]["kinds"])
    print(f"baris teks tanpa label akhir: {GD['all']['text_lines_without_label']} (semuanya ditolak saringan: {GD['rejected']['text_lines_without_label']})")
    ov = GD.get("overlap_with_label_audit", {})
    print(f"baris yang juga dinilai pembaca audit label (bagian 19d): {ov.get('lines', 0)}, keputusan sama pada {ov.get('agree', 0)}")
    check("subset emas: potongan", 132, GD["all"]["crops"], 0)
    check("subset emas: baris emas", 122, GD["all"]["gold_lines"], 0)
    check("subset emas: baris teks tanpa label", 5, GD["all"]["text_lines_without_label"], 0)
    check("subset emas: model resmi, semua", 9.49, 100 * GD["all"]["model_cer"])
    check("subset emas: model resmi, lolos saringan", 7.98, 100 * GD["kept"]["model_cer"])
    check("subset emas: model resmi, ditolak saringan", 13.54, 100 * GD["rejected"]["model_cer"])
    check("subset emas: draf persis, lolos saringan", 96.6, 100 * GD["kept"]["draft_exact"], 1)
    check("subset emas: draf persis, ditolak saringan", 64.7, 100 * GD["rejected"]["draft_exact"], 1)
    check("subset emas: baris bersama dengan audit label", 11, ov.get("lines", 0), 0)
    check("subset emas: keputusan dua pembaca sama", 11, ov.get("agree", 0), 0)
else:
    print("out/audit/gold_summary.json tidak ada: jalankan notebooks/nb_gold.py read pada berkas yang sudah diisi")
''')

M(r'''
## 19f. Review round 2: tiga model pada subset emas, kebocoran teks, audit berbobot, manifes potongan (fase 19)

Analisis untuk laporan penelaah putaran kedua. Semuanya dihitung `python scripts/fase19.py all` dari berkas rilis saja (`kajawen-lines/data`, `kajawen-lines/predictions`), tanpa pembacaan model baru; aturannya ditulis di CLAUDE.md sebelum ada angka. Sel ini menghitung ulang taksiran titiknya dari berkas rilis, mencocokkannya dengan ringkasan `out/rep_seeds/summary_fase19.json` (selang kepercayaan dari 10.000 resampel ada di ringkasan itu), lalu mencocokkan ringkasan dengan angka paper. Bacaan model untuk subset emas dibuat sebelum label emasnya ada. Transkripsi buta ganda (90 potongan, `notebooks/nb_blind.py`) baru berupa lembar isian: belum ada angkanya. Yang ada hanya analisis sementara di luar rancangan itu (`python notebooks/nb_blind.py draft`): sampel yang sama dinilai dengan draf penyelaras sebagai label pengganti, bukan dengan transkripsi pembaca.
''')

C(r'''
FASE19_PATH = RS / "summary_fase19.json"
if FASE19_PATH.exists():
    if str(REPO / "scripts") not in sys.path:
        sys.path.append(str(REPO / "scripts"))
    import fase19 as f19
    import nb_blind

    F19 = load_json(FASE19_PATH)
    first_check = len(CHECKS)
    m3 = lambda xs: 100 * float(np.mean(xs))   # noqa: E731
    seeds3 = lambda xs: " / ".join(f"{100 * x:.2f}" for x in xs)   # noqa: E731
    ci = lambda x: f"[{100 * x[0]:+.2f}; {100 * x[1]:+.2f}]" if x else ""   # noqa: E731
    ID = {"all": "semua", "kept": "lolos saringan", "rejected": "ditolak saringan", "fresh": "segar", "development": "pengembangan",
          "both": "keduanya", "dev": "pengembangan"}

    # Hitung ulang dari berkas rilis: taksiran titik tidak bergantung pada jumlah resampel bootstrap.
    again = {"gold": f19.analyze_gold(resamples=200), "leak": f19.analyze_leak(resamples=200), "audit": f19.analyze_audit(resamples=200)}
    for part, block in (("gold", F19["gold"]["cer"]), ("leak", F19["leak"]["cer"])):
        for group, v in block.items():
            for model in ("fase9_ctrl", "ft", "ftctrl"):
                if model in v:
                    assert np.allclose(again[part]["cer"][group][model], v[model]), (part, group, model)
    for name, v in F19["audit"].items():
        if isinstance(v, dict):
            assert abs(again["audit"][name]["weighted_share"] - v["weighted_share"]) < 1e-12, name
    print("taksiran titik dari berkas rilis sama dengan summary_fase19.json (subset emas, kebocoran teks, audit berbobot)")

    G = F19["gold"]
    print(f"\n(a) Subset emas: {G['gold_lines']} baris berlabel dari {G['text_lines']} baris teks ({G['crops']} potongan); "
          f"sumber label {G['label_source']}; baris teks tanpa label {G['text_lines_without_label']}")
    show_rows(["kelompok", "baris", "halaman", "karakter", "model resmi, %", "fine-tune (seed 1 / 2 / 3), %", "kontrol (seed 1 / 2 / 3), %"],
              [[ID[k], v["lines"], v["pages"], v["chars"], f"{100 * v['fase9_ctrl']:.2f}", f"{seeds3(v['ft'])} (rata-rata {m3(v['ft']):.2f})",
                f"{seeds3(v['ftctrl'])} (rata-rata {m3(v['ftctrl']):.2f})"] for k, v in G["cer"].items()])
    show_rows(["selisih (CER tanpa spasi, poin)", "rata-rata", "SK 95% halaman", "SK 95% terbitan", "SK 95% hierarkis", "p permutasi", "terbukti"],
              [[k, f"{100 * e['mean_diff']:+.2f}", ci(e["ci95_pages"]), ci(e.get("ci95_issues")), ci(e.get("ci95_hier")),
                f"{e['p_perm']:.4f}" if "p_perm" in e else "", "ya" if e["established"] else "tidak"] for k, e in G["effects"].items()])

    L = F19["leak"]
    lp = L["pages"]
    print(f"\n(c) Kebocoran teks: halaman segar yang juga halaman pengembangan {lp['fresh_also_in_dev']}; "
          f"halaman segar bersebelahan dengan halaman fine-tune {lp['fresh_adjacent_to_ft_train']} (dengan halaman validasi {lp['fresh_adjacent_to_ft_val']}); "
          f"baris segar yang ditandai {L['lines_flagged']}")
    show_rows(["teks", "baris", "label sama persis", f"{L['ngram']}-gram", "ada di teks pembanding", "porsi, %"],
              [[k, v["lines"], v["identical_lines"], v["ngrams"], v["ngrams_found"], f"{100 * v['share']:.2f}"]
               for k, v in (("baris segar di baris fine-tune", L["fresh_in_ft_train"]), ("baris segar di baris validasi", L["fresh_in_ft_val"]),
                            ("baris validasi di baris fine-tune", L["ft_val_in_ft_train"]))])
    show_rows(["fine-tune - kontrol", "baris", "rata-rata", "SK 95% halaman", "terbukti"],
              [[k, e["lines"], f"{100 * e['mean_diff']:+.2f}", ci(e["ci95_pages"]), "ya" if e["established"] else "tidak"] for k, e in L["effects"].items()])

    A = F19["audit"]
    print("\n(d) Label yang tidak sesuai citra, dibobot ke jumlah baris tiap halaman")
    show_rows(["set", "halaman", "baris dinilai", "baris berlabel", "porsi sampel, %", "berbobot, % [SK 95% halaman]", "bila ragu dihitung salah, % [SK 95% halaman]"],
              [[ID[k], v["pages"], v["judged"], v["kept_lines"], f"{100 * v['sample_share']:.2f}",
                f"{100 * v['weighted_share']:.2f} [{100 * v['weighted_ci95_pages'][0]:.2f}; {100 * v['weighted_ci95_pages'][1]:.2f}]",
                f"{100 * v['weighted_share_with_undecided']:.2f} [{100 * v['weighted_ci95_pages_with_undecided'][0]:.2f}; {100 * v['weighted_ci95_pages_with_undecided'][1]:.2f}]"]
               for k, v in A.items() if isinstance(v, dict)])

    print("\n(e) Satu status akhir per potongan (kajawen-lines/data/crop_manifest.tsv dan data/fresh/crop_manifest.tsv)")
    MAN = {which: f19.manifest_rows(which) for which in ("fresh", "dev")}
    roles = {which: {} for which in MAN}
    for which, rows_ in MAN.items():
        for r in rows_:
            roles[which][r["role"]] = roles[which].get(r["role"], 0) + 1
    show_rows(["set", "potongan", "peran", "jumlah"], [[ID[which], len(MAN[which]), role, n] for which in MAN for role, n in sorted(roles[which].items())])
    files = F19["manifest"]["fresh"]["prediction_files"]
    print(f"berkas bacaan set segar yang memuat tiap potongan tepat sekali: {sum(v['covers_every_crop_once'] for v in files.values())} dari {len(files)}")

    table = f19.evidence_table().strip().splitlines()
    paper_tex = (REPO / "docs" / "paper_v4" / "main.tex").read_text(encoding="utf-8")
    in_paper = sum(row in paper_tex for row in table)
    print(f"\n(f) Tabel bukti (kriteria tiga seed, p Holm, selang hierarkis): {in_paper} dari {len(table)} baris sama persis dengan main.tex")
    blind = nb_blind.sample()
    print(f"(b) Transkripsi buta ganda: {len(blind)} potongan ({sum(i['stratum'] == 'kept' for i in blind)} lolos saringan, "
          f"{sum(i['stratum'] == 'rejected' for i in blind)} ditolak), {len(nb_blind.seen_before())} potongan dikeluarkan karena pernah dilihat pembaca; belum diisi")
    D = load_json(RS / "summary_fase19_draft.json")
    d_now = nb_blind.draft_preview(blind, resamples=200, target=None)
    assert d_now["lines"] == D["lines"] and d_now["scored_by_stratum"] == D["scored_by_stratum"]
    assert all(abs(d_now["effects"][k]["mean_diff"] - D["effects"][k]["mean_diff"]) < 1e-12 for k in D["effects"])
    d_all, d_kept, d_rej = (D["effects"][f"ft - ftctrl ({k})"] for k in ("weighted, all strata", "kept", "rejected"))
    print(f"    Analisis SEMENTARA (label pengganti = draf penyelaras, BUKAN transkripsi pembaca): {D['lines']} dari {D['crops']} potongan berdraf "
          f"({D['scored_by_stratum']['kept']} lolos saringan, {D['scored_by_stratum']['rejected']} ditolak), {D['without_draft']} tanpa draf")
    show_rows(["kelompok (berbobot lapis)", "potongan", "resmi", "fine-tune (seed 1/2/3)", "kontrol (seed 1/2/3)", "fine-tune - kontrol", "SK 95% halaman", "SK hierarkis"],
              [[{"weighted, all strata": "semua, berbobot lapis"}.get(k, ID.get(k, k)), c["lines"], f"{100 * c['fase9_ctrl']:.2f}", seeds3(c["ft"]), seeds3(c["ftctrl"]),
                f"{100 * D['effects'][f'ft - ftctrl ({k})']['mean_diff']:+.2f}", ci(D["effects"][f"ft - ftctrl ({k})"]["ci95_pages"]),
                ci(D["effects"][f"ft - ftctrl ({k})"]["ci95_hier"])] for k, c in D["cer"].items()])
    print("    CER mutlak lapis ditolak tercemar draf yang salah: yang dibaca hanya selisih fine-tune - kontrol.")

    e_all, e_kept, e_rej = (G["effects"][f"ft - ftctrl ({k})"] for k in ("all", "kept", "rejected"))
    check("fase 19 emas: fine-tune, rata-rata", 6.26, m3(G["cer"]["all"]["ft"]))
    check("fase 19 emas: kontrol, rata-rata", 9.88, m3(G["cer"]["all"]["ftctrl"]))
    check("fase 19 emas: fine-tune - kontrol", -3.62, 100 * e_all["mean_diff"])
    check("fase 19 emas: SK halaman, bawah", -4.60, 100 * e_all["ci95_pages"][0])
    check("fase 19 emas: SK halaman, atas", -2.73, 100 * e_all["ci95_pages"][1])
    check("fase 19 emas: SK terbitan, bawah", -4.35, 100 * e_all["ci95_issues"][0])
    check("fase 19 emas: SK terbitan, atas", -2.95, 100 * e_all["ci95_issues"][1])
    check("fase 19 emas: SK hierarkis, bawah", -4.67, 100 * e_all["ci95_hier"][0])
    check("fase 19 emas: SK hierarkis, atas", -2.68, 100 * e_all["ci95_hier"][1])
    check("fase 19 emas: lolos saringan, fine-tune - kontrol", -3.00, 100 * e_kept["mean_diff"])
    check("fase 19 emas: ditolak saringan, fine-tune - kontrol", -5.29, 100 * e_rej["mean_diff"])
    check("fase 19 emas: kontrol - resmi", 0.39, 100 * G["effects"]["ftctrl - fase9_ctrl (all)"]["mean_diff"])
    check("fase 19 emas: baris teks", 127, G["text_lines"], 0)
    check("fase 19 emas: draf yang diterima pembaca", 107, G["label_source"]["aligner label confirmed by the reader"], 0)
    check("fase 19 kebocoran: label sama persis", 0, L["fresh_in_ft_train"]["identical_lines"], 0)
    check("fase 19 kebocoran: 12-gram segar di fine-tune", 4.36, 100 * L["fresh_in_ft_train"]["share"])
    check("fase 19 kebocoran: 12-gram validasi di fine-tune", 4.38, 100 * L["ft_val_in_ft_train"]["share"])
    check("fase 19 kebocoran: halaman bersebelahan", 10, lp["fresh_adjacent_to_ft_train"], 0)
    check("fase 19 kebocoran: tanpa baris yang ditandai", -2.97, 100 * L["effects"]["ft - ftctrl (without flagged lines)"]["mean_diff"])
    check("fase 19 kebocoran: halaman tidak bersebelahan", -3.01, 100 * L["effects"]["ft - ftctrl (pages not adjacent to ft_train)"]["mean_diff"])
    check("fase 19 kebocoran: halaman bersebelahan, selisih", -2.85, 100 * L["effects"]["ft - ftctrl (pages adjacent to ft_train)"]["mean_diff"])
    check("fase 19 audit berbobot: set segar", 1.76, 100 * A["fresh"]["weighted_share"])
    check("fase 19 audit berbobot: kedua set", 0.86, 100 * A["both"]["weighted_share"])
    check("fase 19 audit berbobot: set segar, ragu dihitung salah", 5.97, 100 * A["fresh"]["weighted_share_with_undecided"])
    check("fase 19 audit berbobot: kedua set, ragu dihitung salah", 2.90, 100 * A["both"]["weighted_share_with_undecided"])
    check("fase 19 manifes: baris uji set segar", 1758, roles["fresh"]["test line (primary metric)"], 0)
    check("fase 19 manifes: hanya saringan CER penyelaras", 13, roles["fresh"]["sensitivity only (aligner CER filter)"], 0)
    check("fase 19 manifes: hanya skor halaman", 868, roles["fresh"]["page-level scoring only"], 0)
    check("fase 19 manifes: potongan set segar", 2639, len(MAN["fresh"]), 0)
    check("fase 19 tabel bukti: baris sama dengan paper", 7, in_paper, 0)
    check("fase 19 transkripsi buta: potongan sampel", 90, len(blind), 0)
    check("fase 19 label pengganti: potongan berdraf", 75, D["lines"], 0)
    check("fase 19 label pengganti: potongan ditolak berdraf", 45, D["scored_by_stratum"]["rejected"], 0)
    check("fase 19 label pengganti: fine-tune - kontrol", -3.56, 100 * d_all["mean_diff"])
    check("fase 19 label pengganti: SK halaman, bawah", -4.40, 100 * d_all["ci95_pages"][0])
    check("fase 19 label pengganti: SK halaman, atas", -2.59, 100 * d_all["ci95_pages"][1])
    check("fase 19 label pengganti: SK hierarkis, bawah", -4.50, 100 * d_all["ci95_hier"][0])
    check("fase 19 label pengganti: SK hierarkis, atas", -2.46, 100 * d_all["ci95_hier"][1])
    check("fase 19 label pengganti: lolos saringan", -3.38, 100 * d_kept["mean_diff"])
    check("fase 19 label pengganti: ditolak saringan", -4.05, 100 * d_rej["mean_diff"])
    check("fase 19 label pengganti: model resmi (angka mentah)", 13.55, 100 * D["cer"]["weighted, all strata"][f19.OFFICIAL])
    mine = CHECKS[first_check:]
    good = sum(abs(round(value, digits) - paper) < max(tol, 0.5 * 10 ** (-digits)) + 1e-9 for _, paper, value, digits, tol in mine)
    print(f"\n{good} dari {len(mine)} butir fase 19 cocok dengan paper (ikut daftar bagian 21)")
else:
    print("out/rep_seeds/summary_fase19.json tidak ada: jalankan python scripts/fase19.py all")
''')

M(r'''
## 19g. Fine-tune dengan tujuh terbitan yang ditahan (fase 20)

Pada fase 16 ke-22 terbitan *Kajawen* menyumbang baris latih (15 terbitan) atau baris pemilih checkpoint (7 terbitan), jadi set segar hanya menahan halaman. Fase 20 mengulang fine-tune dengan urutan acak terbitan yang sama: 8 terbitan pertama memberi baris latih, 7 berikutnya ditahan sepenuhnya, 7 terakhir tetap memilih checkpoint. Aturannya ditulis di CLAUDE.md sebelum ada angka. Tiga model `fth` dilatih di CPU oleh `scripts/run_fase20.sh` (±10 jam), lalu `python scripts/fase20.py analyze` menulis `out/rep_seeds/summary_fase20.json`. Sel ini hanya membaca ringkasan itu dan naskah paper, tanpa model dan tanpa pembacaan baru.
''')

C(r'''
FASE20_PATH = RS / "summary_fase20.json"
if FASE20_PATH.exists():
    if str(REPO / "scripts") not in sys.path:
        sys.path.append(str(REPO / "scripts"))
    import fase20_finish as ff20

    F20 = load_json(FASE20_PATH)
    first_check = len(CHECKS)
    m3 = lambda xs: 100 * float(np.mean(xs))   # noqa: E731
    seeds3 = lambda xs: " / ".join(f"{100 * x:.2f}" for x in xs)   # noqa: E731
    ci = lambda x: f"[{100 * x[0]:+.2f}; {100 * x[1]:+.2f}]" if x else ""   # noqa: E731
    GROUP = {"test": "terbitan ditahan", "train": "terbitan pemberi baris latih", "val": "terbitan pemilih checkpoint (B)"}

    H, SP = F20["held_out"], F20["split"]
    print(f"Pembagian terbitan (urutan acak fase 16, seed {SP['seed']}): " + ", ".join(f"{GROUP[k]} {len(v)}" for k, v in SP["issues"].items()))
    print(f"Baris latih nyata: {SP['lines']['ft_train_h']}; terbitan ditahan: {H['issues']} terbitan, {H['pages']} halaman segar, {H['lines']} baris, {H['chars']} karakter")
    show_rows(["baris segar dari", "model resmi, %", "fth (seed 1 / 2 / 3), %", "kontrol ftctrl (seed 1 / 2 / 3), %", "ft fase 16 (seed 1 / 2 / 3), %"],
              [[GROUP[k], f"{100 * v['fase9_ctrl']:.2f}", f"{seeds3(v['fth'])} (rata-rata {m3(v['fth']):.2f})",
                f"{seeds3(v['ftctrl'])} (rata-rata {m3(v['ftctrl']):.2f})", f"{seeds3(v['ft'])} (rata-rata {m3(v['ft']):.2f})"] for k, v in F20["cer"].items()])
    show_rows(["selisih (CER tanpa spasi, poin)", "per seed", "rata-rata", "SK 95% halaman", "SK 95% hierarkis", "p permutasi", "terbukti"],
              [[k, " / ".join(f"{100 * d:+.2f}" for d in e["diff_per_seed"]), f"{100 * e['mean_diff']:+.2f}", ci(e["ci95_pages"]), ci(e.get("ci95_hier")),
                f"{e['p_perm']:.4f}" if "p_perm" in e else "", "ya" if e["established"] else "tidak"] for k, e in F20["effects"].items()])
    PG = F20["page_level"]
    pg_p, pg_i = PG["fth - ftctrl"]["pages"], PG["fth - ftctrl"]["issues"]
    print(f"\nCER halaman tanpa penyelaras, {PG['pages']} halaman terbitan ditahan ({PG['ref_chars']} karakter rujukan): resmi {100 * PG['cer']['fase9_ctrl']:.2f}; "
          f"fth {seeds3(PG['cer']['fth'])}; ftctrl {seeds3(PG['cer']['ftctrl'])}")
    print(f"fth - ftctrl {100 * pg_p['mean_diff']:+.2f}; SK halaman {ci(pg_p['ci95'])}; SK terbitan {ci(pg_i['ci95'])} ({pg_i['clusters']} terbitan, kasar)")
    print("Perangkat latih fth: " + ", ".join(f"{k} {v['device']}" for k, v in F20["training"].items()) + " (kontrol ftctrl dilatih di GPU pada fase 16)")

    main20 = F20["effects"]["fth - ftctrl, terbitan ditahan (utama)"]
    T20 = F20["cer"]["test"]
    paper_tex = (REPO / "docs" / "paper_v4" / "main.tex").read_text(encoding="utf-8")
    wording = ff20.texts(F20)
    in_paper = sum(wording[k] in paper_tex for k in ("paragraph", "limit", "concl"))
    print(f"\nKalimat paper yang disusun dari ringkasan ini (paragraf hasil, batasan, kesimpulan): {in_paper} dari 3 ada persis di main.tex")

    check("fase 20: baris latih nyata", 649, SP["lines"]["ft_train_h"], 0)
    check("fase 20: baris segar terbitan ditahan", 592, H["lines"], 0)
    check("fase 20: halaman segar terbitan ditahan", 13, H["pages"], 0)
    for i, paper_value in enumerate((4.13, 4.07, 4.21)):
        check(f"fase 20: fth seed {i + 1}", paper_value, 100 * T20["fth"][i])
    check("fase 20: fth, rata-rata", 4.14, m3(T20["fth"]))
    for i, paper_value in enumerate((6.62, 6.20, 6.44)):
        check(f"fase 20: kontrol seed {i + 1}", paper_value, 100 * T20["ftctrl"][i])
    check("fase 20: kontrol, rata-rata", 6.42, m3(T20["ftctrl"]))
    check("fase 20: fth - kontrol", -2.28, 100 * main20["mean_diff"])
    check("fase 20: SK halaman, bawah", -2.62, 100 * main20["ci95_pages"][0])
    check("fase 20: SK halaman, atas", -1.97, 100 * main20["ci95_pages"][1])
    check("fase 20: SK hierarkis, bawah", -2.67, 100 * main20["ci95_hier"][0])
    check("fase 20: SK hierarkis, atas", -1.92, 100 * main20["ci95_hier"][1])
    check("fase 20: p permutasi di bawah 0,001", 1, int(main20["p_perm"] < 0.001), 0)
    check("fase 20: ketiga selisih searah dan SK tidak memuat 0", 1, int(main20["established"]), 0)
    check("fase 20 halaman: halaman terbitan ditahan", 14, PG["pages"], 0)
    check("fase 20 halaman: fth - kontrol", -2.69, 100 * pg_p["mean_diff"])
    check("fase 20 halaman: SK halaman, bawah", -3.55, 100 * pg_p["ci95"][0])
    check("fase 20 halaman: SK halaman, atas", -2.04, 100 * pg_p["ci95"][1])
    check("fase 20: kalimat paper sama dengan ringkasan", 3, in_paper, 0)
    mine = CHECKS[first_check:]
    good = sum(abs(round(value, digits) - paper) < max(tol, 0.5 * 10 ** (-digits)) + 1e-9 for _, paper, value, digits, tol in mine)
    print(f"\n{good} dari {len(mine)} butir fase 20 cocok dengan paper (ikut daftar bagian 21)")
else:
    print("out/rep_seeds/summary_fase20.json tidak ada: jalankan scripts/run_fase20.sh (atau python scripts/fase20.py analyze)")
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 20. Gambar dan PDF paper

`scripts/fig_v4.py` membuat Gambar 1 sampai 4, `notebooks/nb_review.py fig5` membuat Gambar 5 (semuanya tanpa citra NusaAksara), lalu Tectonic membangun PDF bila ada di `.tools/`.
''')

C(r'''
from IPython.display import Image as IPImage

run([PY, "scripts/fig_v4.py"], tail=3)
run([PY, "notebooks/nb_review.py", "fig5"], tail=1)
display(IPImage(filename=str(REPO / "docs" / "paper_v4" / "fig3_examples.png"), width=900))
TECTONIC = REPO / ".tools" / "tectonic" / "tectonic"
if BUILD_PDF and TECTONIC.exists():
    run([TECTONIC, "--outdir", "docs/paper_v4", "docs/paper_v4/main.tex"], env={"XDG_CACHE_HOME": str(REPO / ".tools" / "cache")}, tail=2)
    print(sh(["pdfinfo", str(REPO / "docs" / "paper_v4" / "main.pdf")]).splitlines()[-4:])
else:
    print("PDF tidak dibangun (BUILD_PDF = False atau Tectonic tidak ada)")
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 21. Pencocokan angka paper

Tiap butir membandingkan angka yang tertulis di paper dengan angka yang dihitung ulang di notebook ini. Angka yang berasal dari berkas khusus laptop (baseline `base`, keluaran VLM dan Tesseract, ablasi rantai) tidak bisa dihitung di mesin ini dan dicantumkan terpisah.
''')

C(r'''
bad = 0
rows = []
for label, paper, value, digits, tol in CHECKS:
    ok = abs(round(value, digits) - paper) < max(tol, 0.5 * 10 ** (-digits)) + 1e-9
    bad += not ok
    rows.append([label, f"{paper:.{digits}f}", f"{value:.{digits}f}", "cocok" if ok else "BEDA"])
show_rows(["butir", "paper", "dihitung di sini", "status"], rows)
print(f"{len(CHECKS) - bad} dari {len(CHECKS)} butir cocok")
RESULTS["pencocokan angka paper"] = (f"{len(CHECKS) - bad}/{len(CHECKS)} cocok", "bagian 21")
print("\nTidak bisa dihitung di mesin ini (berkas hanya ada di laptop): baseline paper 82,18% / 61,48% dan uji permutasinya, "
      "Claude Opus 5.5, GPT-5.6 Sol, GPT-4o, Tesseract, ablasi rantai, Transformer + CTC.")
''')

# ----------------------------------------------------------------------------------------------------------------------
M(r'''
## 22. Ringkasan dan langkah berikutnya
''')

C(r'''
print(f"{'butir':32} {'hasil':16} catatan")
print("-" * 110)
for k, (v, note) in RESULTS.items():
    print(f"{k:32} {v:16} {note}")
print(f"\nmesin: {ENV_INFO['GPU'].split(';')[0]}; torch {torch.__version__}; Pillow {PIL.__version__} (HarfBuzz {feat('harfbuzz')})")
print(f"commit: {ENV_INFO['commit']}")
''')

M(r'''
**Yang perlu disalin dari laptop** supaya angka di sini bisa dibandingkan langsung dengan angka resmi (semua tidak ikut git):

| Berkas | Untuk | Catatan |
|---|---|---|
| `out/checkpoints/fase9_ctrl/last_snapshot.pt` | evaluasi model resmi | checkpoint membawa tokenizer-nya sendiri |
| `data/real/nusaaksara/` (labels.tsv + images/) | G3 | non-komersial, HANYA test, jangan di-commit |
| `fonts/extra/*.ttf, *.otf` (8 font) | meniru resep model resmi | tidak disebar; sumber di `fonts/extra/SOURCES.md` |
| `javatext.ttf` → `fonts/heldout/` | G1/G2 sesuai definisi | font Windows yang lisensinya melarang redistribusi: keputusan Anda |
| `data/charlm/o5_n300000_ds0.5_std0.5.pkl` | beam + LM resmi | atau bangun dengan `QUICK = False` |

Contoh dari laptop (PowerShell/Git Bash), dijalankan di root repo laptop: `scp -r out/checkpoints/fase9_ctrl data/real/nusaaksara fonts/extra s2_giga@<server>:/home/s2_giga/mahathir/trial/aksara-jawa-ocr/<folder yang sama>/`.

**Gerbang yang masih terbuka** (CLAUDE.md): pemeriksaan mata Fase 0 (bagian 2) dan 8 font tambahan; G3 < 8% belum tercapai (resmi 20,31%, cetak 12,34%). Menurut catatan proyek, langkah berikutnya butuh data cetak nyata untuk latihan (43 baris papan Commons menunggu verifikasi pembaca aksara), karena putaran perlakuan sintetis fase 9–11 tidak lagi menurunkan CER cetak.
''')

nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "mahathir-aksara-ocr", "display_name": "Aksara Jawa OCR – Mahathir (.venv-aksara, RTX 5090)",
                   "language": "python"},
    "language_info": {"name": "python", "version": "3.12.3", "mimetype": "text/x-python", "file_extension": ".py",
                      "codemirror_mode": {"name": "ipython", "version": 3}, "pygments_lexer": "ipython3",
                      "nbconvert_exporter": "python"},
    "title": "OCR Aksara Jawa Cetak — notebook lengkap paper",
})

TIMES = dict(arg.split("=", 1) for arg in sys.argv[2:])
text = nbformat.writes(nb)
for key in ("T_CORPUS", "T_OVERFIT", "T_EVAL", "T_LM", "T_TEST", "T_BASE"):
    text = text.replace(f"__{key}__", TIMES.get(key, "" if key == "T_BASE" else "menit"))
note = TIMES.get("RUN_NOTE", "")
assert '"' not in note and "\\" not in note, "RUN_NOTE tidak boleh memuat tanda kutip ganda atau garis miring terbalik"
assert text.count("__RUN_NOTE__") == 1
text = text.replace("__RUN_NOTE__", f"\\n> {note}\\n" if note else "")
if "KERNEL_GPU" in TIMES:   # KERNEL_GPU=False: kernel di CPU, subproses di GPU
    assert text.count("KERNEL_GPU = True  ") == 1
    text = text.replace("KERNEL_GPU = True  ", f"KERNEL_GPU = {TIMES['KERNEL_GPU']}  ".ljust(19), 1)
if "GPU" in TIMES:   # GPU=None: eksekusi tanpa GPU
    assert text.count("GPU = 0  ") == 1
    text = text.replace("GPU = 0  ", f"GPU = {TIMES['GPU']}  ".ljust(9), 1)
assert "__T_" not in text, "placeholder waktu tersisa"
nb = nbformat.reads(text, as_version=4)
nbformat.validate(nb)
nbformat.write(nb, sys.argv[1])
print(f"{sys.argv[1]}: {len(nb.cells)} sel ({sum(c.cell_type == 'code' for c in nb.cells)} kode)")
