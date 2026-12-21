"""Waktu baca per baris pada CPU yang menganggur (menjawab catatan review: 0,22 dtk dulu diukur saat ada latihan lain berjalan).

  python notebooks/nb_timing.py      # -> out/review/timing.json

Yang diukur per baris cetak NusaAksara (308 potongan; label tidak disentuh, tidak ada skor yang dihitung): pengenalan
(`src.infer.predict`: praproses, model, dekode greedy, urutan logis) lalu alih aksara (`nb_helpers.to_latin`). Citra sudah ada di
memori; 20 baris pemanasan dibuang; tiga lintasan, tiap baris diwakili median tiga waktunya. Alih aksara adalah tahap di luar OCR,
jadi skrip ini ada di `notebooks/`.
"""

import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

import nb_helpers as nb  # noqa: E402
from eval_slant import HANDWRITTEN_PAGES  # noqa: E402
from src.infer import load_checkpoint, predict  # noqa: E402

THREADS, WARMUP, PASSES = 4, 20, 3
REAL = ROOT / "data" / "real" / "nusaaksara"
CKPT = ROOT / "weights" / "aksara-jawa-ocr-fase9_ctrl.pt"


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def main() -> None:
    torch.set_num_threads(THREADS)
    load_before = os.getloadavg()[0]
    model, tok = load_checkpoint(CKPT, "cpu")
    rows = [line.split("\t") for line in (REAL / "labels.tsv").read_text(encoding="utf-8").splitlines()[1:]]
    head = (REAL / "labels.tsv").read_text(encoding="utf-8").splitlines()[0].split("\t")
    path_col, page_col = head.index("image_path"), head.index("source_id")
    printed = [r[path_col] for r in rows if int(r[page_col].rsplit("_", 1)[1]) not in HANDWRITTEN_PAGES]
    images = [Image.open(REAL / p).convert("L") for p in printed]
    for img in images:
        img.load()
    for img in images[:WARMUP]:
        nb.to_latin(predict(img, model, tok))
    rec, lat = [[] for _ in images], [[] for _ in images]
    chars = []
    for _ in range(PASSES):
        for i, img in enumerate(images):
            t0 = time.perf_counter()
            text = predict(img, model, tok)
            t1 = time.perf_counter()
            nb.to_latin(text)
            t2 = time.perf_counter()
            rec[i].append(t1 - t0)
            lat[i].append(t2 - t1)
            if len(chars) < len(images):
                chars.append(len(text))
    r = [statistics.median(x) for x in rec]
    t = [statistics.median(x) for x in lat]
    total = [a + b for a, b in zip(r, t)]
    widths = [round(img.width * 96 / img.height) for img in images]
    stat = lambda xs: {"median": statistics.median(xs), "p95": quantile(xs, 0.95), "mean": statistics.fmean(xs), "max": max(xs)}  # noqa: E731
    out = {"lines": len(images), "threads": THREADS, "warmup_lines": WARMUP, "passes": PASSES, "checkpoint": CKPT.name,
           "cpu": next((line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")), platform.processor()),
           "torch": torch.__version__, "load_average_before": load_before, "load_average_after": os.getloadavg()[0],
           "seconds": {"recognition": stat(r), "transliteration": stat(t), "total": stat(total)},
           "width_at_height_96": {"median": statistics.median(widths), "p95": quantile(widths, 0.95)},
           "output_characters": {"median": statistics.median(chars), "p95": quantile(chars, 0.95)}}
    (ROOT / "out" / "review").mkdir(parents=True, exist_ok=True)
    (ROOT / "out" / "review" / "timing.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
