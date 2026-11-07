"""Fase 12: replikasi 3 seed di server Linux (aturan di CLAUDE.md, ditetapkan sebelum ada angka).

  python scripts/rep_seeds.py run [--smoke]   # rep_base, lalu 5 lengan x 3 seed (2 paralel); prediksi 745 baris nyata
  python scripts/rep_seeds.py analyze         # selisih lengan - full per seed, SK bootstrap halaman -> out/rep_seeds/
  python scripts/rep_seeds.py attn            # prediksi attn_full_s1..3, selisih attn_full - rep_full -> summary_attn.*

Training lama: jalankan terlepas dari sesi, mis. `setsid nohup python scripts/rep_seeds.py run > out/rep_seeds.log 2>&1 &`.
Run yang sudah selesai dilewati, run yang terputus dilanjutkan (`--resume`), prediksi yang sudah ada tidak diulang.
"""

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "scripts"))

CKPT = ROOT / "out" / "checkpoints"
OUT = ROOT / "out" / "rep_seeds"
LABELS = ROOT / "data" / "real" / "nusaaksara" / "labels.tsv"
SEEDS = (1, 2, 3)
WORKERS = 6
PARALLEL = 2
BASE = ["--train-lines", "50000", "--steps", "3000", "--target-cer", "0.005", "--eval-every", "250", "--seed", "0"]
FULL = ["--train-lines", "100000", "--augment", "fase5", "--drop-space-prob", "0.5", "--track-prob", "0.5",
        "--track-max", "0.3", "--standard-prob", "0.5", "--font-fixes", "--extra-fonts", "fonts/extra", "--lr", "5e-4",
        "--steps", "3000", "--eval-every", "1000"]


def with_arg(args: list[str], flag: str, value: str) -> list[str]:
    out = list(args)
    out[out.index(flag) + 1] = value
    return out


def drop_arg(args: list[str], flag: str) -> list[str]:
    out = list(args)
    i = out.index(flag)
    del out[i:i + 2]
    return out


ARMS = {
    "full": FULL,
    "nofonts": drop_arg(FULL, "--extra-fonts"),
    "notrack": with_arg(FULL, "--track-prob", "0"),
    "nostd": with_arg(FULL, "--standard-prob", "0"),
    "noscan": with_arg(FULL, "--augment", "train"),
}
LOCK = threading.Lock()


def say(msg: str) -> None:
    with LOCK:
        print(time.strftime("%H:%M:%S"), msg, flush=True)


def finished(name: str) -> bool:
    log = CKPT / name / "log.jsonl"
    return log.exists() and any('"event": "end"' in line for line in log.read_text(encoding="utf-8").splitlines())


def train(name: str, args: list[str], init: str | None, seed: int | None) -> None:
    if finished(name):
        say(f"{name}: sudah selesai, dilewati")
        return
    cmd = [sys.executable, "-m", "src.train", "--run", name, *args, "--workers", str(WORKERS)]
    if init:
        cmd += ["--init", init]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    if (CKPT / name / "last.pt").exists():
        cmd.append("--resume")
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    say(f"{name}: mulai")
    with open(OUT / "logs" / f"{name}.out", "a", encoding="utf-8") as out:
        out.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        out.flush()
        code = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                              env={**os.environ, "NVIDIA_TF32_OVERRIDE": "0", "PYTHONUNBUFFERED": "1"}).returncode
    if code:
        raise RuntimeError(f"{name}: training gagal (exit {code}), lihat {OUT / 'logs' / (name + '.out')}")
    say(f"{name}: selesai")


def load_reader(path, device: str = "cpu"):
    """Checkpoint CRNN atau attention -> fungsi citra -> teks (praproses `src.infer.predict`, tanpa margin)."""
    import torch

    config = torch.load(path, map_location="cpu", weights_only=False)["model_config"]
    if config.get("arch") == "attn":
        from src.seq2seq import load_attn, predict_attn

        model, tok = load_attn(path, device)
        return lambda img: predict_attn(img, model, tok, device)
    from src.infer import load_checkpoint, predict

    model, tok = load_checkpoint(path, device)
    return lambda img: predict(img, model, tok, device)


def predict_run(name: str, limit: int = 0) -> None:
    """Prediksi greedy di CPU untuk semua baris nyata (satu pembacaan NusaAksara per checkpoint)."""
    out = OUT / "pred" / f"{name}.jsonl"
    if out.exists():
        return
    import torch
    from PIL import Image

    from eval_slant import kind
    from src.tokenizer import nfc

    torch.set_num_threads(4)
    read = load_reader(CKPT / name / "last.pt")
    with LABELS.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if limit:
        rows = rows[:limit]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            hyp = read(Image.open(LABELS.parent / row["image_path"]))
            f.write(json.dumps({"image": row["image_path"], "page": row["source_id"], "kind": kind(row["source_id"]),
                                "ref": nfc(row["text"]), "hyp": hyp}, ensure_ascii=False) + "\n")
    tmp.rename(out)
    say(f"{name}: prediksi {len(rows)} baris nyata tersimpan")


def run(smoke: bool) -> None:
    prefix = "smoke_rep" if smoke else "rep"
    base_args = with_arg(BASE, "--steps", "20") if smoke else BASE
    arm_args = {arm: with_arg(args, "--steps", "20") for arm, args in ARMS.items()} if smoke else ARMS
    if smoke:
        base_args = with_arg(with_arg(base_args, "--eval-every", "10"), "--train-lines", "2000")
        arm_args = {a: with_arg(with_arg(v, "--eval-every", "10"), "--train-lines", "2000") for a, v in arm_args.items()}
    seeds = (1,) if smoke else SEEDS
    base = f"{prefix}_base"
    train(base, base_args, None, None)
    init = str((CKPT / base / "best.pt").relative_to(ROOT))
    jobs = [(f"{prefix}_{arm}_s{seed}", arm_args[arm], seed) for seed in seeds for arm in ARMS]

    def job(spec):
        name, args, seed = spec
        train(name, args, init, seed)
        predict_run(name, limit=10 if smoke else 0)

    with ThreadPoolExecutor(PARALLEL) as pool:
        for _ in pool.map(job, jobs):
            pass
    say("semua run dan prediksi selesai")


def load_pred(name: str, folder: Path | None = None, no_space: bool = False) -> list[dict]:
    from rapidfuzz.distance import Levenshtein

    path = (folder or OUT / "pred") / f"{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for r in rows:
        hyp = r["hyp"].replace(" ", "") if no_space else r["hyp"]
        r["edits"] = Levenshtein.distance(r["ref"], hyp)
        r["norm"] = max(len(r["ref"]), len(hyp))
    return rows


def cer(rows: list[dict]) -> float:
    return sum(r["edits"] for r in rows) / max(1, sum(len(r["ref"]) for r in rows))


def ned(rows: list[dict]) -> float:
    return sum(r["edits"] for r in rows) / max(1, sum(r["norm"] for r in rows))


def paired(a: dict, b: dict, seeds, resamples: int = 10_000) -> dict:
    """Selisih CER a - b per seed (baris dan halaman sama), SK 95% bootstrap halaman atas rata-rata selisih antar-seed.

    `a`, `b`: seed -> daftar baris (sudah disaring). "Terbukti" hanya bila semua selisih bertanda sama DAN SK tidak memuat 0.
    """
    import statistics

    pages = sorted({r["page"] for r in a[seeds[0]]})
    by_page = {}
    for tag, runs in (("a", a), ("b", b)):
        for s in seeds:
            by_page[tag, s] = {p: [0, 0] for p in pages}
            for r in runs[s]:
                by_page[tag, s][r["page"]][0] += r["edits"]
                by_page[tag, s][r["page"]][1] += len(r["ref"])
    rng = random.Random(0)
    boots = []
    for _ in range(resamples):
        d = rng.choices(pages, k=len(pages))
        diffs = []
        for s in seeds:
            cer_a = sum(by_page["a", s][p][0] for p in d) / sum(by_page["a", s][p][1] for p in d)
            cer_b = sum(by_page["b", s][p][0] for p in d) / sum(by_page["b", s][p][1] for p in d)
            diffs.append(cer_a - cer_b)
        boots.append(statistics.mean(diffs))
    boots.sort()
    ci = (boots[int(0.025 * resamples)], boots[int(0.975 * resamples) - 1])
    diffs = [cer(a[s]) - cer(b[s]) for s in seeds]
    same_sign = all(x > 0 for x in diffs) or all(x < 0 for x in diffs)
    return {"diff_per_seed": diffs, "mean_diff": statistics.mean(diffs), "ci95_pages": ci,
            "established": same_sign and (ci[0] > 0 or ci[1] < 0), "pages": len(pages), "resamples": resamples}


def fmt_effect(name: str, f: dict) -> str:
    return (f"| {name} | {' / '.join(f'{100 * x:+.2f}' for x in f['diff_per_seed'])} | {100 * f['mean_diff']:+.2f} | "
            f"[{100 * f['ci95_pages'][0]:+.2f}, {100 * f['ci95_pages'][1]:+.2f}] | {'ya' if f['established'] else 'tidak'} |")


KINDS = {"cetak": lambda r: r["kind"] == "cetak", "tulisan tangan": lambda r: r["kind"] == "tulisan tangan",
         "semua": lambda r: True}


def analyze(prefix: str = "rep", resamples: int = 10_000) -> dict:
    import statistics

    preds = {(arm, s): load_pred(f"{prefix}_{arm}_s{s}") for arm in ARMS for s in SEEDS}
    table = {arm: {k: [cer([r for r in preds[(arm, s)] if f(r)]) for s in SEEDS] for k, f in KINDS.items()} for arm in ARMS}
    printed = {key: [r for r in rows if r["kind"] == "cetak"] for key, rows in preds.items()}
    factors = {arm: paired({s: printed[(arm, s)] for s in SEEDS}, {s: printed[("full", s)] for s in SEEDS}, SEEDS, resamples)
               for arm in ARMS if arm != "full"}
    full = table["full"]["cetak"]
    summary = {"seeds": list(SEEDS), "cer": table, "factors": factors,
               "full_printed_sd": statistics.stdev(full), "full_printed_range": [min(full), max(full)],
               "nusaaksara_reads": len(preds), "resamples": resamples}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = ["| lengan | cetak (s1/s2/s3) | tulisan tangan | semua |", "|---|---|---|---|"]
    for arm in ARMS:
        fmt = lambda xs: " / ".join(f"{100 * x:.2f}" for x in xs)
        lines.append(f"| {arm} | {fmt(table[arm]['cetak'])} | {fmt(table[arm]['tulisan tangan'])} | {fmt(table[arm]['semua'])} |")
    lines += ["", "| faktor dibuang | selisih cetak per seed (poin) | rata-rata | SK 95% halaman | terbukti |", "|---|---|---|---|---|"]
    lines += [fmt_effect(arm, f) for arm, f in factors.items()]
    lines += ["", f"SD CER cetak lengan full antar-seed: {100 * summary['full_printed_sd']:.2f} poin "
                  f"(rentang {100 * min(full):.2f}-{100 * max(full):.2f}%)."]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return summary


def analyze_attn(resamples: int = 10_000) -> dict:
    """Pembanding keluarga lain: attn_full_s{1,2,3} - rep_full_s{1,2,3} pada 308 baris cetak (aturan di CLAUDE.md)."""
    for s in SEEDS:
        predict_run(f"attn_full_s{s}")
    attn = {s: load_pred(f"attn_full_s{s}") for s in SEEDS}
    crnn = {s: load_pred(f"rep_full_s{s}") for s in SEEDS}
    table = {name: {k: [cer([r for r in runs[s] if f(r)]) for s in SEEDS] for k, f in KINDS.items()}
             for name, runs in (("attn_full", attn), ("rep_full", crnn))}
    ned_printed = {name: [ned([r for r in runs[s] if r["kind"] == "cetak"]) for s in SEEDS]
                   for name, runs in (("attn_full", attn), ("rep_full", crnn))}
    pick = lambda runs: {s: [r for r in runs[s] if r["kind"] == "cetak"] for s in SEEDS}
    effect = paired(pick(attn), pick(crnn), SEEDS, resamples)
    summary = {"seeds": list(SEEDS), "cer": table, "ned_printed": ned_printed, "attn_minus_crnn_printed": effect}
    (OUT / "summary_attn.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    fmt = lambda xs: " / ".join(f"{100 * x:.2f}" for x in xs)
    lines = ["| model | cetak (s1/s2/s3) | NED cetak | tulisan tangan | semua |", "|---|---|---|---|---|"]
    for name in table:
        lines.append(f"| {name} | {fmt(table[name]['cetak'])} | {fmt(ned_printed[name])} | {fmt(table[name]['tulisan tangan'])} "
                     f"| {fmt(table[name]['semua'])} |")
    lines += ["", "| selisih | per seed (poin) | rata-rata | SK 95% halaman | berbeda nyata |", "|---|---|---|---|---|",
              fmt_effect("attn_full - rep_full (cetak)", effect)]
    (OUT / "summary_attn.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "analyze", "attn"])
    p.add_argument("--smoke", action="store_true", help="uji jalur: 20 langkah, 1 seed, 10 baris nyata")
    a = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    {"run": lambda: run(a.smoke), "analyze": analyze, "attn": analyze_attn}[a.command]()


if __name__ == "__main__":
    main()
