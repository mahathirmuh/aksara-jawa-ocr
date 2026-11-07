"""Fase 12: set uji cetak segar Kajawen (aturan di CLAUDE.md, ditetapkan sebelum ada angka). Satu pembacaan per checkpoint.

Data: data/real/kajawen/labels_all.tsv (dibuat di luar repo oleh tooling penyelaras; kolom status: kept = set utama,
aligner_cer = hanya untuk analisis sensitivitas). Metrik utama: CER tanpa spasi (spasi keluaran dibuang), NED di sampingnya,
SK 95% bootstrap per halaman.

  python scripts/eval_kajawen.py predict RUN [RUN ...] [--device cuda]   # -> out/kajawen/pred/<RUN>.jsonl (tidak diulang)
  python scripts/eval_kajawen.py analyze                                  # -> out/kajawen/summary.{json,md}
"""

import argparse
import csv
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "scripts"))

from rep_seeds import ARMS, SEEDS, cer, fmt_effect, load_pred, load_reader, ned, paired  # noqa: E402

DATA = ROOT / "data" / "real" / "kajawen"
OUT = ROOT / "out" / "kajawen"
CKPT = ROOT / "out" / "checkpoints"
OFFICIAL = "fase9_ctrl"
NOT_EVALUATED = {"align_s4"}     # penyelaras label: tidak pernah dievaluasi pada set ini


def checkpoint(run: str) -> Path:
    for name in ("last.pt", "last_snapshot.pt"):
        if (CKPT / run / name).exists():
            return CKPT / run / name
    raise FileNotFoundError(f"checkpoint {run} tidak ada")


def predict(runs: list[str], device: str) -> None:
    import torch
    from PIL import Image

    from src.tokenizer import nfc

    if device == "cuda":
        os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    with (DATA / "labels_all.tsv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    (OUT / "pred").mkdir(parents=True, exist_ok=True)
    for run in runs:
        if run in NOT_EVALUATED:
            raise SystemExit(f"{run} adalah penyelaras label; tidak dievaluasi")
        out = OUT / "pred" / f"{run}.jsonl"
        if out.exists():
            print(f"{run}: sudah dibaca, dilewati (satu pembacaan per checkpoint)")
            continue
        path = checkpoint(run)
        read = load_reader(path, device)
        t0 = time.time()
        tmp = out.with_suffix(".part")
        with tmp.open("w", encoding="utf-8") as f:
            for row in rows:
                hyp = read(Image.open(DATA / row["image_path"]))
                f.write(json.dumps({"image": row["image_path"], "page": row["source_id"], "status": row["status"],
                                    "kind": "cetak", "ref": nfc(row["text"]), "hyp": hyp}, ensure_ascii=False) + "\n")
        tmp.rename(out)
        print(f"{run}: {len(rows)} baris dibaca dari {path.relative_to(ROOT)} ({device}, {time.time() - t0:.0f} dtk)", flush=True)


def boot_ci(rows: list[dict], resamples: int = 10_000) -> tuple[float, float]:
    pages = sorted({r["page"] for r in rows})
    agg = {p: [0, 0] for p in pages}
    for r in rows:
        agg[r["page"]][0] += r["edits"]
        agg[r["page"]][1] += len(r["ref"])
    rng = random.Random(0)
    vals = []
    for _ in range(resamples):
        d = rng.choices(pages, k=len(pages))
        vals.append(sum(agg[p][0] for p in d) / sum(agg[p][1] for p in d))
    vals.sort()
    return vals[int(0.025 * resamples)], vals[int(0.975 * resamples) - 1]


def analyze(resamples: int = 10_000) -> dict:
    folder = OUT / "pred"
    have = {p.stem for p in folder.glob("*.jsonl")}
    load = lambda run: load_pred(run, folder, no_space=True)
    main_rows = lambda rows: [r for r in rows if r["status"] == "kept"]
    summary = {"metric": "CER tanpa spasi", "resamples": resamples, "models": {}}
    for run in sorted(have):
        rows = load(run)
        kept = main_rows(rows)
        lit = load_pred(run, folder)  # CER literal (spasi keluaran dihitung), hanya pelengkap
        summary["models"][run] = {"cer": cer(kept), "ned": ned(kept), "ci95_pages": boot_ci(kept, resamples),
                                  "cer_literal": cer(main_rows(lit)), "cer_with_aligner_filtered": cer(rows),
                                  "lines": len(kept), "pages": len({r["page"] for r in kept}),
                                  "chars": sum(len(r["ref"]) for r in kept), "lines_sensitivity": len(rows)}
    effects = {}
    rep = {(arm, s): main_rows(load(f"rep_{arm}_s{s}")) for arm in ARMS for s in SEEDS if f"rep_{arm}_s{s}" in have}
    if all(("full", s) in rep for s in SEEDS):
        full = {s: rep[("full", s)] for s in SEEDS}
        for arm in ARMS:
            if arm != "full" and all((arm, s) in rep for s in SEEDS):
                effects[f"{arm} - full"] = paired({s: rep[(arm, s)] for s in SEEDS}, full, SEEDS, resamples)
        if all(f"attn_full_s{s}" in have for s in SEEDS):
            attn = {s: main_rows(load(f"attn_full_s{s}")) for s in SEEDS}
            effects["attn_full - rep_full"] = paired(attn, full, SEEDS, resamples)
        summary["full_sd"] = statistics.stdev([cer(full[s]) for s in SEEDS])
    summary["effects"] = effects
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    summary["data"] = {k: manifest[k] for k in ("counts", "rules", "pages", "kept_pages", "chars", "labels_sha1", "aligner")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = [f"Kajawen: {manifest['counts']['kept']} baris, {manifest['kept_pages']} halaman, {manifest['chars']} karakter "
             f"(penyelaras {Path(manifest['aligner']['checkpoint']).parent.name}, tidak dievaluasi).", "",
             "| model | CER tanpa spasi | SK 95% halaman | NED | CER literal | dengan baris saring penyelaras |",
             "|---|---|---|---|---|---|"]
    for run, m in summary["models"].items():
        lines.append(f"| {run}{' (resmi)' if run == OFFICIAL else ''} | {100 * m['cer']:.2f} | [{100 * m['ci95_pages'][0]:.2f}, "
                     f"{100 * m['ci95_pages'][1]:.2f}] | {100 * m['ned']:.2f} | {100 * m['cer_literal']:.2f} | "
                     f"{100 * m['cer_with_aligner_filtered']:.2f} |")
    if effects:
        lines += ["", "| selisih | per seed (poin) | rata-rata | SK 95% halaman | terbukti / berbeda nyata |", "|---|---|---|---|---|"]
        lines += [fmt_effect(name, f) for name, f in effects.items()]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["predict", "analyze"])
    p.add_argument("runs", nargs="*")
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)
    predict(a.runs, a.device) if a.command == "predict" else analyze()


if __name__ == "__main__":
    main()
