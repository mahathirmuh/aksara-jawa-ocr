"""Fase 16: menjawab review simulasi Q1 dosen (aturan di CLAUDE.md, ditetapkan sebelum ada angka).

  python scripts/fase16.py holm      # syarat 4: nilai p permutasi + Holm untuk 7 lengan ablasi x 2 set -> out/rep_seeds/summary_holm.*
  python scripts/fase16.py split     # syarat 2: 44 halaman Kajawen lama -> ft_train.tsv (terbitan A) / ft_val.tsv (terbitan B)
  python scripts/fase16.py train     # syarat 1: ft_s1..3 dan ftctrl_s1..3 dari fase9_ctrl (GPU, satu per satu)
  python scripts/fase16.py read      # set segar (sekali per model), NusaAksara cetak, sintetis satu baris
  python scripts/fase16.py analyze   # titik akhir -> out/rep_seeds/summary_fase16.{json,md}
"""

import argparse
import csv
import json
import random
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "scripts"))

from rep_seeds import (ARMS_F15, CKPT, FULL, OUT, SEEDS, cer, drop_arg, fmt_effect, hier_ci, kajawen_rows,  # noqa: E402
                       last_checkpoint, load_pred, load_reader, paired, predict_run, say, train)

KAJAWEN = ROOT / "data" / "real" / "kajawen"
FRESH = ROOT / "data" / "real" / "kajawen_fresh"
FRESH_PRED = ROOT / "out" / "kajawen_fresh" / "pred"
OFFICIAL = "fase9_ctrl"
FAMILY = ("nofonts", "notrack", "nostd", "noscan", "nodrop", "bare", "logical")
FT_ARGS = [a for a in drop_arg(drop_arg(drop_arg(FULL, "--lr"), "--steps"), "--eval-every")] + [
    "--lr", "2e-4", "--steps", "1000", "--eval-every", "100", "--real-val", "data/real/kajawen/ft_val.tsv"]
RESAMPLES = 10_000


# ----------------------------------------------------------------------------------------------------------------------
# Syarat 4: Holm


def perm_p(a: dict, b: dict, seeds, permutations: int = RESAMPLES, seed: int = 0) -> float:
    """Nilai p permutasi berpasangan per halaman untuk rata-rata selisih CER tiga seed (a - b), dua sisi.

    Tanda per halaman ditukar sama untuk semua seed (halaman adalah unit yang berpasangan). Statistik = rata-rata antar seed
    dari selisih CER gabungan; p = (1 + N_e) / (1 + B).
    """
    pages = sorted({r["page"] for r in a[seeds[0]]})
    tal = {}
    for tag, runs in (("a", a), ("b", b)):
        for s in seeds:
            tal[tag, s] = {p: [0, 0] for p in pages}
            for r in runs[s]:
                tal[tag, s][r["page"]][0] += r["edits"]
                tal[tag, s][r["page"]][1] += len(r["ref"])

    def stat(signs):
        vals = []
        for s in seeds:
            ea = eb = 0
            n = 0
            for p, sg in zip(pages, signs):
                xa, xb = tal["a", s][p][0], tal["b", s][p][0]
                if sg < 0:
                    xa, xb = xb, xa
                ea += xa
                eb += xb
                n += tal["a", s][p][1]
            vals.append((ea - eb) / n)
        return statistics.mean(vals)

    observed = abs(stat([1] * len(pages)))
    rng = random.Random(seed)
    exceed = sum(abs(stat([rng.choice((-1, 1)) for _ in pages])) >= observed - 1e-15 for _ in range(permutations))
    return (1 + exceed) / (1 + permutations)


def holm(pvals: dict) -> dict:
    """Holm step-down: p terkecil dikalikan m, berikutnya m-1, ..., dengan monotonisitas."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, adj, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def analyze_holm() -> dict:
    printed = lambda name: {s: [r for r in load_pred(f"{name}_s{s}") if r["kind"] == "cetak"] for s in SEEDS}  # noqa: E731
    full_p, full_k = printed("rep_full"), {s: kajawen_rows(f"rep_full_s{s}") for s in SEEDS}
    rows = {}
    for arm in FAMILY:
        name = f"rep_{arm}"
        kj = {s: kajawen_rows(f"{name}_s{s}") for s in SEEDS}
        for tag, a, b in (("nusaaksara_printed", printed(name), full_p), ("kajawen", kj, full_k)):
            e = paired(a, b, SEEDS, RESAMPLES)
            e["p_perm"] = perm_p(a, b, SEEDS)
            rows[f"{arm}|{tag}"] = e
    per_set = {}
    for tag in ("nusaaksara_printed", "kajawen"):
        per_set.update(holm({k: v["p_perm"] for k, v in rows.items() if k.endswith(tag)}))
    joint = holm({k: v["p_perm"] for k, v in rows.items()})
    for k, e in rows.items():
        e["p_holm_set"], e["p_holm_joint"] = per_set[k], joint[k]
        e["established_holm"] = bool(e["established"] and e["p_holm_set"] < 0.05)
    out = {"family": list(FAMILY), "m_per_set": len(FAMILY), "m_joint": 2 * len(FAMILY), "permutations": RESAMPLES, "effects": rows}
    (OUT / "summary_holm.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = ["| lengan | set | selisih | SK halaman | p permutasi | p Holm (m=7) | p Holm (m=14) | terbukti fase 12 | terbukti Holm |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k, e in rows.items():
        arm, tag = k.split("|")
        lines.append(f"| {arm} | {tag} | {100 * e['mean_diff']:+.2f} | [{100 * e['ci95_pages'][0]:+.2f}, {100 * e['ci95_pages'][1]:+.2f}] | "
                     f"{e['p_perm']:.4f} | {e['p_holm_set']:.4f} | {e['p_holm_joint']:.4f} | {'ya' if e['established'] else 'tidak'} | "
                     f"{'ya' if e['established_holm'] else 'tidak'} |")
    (OUT / "summary_holm.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Syarat 2: pembagian terbitan


def issue_of(source_id: str) -> str:
    return source_id.split("_")[1]


def split_issues() -> dict:
    with (KAJAWEN / "labels_all.tsv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["status"] == "kept"]
    issues = sorted({issue_of(r["source_id"]) for r in rows})
    assert len(issues) == 22, issues
    rng = random.Random(0)
    rng.shuffle(issues)
    groups = {"A": sorted(issues[:15]), "B": sorted(issues[15:])}
    fields = ["image_path", "text", "source_id", "condition"]
    counts = {}
    for name, group in (("ft_train", "A"), ("ft_val", "B")):
        picked = [r for r in rows if issue_of(r["source_id"]) in groups[group]]
        with (KAJAWEN / f"{name}.tsv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
            w.writeheader()
            w.writerows(picked)
        counts[name] = len(picked)
    out = {"seed": 0, "issues": groups, "lines": counts}
    (OUT / "fase16_split.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Syarat 1: fine-tune


def run_train() -> None:
    init = str((CKPT / OFFICIAL / "last_snapshot.pt").relative_to(ROOT))
    for s in SEEDS:
        train(f"ft_s{s}", FT_ARGS + ["--real-train", "data/real/kajawen/ft_train.tsv"], init, s)
        train(f"ftctrl_s{s}", FT_ARGS, init, s)
    say("fase 16: training selesai")


def best_checkpoint(name: str) -> Path:
    return CKPT / name / "best.pt" if name != OFFICIAL else CKPT / OFFICIAL / "last_snapshot.pt"


def read_fresh(name: str) -> None:
    """Set uji segar dibaca SEKALI per model (berkas yang sudah ada tidak ditulis ulang)."""
    out = FRESH_PRED / f"{name}.jsonl"
    if out.exists():
        return
    import torch
    from PIL import Image

    from src.tokenizer import nfc

    torch.set_num_threads(4)
    read = load_reader(best_checkpoint(name))
    with (FRESH / "labels_all.tsv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            hyp = read(Image.open(FRESH / row["image_path"]))
            f.write(json.dumps({"image": row["image_path"], "page": row["source_id"], "status": row["status"], "kind": "cetak",
                                "ref": nfc(row["text"]), "hyp": hyp}, ensure_ascii=False) + "\n")
    tmp.rename(out)
    say(f"{name}: set segar dibaca ({len(rows)} potongan)")


def run_read() -> None:
    models = [OFFICIAL] + [f"{a}_s{s}" for s in SEEDS for a in ("ft", "ftctrl")]
    for name in models:
        read_fresh(name)
        if name != OFFICIAL:
            predict_run_best(name)
    subprocess.run([sys.executable, "scripts/synth_single_line.py", "--lines", "200", *(m for m in models if m != OFFICIAL)], cwd=ROOT, check=True)


def predict_run_best(name: str) -> None:
    """NusaAksara dibaca dari best.pt (aturan fase 16), bukan last.pt seperti rep_seeds.predict_run."""
    out = OUT / "pred" / f"{name}.jsonl"
    if out.exists():
        return
    link = CKPT / name / "last.pt"
    best = CKPT / name / "best.pt"
    backup = CKPT / name / "last_training.pt"
    if not backup.exists():
        link.rename(backup)
        import shutil

        shutil.copy(best, link)
    predict_run(name)


# ----------------------------------------------------------------------------------------------------------------------
# Analisis


def fresh_rows(name: str, issues: set | None = None) -> list[dict]:
    rows = [r for r in load_pred(name, FRESH_PRED, no_space=True) if r["status"] == "kept"]
    return rows if issues is None else [r for r in rows if issue_of(r["page"]) in issues]


def analyze() -> dict:
    split = json.loads((OUT / "fase16_split.json").read_text(encoding="utf-8"))
    A, B = set(split["issues"]["A"]), set(split["issues"]["B"])
    ft = {s: fresh_rows(f"ft_s{s}") for s in SEEDS}
    ctrl = {s: fresh_rows(f"ftctrl_s{s}") for s in SEEDS}
    official = fresh_rows(OFFICIAL)
    out = {"seeds": list(SEEDS), "resamples": RESAMPLES, "split": split,
           "fresh": {"lines": len(official), "pages": len({r["page"] for r in official}), "chars": sum(len(r["ref"]) for r in official)},
           "cer_fresh": {"fase9_ctrl": cer(official), "ft": [cer(ft[s]) for s in SEEDS], "ftctrl": [cer(ctrl[s]) for s in SEEDS]},
           "effects": {}}
    e = paired(ft, ctrl, SEEDS, RESAMPLES)
    e["ci95_hier"] = hier_ci(ft, ctrl, SEEDS, RESAMPLES)
    e["p_perm"] = perm_p(ft, ctrl, SEEDS)
    out["effects"]["ft - ftctrl (segar)"] = e
    out["effects"]["ft - fase9_ctrl (segar)"] = paired(ft, {s: official for s in SEEDS}, SEEDS, RESAMPLES)
    out["effects"]["ftctrl - fase9_ctrl (segar)"] = paired(ctrl, {s: official for s in SEEDS}, SEEDS, RESAMPLES)
    for tag, issues in (("terbitan A (terlihat saat fine-tune)", A), ("terbitan B (tidak terlihat)", B)):
        fa = {s: fresh_rows(f"ft_s{s}", issues) for s in SEEDS}
        ca = {s: fresh_rows(f"ftctrl_s{s}", issues) for s in SEEDS}
        out["effects"][f"ft - ftctrl, {tag}"] = paired(fa, ca, SEEDS, RESAMPLES)
        out["cer_fresh"][tag] = {"fase9_ctrl": cer(fresh_rows(OFFICIAL, issues)), "ft": [cer(fa[s]) for s in SEEDS], "ftctrl": [cer(ca[s]) for s in SEEDS]}
    printed = lambda name: {s: [r for r in load_pred(f"{name}_s{s}") if r["kind"] == "cetak"] for s in SEEDS}  # noqa: E731
    np_, nc = printed("ft"), printed("ftctrl")
    e = paired(np_, nc, SEEDS, RESAMPLES)
    e["ci95_hier"] = hier_ci(np_, nc, SEEDS, RESAMPLES)
    out["effects"]["ft - ftctrl (NusaAksara cetak)"] = e
    out["cer_nusaaksara_printed"] = {"fase9_ctrl": cer([r for r in load_pred(OFFICIAL) if r["kind"] == "cetak"]),
                                     "ft": [cer(np_[s]) for s in SEEDS], "ftctrl": [cer(nc[s]) for s in SEEDS]}
    synth = OUT / "synthetic_single_line.json"
    if synth.exists():
        rep = json.loads(synth.read_text(encoding="utf-8"))
        out["synthetic_clean_single_line"] = {k: rep.get(k, {}).get("cer") for k in [OFFICIAL] + [f"{a}_s{s}" for s in SEEDS for a in ("ft", "ftctrl")]}
    (OUT / "summary_fase16.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    fmt = lambda xs: " / ".join(f"{100 * x:.2f}" for x in xs)  # noqa: E731
    lines = [f"Set segar: {out['fresh']['lines']} baris kept, {out['fresh']['pages']} halaman, {out['fresh']['chars']} karakter.",
             f"CER tanpa spasi set segar: fase9_ctrl {100 * out['cer_fresh']['fase9_ctrl']:.2f}; ft {fmt(out['cer_fresh']['ft'])}; ftctrl {fmt(out['cer_fresh']['ftctrl'])}",
             f"NusaAksara cetak: fase9_ctrl {100 * out['cer_nusaaksara_printed']['fase9_ctrl']:.2f}; ft {fmt(out['cer_nusaaksara_printed']['ft'])}; ftctrl {fmt(out['cer_nusaaksara_printed']['ftctrl'])}",
             "", "| selisih | per seed (poin) | rata-rata | SK 95% halaman | terbukti |", "|---|---|---|---|---|"]
    lines += [fmt_effect(k, e) for k, e in out["effects"].items()]
    e = out["effects"]["ft - ftctrl (segar)"]
    lines.append(f"\nSK hierarkis ft - ftctrl (segar): [{100 * e['ci95_hier'][0]:+.2f}, {100 * e['ci95_hier'][1]:+.2f}]; p permutasi {e['p_perm']:.4f}")
    if "synthetic_clean_single_line" in out:
        lines.append("Sintetis bersih satu baris: " + ", ".join(f"{k} {100 * v:.2f}" for k, v in out["synthetic_clean_single_line"].items() if v is not None))
    (OUT / "summary_fase16.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["holm", "split", "train", "read", "analyze"])
    a = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    {"holm": analyze_holm, "split": split_issues, "train": run_train, "read": run_read, "analyze": analyze}[a.command]()


if __name__ == "__main__":
    main()
