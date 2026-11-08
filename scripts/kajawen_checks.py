"""Fase 13 (post hoc, sesudah review kedua): pemeriksaan Kajawen yang tidak bergantung pada penyelaras label.

1. `read`: setiap model yang sudah membaca Kajawen membaca juga potongan yang belum pernah dibacanya (potongan tanpa
   label: tanpa jangkar, ujung rantai, teks Latin, dst.), sekali per model -> out/kajawen/pred_extra/<run>.jsonl.
2. `page`: CER tingkat HALAMAN tanpa penyelaras: bacaan semua potongan halaman (urut kolom, baris) digabung lalu
   dibandingkan dengan transkripsi halaman. Keduanya hanya karakter blok aksara Jawa tanpa angka Jawa (cetakan memakai
   angka Latin) dan tanpa spasi. Potongan bukan teks dan teks transkripsi yang tidak terpotong ikut menambah suntingan,
   jadi angka ini lebih kasar daripada CER baris, tetapi tidak bergantung pada label baris dan saringan penyelaras.
   SK 95% bootstrap per TERBITAN (22; dua halaman per terbitan saling berkorelasi) dan per halaman; selisih lengan -
   full berpasangan per seed dengan kriteria fase 12.
3. `issue`: SK bootstrap per terbitan untuk CER baris set utama (model resmi dan selisih fase 12).

  python scripts/kajawen_checks.py read [--workers 3]
  python scripts/kajawen_checks.py page       # -> out/kajawen/page_level.{json,md}
  python scripts/kajawen_checks.py issue      # -> out/kajawen/issue_bootstrap.json
"""

import argparse
import json
import random
import re
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "scripts"))
sys.path.append(str(ROOT / "kajawen-lines" / "code"))

from eval_kajawen import OFFICIAL, OUT, read_missing, readings  # noqa: E402
from rep_seeds import ARMS, SEEDS, cer, load_pred  # noqa: E402

RELEASE = ROOT / "kajawen-lines"
KEEP = re.compile(r"[ꦀ-ꧏ꧞꧟]")  # blok aksara Jawa tanpa angka Jawa (U+A9D0-A9D9)


def issue_of(page: str) -> str:
    """'kajawen_1927-02-10_p16' atau '1927-02-10_p16' -> '1927-02-10'."""
    return page.removeprefix("kajawen_").rsplit("_p", 1)[0]


def all_crops() -> list[dict]:
    rows = [json.loads(line) for line in (RELEASE / "data" / "lines.jsonl").read_text(encoding="utf-8").splitlines()]
    return [{"image_path": r["image"], "source_id": r["page"], "page": r["page"], "col": r["col"], "idx": r["idx"]} for r in rows]


def runs() -> list[str]:
    return sorted(p.stem for p in (OUT / "pred").glob("*.jsonl"))


def read_one(run: str) -> str:
    import torch

    torch.set_num_threads(2)
    n = read_missing(run, all_crops(), RELEASE / "data", readings(run))
    return f"{run}: {n} potongan baru dibaca"


def read(workers: int) -> None:
    with ProcessPoolExecutor(workers) as pool:
        for msg in pool.map(read_one, runs()):
            print(msg, flush=True)


def keep(text: str) -> str:
    return "".join(KEEP.findall(text))


def page_texts() -> dict[str, str]:
    """Transkripsi halaman yang dibersihkan seperti untuk penyelaras (kajawen_text.clean), per kunci halaman."""
    from kajawen_text import clean

    manifest = json.loads((RELEASE / "data" / "manifest.json").read_text(encoding="utf-8"))
    wiki = json.loads((RELEASE / "source" / "wikitext.json").read_text(encoding="utf-8"))
    return {key: keep(clean(wiki[src["title"]]["content"])) for key, src in manifest["sources"].items()}


def page_rows(run: str, refs: dict[str, str]) -> list[dict]:
    from rapidfuzz.distance import Levenshtein

    have = readings(run)
    crops = sorted(all_crops(), key=lambda c: (c["page"], c["col"], c["idx"]))
    hyp = {}
    for c in crops:
        hyp[c["page"]] = hyp.get(c["page"], "") + keep(have[c["image_path"]])
    return [{"page": p, "issue": issue_of(p), "ref": ref, "edits": Levenshtein.distance(ref, hyp.get(p, "")),
             "hyp_len": len(hyp.get(p, ""))} for p, ref in sorted(refs.items())]


def cluster_ci(rows: list[dict], key: str, resamples: int = 10_000) -> tuple[float, float]:
    groups = {}
    for r in rows:
        g = groups.setdefault(r[key], [0, 0])
        g[0] += r["edits"]
        g[1] += len(r["ref"])
    names = sorted(groups)
    rng = random.Random(0)
    vals = []
    for _ in range(resamples):
        d = rng.choices(names, k=len(names))
        vals.append(sum(groups[n][0] for n in d) / sum(groups[n][1] for n in d))
    vals.sort()
    return vals[int(0.025 * resamples)], vals[int(0.975 * resamples) - 1]


def paired_clusters(a: dict, b: dict, key: str, resamples: int = 10_000) -> dict:
    """Selisih CER a - b per seed, SK 95% bootstrap atas klaster `key` (halaman atau terbitan), kriteria fase 12."""
    clusters = sorted({r[key] for r in a[SEEDS[0]]})
    tally = {}
    for tag, runs_ in (("a", a), ("b", b)):
        for s in SEEDS:
            t = {c: [0, 0] for c in clusters}
            for r in runs_[s]:
                t[r[key]][0] += r["edits"]
                t[r[key]][1] += len(r["ref"])
            tally[tag, s] = t
    rng = random.Random(0)
    boots = []
    for _ in range(resamples):
        d = rng.choices(clusters, k=len(clusters))
        diffs = [sum(tally["a", s][c][0] for c in d) / sum(tally["a", s][c][1] for c in d)
                 - sum(tally["b", s][c][0] for c in d) / sum(tally["b", s][c][1] for c in d) for s in SEEDS]
        boots.append(statistics.mean(diffs))
    boots.sort()
    ci = (boots[int(0.025 * resamples)], boots[int(0.975 * resamples) - 1])
    diffs = [cer(a[s]) - cer(b[s]) for s in SEEDS]
    same = all(x > 0 for x in diffs) or all(x < 0 for x in diffs)
    return {"diff_per_seed": diffs, "mean_diff": statistics.mean(diffs), "ci95": ci,
            "established": same and (ci[0] > 0 or ci[1] < 0), "clusters": len(clusters)}


EFFECTS = [(f"rep_{arm}", f"{arm} - full") for arm in ARMS if arm != "full"] + \
          [("attn_full", "attn_full - rep_full"), ("rep_logical", "logical - full")]


def page_level() -> dict:
    refs = page_texts()
    per = {run: page_rows(run, refs) for run in runs()}
    off = per[OFFICIAL]
    report = {"metric": "CER halaman tanpa penyelaras (aksara Jawa tanpa angka, tanpa spasi)", "pages": len(off),
              "ref_chars": sum(len(r["ref"]) for r in off), "hyp_chars": sum(r["hyp_len"] for r in off),
              "cer": {run: cer(rows) for run, rows in per.items()},
              "official": {"cer": cer(off), "ci95_issues": cluster_ci(off, "issue"), "ci95_pages": cluster_ci(off, "page")},
              "effects": {}}
    full = {s: per[f"rep_full_s{s}"] for s in SEEDS}
    for prefix, name in EFFECTS:
        if all(f"{prefix}_s{s}" in per for s in SEEDS):
            other = {s: per[f"{prefix}_s{s}"] for s in SEEDS}
            report["effects"][name] = {"issues": paired_clusters(other, full, "issue"),
                                       "pages": paired_clusters(other, full, "page")}
    (OUT / "page_level.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    pct = lambda x: f"{100 * x:.2f}"
    o = report["official"]
    lines = [f"CER halaman tanpa penyelaras, {report['pages']} halaman, {report['ref_chars']} karakter rujukan "
             f"({report['hyp_chars']} karakter bacaan): resmi {pct(o['cer'])}% SK terbitan [{pct(o['ci95_issues'][0])}, "
             f"{pct(o['ci95_issues'][1])}], SK halaman [{pct(o['ci95_pages'][0])}, {pct(o['ci95_pages'][1])}]", "",
             "| selisih | per seed | rata-rata | SK terbitan | SK halaman | terbukti (terbitan) |", "|---|---|---|---|---|---|"]
    for name, e in report["effects"].items():
        i, p = e["issues"], e["pages"]
        lines.append(f"| {name} | {' / '.join(f'{100 * x:+.2f}' for x in i['diff_per_seed'])} | {100 * i['mean_diff']:+.2f} | "
                     f"[{100 * i['ci95'][0]:+.2f}, {100 * i['ci95'][1]:+.2f}] | [{100 * p['ci95'][0]:+.2f}, "
                     f"{100 * p['ci95'][1]:+.2f}] | {'ya' if i['established'] else 'tidak'} |")
    (OUT / "page_level.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return report


def issue_bootstrap() -> dict:
    """CER baris set utama: SK per terbitan untuk model resmi dan selisih fase 12 (pembanding SK per halaman)."""
    kept = lambda run: [dict(r, issue=issue_of(r["page"])) for r in load_pred(run, OUT / "pred", no_space=True)
                        if r["status"] == "kept"]
    off = kept(OFFICIAL)
    report = {"official": {"cer": cer(off), "ci95_issues": cluster_ci(off, "issue"), "ci95_pages": cluster_ci(off, "page")},
              "effects": {}}
    full = {s: kept(f"rep_full_s{s}") for s in SEEDS}
    for prefix, name in EFFECTS:
        if all((OUT / "pred" / f"{prefix}_s{s}.jsonl").exists() for s in SEEDS):
            other = {s: kept(f"{prefix}_s{s}") for s in SEEDS}
            report["effects"][name] = {"issues": paired_clusters(other, full, "issue"),
                                       "pages": paired_clusters(other, full, "page")}
    (OUT / "issue_bootstrap.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    o = report["official"]
    print(f"resmi {100 * o['cer']:.2f}% SK terbitan [{100 * o['ci95_issues'][0]:.2f}, {100 * o['ci95_issues'][1]:.2f}] "
          f"halaman [{100 * o['ci95_pages'][0]:.2f}, {100 * o['ci95_pages'][1]:.2f}]")
    for name, e in report["effects"].items():
        print(f"{name}: {100 * e['issues']['mean_diff']:+.2f} SK terbitan [{100 * e['issues']['ci95'][0]:+.2f}, "
              f"{100 * e['issues']['ci95'][1]:+.2f}] {'ya' if e['issues']['established'] else 'tidak'}; halaman "
              f"[{100 * e['pages']['ci95'][0]:+.2f}, {100 * e['pages']['ci95'][1]:+.2f}]")
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["read", "page", "issue"])
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    {"read": lambda: read(a.workers), "page": page_level, "issue": issue_bootstrap}[a.command]()


if __name__ == "__main__":
    main()
