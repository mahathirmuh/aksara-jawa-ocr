"""Fase 19: menjawab review round 2 (aturan di CLAUDE.md, ditetapkan sebelum ada angka).

Semua analisis dihitung dari berkas rilis (kajawen-lines/data, kajawen-lines/predictions, ringkasan out/), tanpa model dan
tanpa GPU, supaya bisa diulang siapa pun yang memegang repo.

  python scripts/fase19.py gold      # (a) subset emas: model resmi, fine-tune, kontrol pada label yang sama
  python scripts/fase19.py leak      # (c) kebocoran teks antara baris fine-tune dan set segar + sensitivitas
  python scripts/fase19.py audit     # (d) prevalensi label salah berbobot baris
  python scripts/fase19.py manifest  # (e) manifes potongan kedua set + rekonsiliasi 2.639 potongan
  python scripts/fase19.py table     # (f) tabel LaTeX: kriteria tiga seed, p Holm, bootstrap hierarkis
  python scripts/fase19.py all       # semuanya -> out/rep_seeds/summary_fase19.{json,md}
"""

import argparse
import csv
import json
import random
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "scripts"))

from rapidfuzz.distance import Levenshtein  # noqa: E402

from fase16 import perm_p  # noqa: E402
from rep_seeds import SEEDS, cer, fmt_effect, hier_ci, paired  # noqa: E402

REL = ROOT / "kajawen-lines"
DEV = REL / "data"
FRESH = DEV / "fresh"
PRED = REL / "predictions" / "fresh"
OUT = ROOT / "out" / "rep_seeds"
OFFICIAL = "fase9_ctrl"
RESAMPLES = 10_000
NGRAM = 12
LEAK_SHARE = 0.5  # baris segar dibuang di analisis sensitivitas bila porsi 12-gramnya di teks fine-tune mencapai ini
EXPECT_GOLD = {"all": 0.0949, "kept": 0.0798, "rejected": 0.1354}  # out/audit/gold_summary.json (model resmi)
EXPECT_FRESH = {"fase9_ctrl": [0.0859], "ft": [0.0572, 0.0569, 0.0562], "ftctrl": [0.0875, 0.0836, 0.0882]}


def plain(text: str) -> str:
    """NFC tanpa spasi dan tanpa pemisah lebar-nol (sama dengan notebooks/nb_gold.plain)."""
    return "".join(ch for ch in unicodedata.normalize("NFC", text) if not ch.isspace() and ch not in "​‌‍")


def read_tsv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def name_of(image: str) -> str:
    return image.rsplit("/", 1)[-1]


def page_of(image: str) -> str:
    """'…/1927-02-10_p07_c0_l007.png' -> '1927-02-10_p07'."""
    return "_".join(name_of(image).split("_")[:2])


def issue_of(page: str) -> str:
    return page.split("_")[0]


def page_number(page: str) -> int:
    return int(page.split("_p")[1])


def readings(model: str, folder: Path = PRED) -> dict[str, str]:
    return {name_of(r["image"]): r["prediction"] for r in read_tsv(folder / f"{model}.tsv")}


def scored(labels: dict[str, str], hyps: dict[str, str], extra: dict[str, dict] | None = None) -> list[dict]:
    """Baris bernilai untuk `paired`/`hier_ci`: halaman, terbitan, referensi, suntingan (keduanya lewat `plain`)."""
    rows = []
    for image, text in labels.items():
        ref = plain(text)
        row = {"image": image, "page": page_of(image), "issue": issue_of(page_of(image)), "ref": ref,
               "edits": Levenshtein.distance(ref, plain(hyps[image]))}
        rows.append(dict(row, **(extra or {}).get(image, {})))
    return rows


def by_issue(runs: dict) -> dict:
    """Kelompok bootstrap diganti dari halaman ke terbitan (fungsi `paired` meresampel kunci 'page')."""
    return {s: [dict(r, page=r["issue"]) for r in rows] for s, rows in runs.items()}


def check(name: str, got: float, want: float, tol: float = 5e-5) -> None:
    if abs(got - want) > tol:
        raise SystemExit(f"{name}: {100 * got:.2f}% tidak mereproduksi {100 * want:.2f}% - berkas rilis atau definisi CER berubah")


def effect(a: dict, b: dict, resamples: int = RESAMPLES, full: bool = True) -> dict:
    """Selisih a - b: kriteria fase 12 atas halaman; dengan `full` juga SK terbitan, hierarkis, dan p permutasi."""
    e = paired(a, b, SEEDS, resamples)
    e["lines"] = len(a[SEEDS[0]])
    if full:
        over_issues = paired(by_issue(a), by_issue(b), SEEDS, resamples)
        e["ci95_issues"], e["issues"] = over_issues["ci95_pages"], over_issues["pages"]
        e["ci95_hier"] = hier_ci(a, b, SEEDS, resamples)
        e["p_perm"] = perm_p(a, b, SEEDS, resamples)
    return e


# ----------------------------------------------------------------------------------------------------------------------
# (a) Subset emas: tiga model pada label yang sama


def gold_rows() -> list[dict]:
    return read_tsv(FRESH / "gold_subset.tsv")


def analyze_gold(rows: list[dict] | None = None, reads: dict[str, dict[str, str]] | None = None, resamples: int = RESAMPLES,
                 verify: bool = True) -> dict:
    rows = gold_rows() if rows is None else rows
    models = [OFFICIAL] + [f"{a}_s{s}" for a in ("ft", "ftctrl") for s in SEEDS]
    reads = reads or {m: readings(m) for m in models}
    labelled = {name_of(r["image_path"]): r for r in rows if r["gold_text"].strip()}
    extra = {image: {"status": "kept" if r["filter_status"] == "kept" else "rejected"} for image, r in labelled.items()}
    labels = {image: r["gold_text"] for image, r in labelled.items()}
    score = {m: scored(labels, reads[m], extra) for m in models}
    strata = {"all": lambda r: True, "kept": lambda r: r["status"] == "kept", "rejected": lambda r: r["status"] == "rejected"}
    pick = lambda m, f: [r for r in score[m] if f(r)]  # noqa: E731
    text_lines = [r for r in rows if r["crop_kind"] in ("line", "cut or merged line")]
    out = {"crops": len(rows), "crop_kinds": dict(Counter(r["crop_kind"] for r in rows)),
           "text_lines": len(text_lines), "gold_lines": len(labelled),
           "text_lines_without_label": {k: sum((not r["gold_text"].strip()) and (k == "all" or (r["filter_status"] == "kept") == (k == "kept"))
                                                for r in text_lines) for k in strata},
           "label_source": dict(Counter(r["label_source"] for r in labelled.values())),
           "resamples": resamples, "cer": {}, "effects": {}}
    for key, f in strata.items():
        official = pick(OFFICIAL, f)
        out["cer"][key] = {"lines": len(official), "pages": len({r["page"] for r in official}), "chars": sum(len(r["ref"]) for r in official),
                           OFFICIAL: cer(official), "ft": [cer(pick(f"ft_s{s}", f)) for s in SEEDS],
                           "ftctrl": [cer(pick(f"ftctrl_s{s}", f)) for s in SEEDS]}
        if verify:
            check(f"model resmi, subset emas ({key})", out["cer"][key][OFFICIAL], EXPECT_GOLD[key])
        ft = {s: pick(f"ft_s{s}", f) for s in SEEDS}
        ctrl = {s: pick(f"ftctrl_s{s}", f) for s in SEEDS}
        out["effects"][f"ft - ftctrl ({key})"] = effect(ft, ctrl, resamples)
        if key == "all":
            same = {s: official for s in SEEDS}
            out["effects"]["ftctrl - fase9_ctrl (all)"] = effect(ctrl, same, resamples, full=False)
            out["effects"]["ft - fase9_ctrl (all)"] = effect(ft, same, resamples, full=False)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# (c) Kebocoran teks antara baris fine-tune dan set segar


def grams(text: str, n: int = NGRAM) -> list[str]:
    return [text[i:i + n] for i in range(len(text) - n + 1)]


def overlap(lines: list[str], source: list[str], n: int = NGRAM) -> dict:
    """Porsi n-gram karakter `lines` (dihitung di dalam baris) yang ada di n-gram `source`, dan baris yang sama persis."""
    pool = {g for text in source for g in grams(text, n)}
    exact = set(source)
    total = hits = 0
    for text in lines:
        gs = grams(text, n)
        total += len(gs)
        hits += sum(g in pool for g in gs)
    return {"lines": len(lines), "identical_lines": sum(text in exact for text in lines), "ngrams": total, "ngrams_found": hits,
            "share": hits / total if total else 0.0}


def line_share(text: str, pool: set[str], n: int = NGRAM) -> float:
    gs = grams(text, n)
    return sum(g in pool for g in gs) / len(gs) if gs else 0.0


def adjacent(pages: set[str], others: set[str]) -> set[str]:
    """Halaman di `pages` yang nomor halamannya bersebelahan (+-1, terbitan sama) dengan sebuah halaman di `others`."""
    near = {(issue_of(p), page_number(p) + d) for p in others for d in (-1, 1)}
    return {p for p in pages if (issue_of(p), page_number(p)) in near}


def analyze_leak(resamples: int = RESAMPLES, verify: bool = True) -> dict:
    fresh = {name_of(r["image_path"]): r["text"] for r in read_tsv(FRESH / "labels.tsv")}
    train = [plain(r["text"]) for r in read_tsv(DEV / "ft_train.tsv")]
    val = [plain(r["text"]) for r in read_tsv(DEV / "ft_val.tsv")]
    train_pages = {page_of(r["image_path"]) for r in read_tsv(DEV / "ft_train.tsv")}
    val_pages = {page_of(r["image_path"]) for r in read_tsv(DEV / "ft_val.tsv")}
    fresh_pages = {page_of(i) for i in fresh}
    all_fresh_pages = {json.loads(line)["page"] for line in (FRESH / "lines.jsonl").read_text(encoding="utf-8").splitlines()}
    texts = [plain(t) for t in fresh.values()]
    pool = {g for text in train for g in grams(text)}
    exact = set(train) | set(val)
    leaky = {i for i, t in fresh.items() if plain(t) in exact or line_share(plain(t), pool) >= LEAK_SHARE}
    near_train = adjacent(fresh_pages, train_pages)
    out = {"ngram": NGRAM, "threshold": LEAK_SHARE,
           "pages": {"fresh": len(all_fresh_pages), "fresh_with_kept_lines": len(fresh_pages), "ft_train": len(train_pages), "ft_val": len(val_pages),
                     "fresh_also_in_dev": len(all_fresh_pages & (train_pages | val_pages)),
                     "fresh_adjacent_to_ft_train": len(near_train), "fresh_adjacent_to_ft_val": len(adjacent(fresh_pages, val_pages))},
           "fresh_in_ft_train": overlap(texts, train), "fresh_in_ft_val": overlap(texts, val),
           "ft_val_in_ft_train": overlap(val, train),
           "lines_flagged": len(leaky), "cer": {}, "effects": {}}
    models = [OFFICIAL] + [f"{a}_s{s}" for a in ("ft", "ftctrl") for s in SEEDS]
    score = {m: scored(fresh, readings(m)) for m in models}
    out["cer"]["all"] = {OFFICIAL: cer(score[OFFICIAL]), "ft": [cer(score[f"ft_s{s}"]) for s in SEEDS],
                         "ftctrl": [cer(score[f"ftctrl_s{s}"]) for s in SEEDS]}
    if verify:
        for key, want in EXPECT_FRESH.items():
            got = out["cer"]["all"][key] if key != OFFICIAL else [out["cer"]["all"][key]]
            for g, w in zip(got, want):
                check(f"{key}, set segar", g, w)
    subsets = {"all": lambda r: True, "without flagged lines": lambda r: r["image"] not in leaky,
               "pages not adjacent to ft_train": lambda r: r["page"] not in near_train,
               "pages adjacent to ft_train": lambda r: r["page"] in near_train}
    for key, f in subsets.items():
        ft = {s: [r for r in score[f"ft_s{s}"] if f(r)] for s in SEEDS}
        ctrl = {s: [r for r in score[f"ftctrl_s{s}"] if f(r)] for s in SEEDS}
        if ft[SEEDS[0]]:
            out["effects"][f"ft - ftctrl ({key})"] = effect(ft, ctrl, resamples, full=key != "pages adjacent to ft_train")
            out["cer"][key] = {"lines": len(ft[SEEDS[0]]), "ft": [cer(ft[s]) for s in SEEDS], "ftctrl": [cer(ctrl[s]) for s in SEEDS]}
    return out


# ----------------------------------------------------------------------------------------------------------------------
# (d) Prevalensi label salah berbobot baris


def weighted_share(pages: list[dict], key: str) -> float:
    """Taksiran porsi berbobot: tiap halaman mewakili `kept` baris lewat `judged` baris yang dinilai."""
    top = sum(p["kept"] * p[key] / p["judged"] for p in pages)
    return top / sum(p["kept"] for p in pages)


def weighted_ci(pages: list[dict], key: str, resamples: int = RESAMPLES, seed: int = 0) -> list[float]:
    rng, values = random.Random(seed), []
    for _ in range(resamples):
        values.append(weighted_share(rng.choices(pages, k=len(pages)), key))
    values.sort()
    return [values[int(0.025 * resamples)], values[int(0.975 * resamples) - 1]]


def analyze_audit(resamples: int = RESAMPLES) -> dict:
    kept = {"fresh": Counter(page_of(r["image_path"]) for r in read_tsv(FRESH / "labels.tsv")),
            "development": Counter(page_of(r["image_path"]) for r in read_tsv(DEV / "labels.tsv"))}
    tally: dict[tuple[str, str], dict] = {}
    for r in read_tsv(DEV / "audit_labels.tsv"):
        if r["verdict"] not in ("match", "differ", "undecided"):
            continue
        page = page_of(r["image_path"])
        t = tally.setdefault((r["set"], page), {"set": r["set"], "page": page, "kept": kept[r["set"]][page], "judged": 0, "differ": 0, "doubt": 0})
        t["judged"] += 1
        t["differ"] += r["verdict"] == "differ"
        t["doubt"] += r["verdict"] in ("differ", "undecided")
    out = {"resamples": resamples}
    for name in ("fresh", "development", "both"):
        pages = [t for t in tally.values() if name == "both" or t["set"] == name]
        judged = sum(p["judged"] for p in pages)
        out[name] = {"pages": len(pages), "judged": judged, "kept_lines": sum(p["kept"] for p in pages),
                     "differ": sum(p["differ"] for p in pages), "differ_or_undecided": sum(p["doubt"] for p in pages),
                     "sample_share": sum(p["differ"] for p in pages) / judged,
                     "weighted_share": weighted_share(pages, "differ"), "weighted_ci95_pages": weighted_ci(pages, "differ", resamples),
                     "weighted_share_with_undecided": weighted_share(pages, "doubt"),
                     "weighted_ci95_pages_with_undecided": weighted_ci(pages, "doubt", resamples)}
    return out


# ----------------------------------------------------------------------------------------------------------------------
# (e) Manifes potongan: satu status akhir per potongan


MANIFEST_FIELDS = ["image", "page", "issue", "issue_group", "filter_status", "aligner_draft", "in_labels_all", "role",
                   "page_level_scoring", "audit_verdict", "gold_sample", "gold_label"]
AUDIT_SET = {"fresh": "fresh", "dev": "development"}


def manifest_rows(which: str) -> list[dict]:
    """`which` = 'fresh' atau 'dev'. Peran: baris metrik utama, baris fine-tune / validasi, atau hanya penilaian halaman."""
    folder = FRESH if which == "fresh" else DEV
    split = json.loads((OUT / "fase16_split.json").read_text(encoding="utf-8"))["issues"]
    group = {issue: g for g, issues in split.items() for issue in issues}
    audit = {name_of(r["image_path"]): r["verdict"] for r in read_tsv(DEV / "audit_labels.tsv") if r["set"] == AUDIT_SET[which]}
    gold = {name_of(r["image_path"]): r for r in read_tsv(FRESH / "gold_subset.tsv")} if which == "fresh" else {}
    roles = {"fresh": {"A": "test line (primary metric)", "B": "test line (primary metric)"},
             "dev": {"A": "fine-tuning line", "B": "validation line (checkpoint selection)"}}[which]
    listed = {name_of(r["image_path"]) for r in read_tsv(folder / "labels_all.tsv")}
    rows = []
    for line in (folder / "lines.jsonl").read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        image, issue = name_of(c["image"]), issue_of(c["page"])
        role = roles[group[issue]] if c["status"] == "kept" else ("sensitivity only (aligner CER filter)" if image in listed
                                                                   else "page-level scoring only")
        rows.append({"image": image, "page": c["page"], "issue": issue, "issue_group": group[issue], "filter_status": c["status"],
                     "aligner_draft": "yes" if c.get("label") else "no", "in_labels_all": "yes" if image in listed else "no",
                     "role": role, "page_level_scoring": "yes",
                     "audit_verdict": audit.get(image, ""), "gold_sample": "yes" if image in gold else "no",
                     "gold_label": "yes" if image in gold and gold[image]["gold_text"].strip() else "no"})
    return rows


def write_manifest() -> dict:
    out = {}
    for which, folder in (("fresh", FRESH), ("dev", DEV)):
        rows = manifest_rows(which)
        with (folder / "crop_manifest.tsv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, delimiter="\t")
            w.writeheader()
            w.writerows(rows)
        status = Counter(r["filter_status"] for r in rows)
        labelled = sum(r["in_labels_all"] == "yes" for r in rows)
        out[which] = {"crops": len(rows), "pages": len({r["page"] for r in rows}), "issues": len({r["issue"] for r in rows}),
                      "filter_status": dict(status), "primary_metric_lines": status["kept"],
                      "labelled_but_filtered": labelled - status["kept"], "without_label": len(rows) - labelled,
                      "with_aligner_draft": sum(r["aligner_draft"] == "yes" for r in rows),
                      "roles": dict(Counter(r["role"] for r in rows))}
        assert out[which]["labelled_but_filtered"] == status["aligner_cer"], out[which]
        assert out[which]["crops"] == status["kept"] + out[which]["labelled_but_filtered"] + out[which]["without_label"]
    images = sorted(r["image"] for r in manifest_rows("fresh"))
    coverage = {}
    for path in sorted(PRED.glob("*.tsv")):
        got = sorted(name_of(r["image"]) for r in read_tsv(path))
        coverage[path.stem] = {"rows": len(got), "covers_every_crop_once": got == images}
    out["fresh"]["prediction_files"] = coverage
    if not all(c["covers_every_crop_once"] for c in coverage.values()):
        raise SystemExit("berkas bacaan set segar tidak memuat setiap potongan tepat sekali")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# (f) Tabel LaTeX: tiga cara membaca tiap efek, dipisah per kolom


ARM_NAMES = {"nofonts": "No extra fonts", "notrack": "No syllable spacing", "nostd": "No standard spelling",
             "noscan": "No scan-like degradations", "nodrop": "No space removal", "bare": "None of the factors", "logical": "Logical order"}
SETS = {"nusaaksara_printed": "NusaAksara", "kajawen": "Kajawen"}


def hier_intervals() -> dict[tuple[str, str], list[float]]:
    """(lengan, set) -> SK hierarkis, dikumpulkan dari ringkasan fase 13 dan fase 15."""
    found: dict[tuple[str, str], list[float]] = {}
    for name in ("summary_hier.json", "summary_fase15.json"):
        effects = json.loads((OUT / name).read_text(encoding="utf-8"))["effects"]
        for pair, sets in effects.items():
            arm, base = pair.split(" - ")
            if base != "rep_full":
                continue
            for key in SETS:
                if "ci95_hier" in sets.get(key, {}):
                    found[arm.replace("rep_", ""), key] = sets[key]["ci95_hier"]
    return found


def pvalue(p: float) -> str:
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def interval(ci) -> str:
    return f"[${100 * ci[0]:+.2f}$, ${100 * ci[1]:+.2f}$]"


def evidence_table(hier: dict | None = None) -> str:
    holm = json.loads((OUT / "summary_holm.json").read_text(encoding="utf-8"))["effects"]
    hier = hier_intervals() if hier is None else hier
    lines = []
    for arm, label in ARM_NAMES.items():
        cells = [label]
        for key in SETS:
            e = holm[f"{arm}|{key}"]
            ci = hier.get((arm, key))
            cells += [f"${100 * e['mean_diff']:+.2f}$", "yes" if e["established"] else "no", pvalue(e["p_holm_set"]), pvalue(e["p_holm_joint"]),
                      interval(ci) if ci else "--"]
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------------------------------


def pct(x: float, digits: int = 2) -> str:
    return f"{100 * x:.{digits}f}"


def seeds(xs) -> str:
    return " / ".join(pct(x) for x in xs)


def markdown(out: dict) -> str:
    lines = ["# Fase 19: analisis untuk review round 2 (dari berkas rilis, tanpa model)", ""]
    if "gold" in out:
        g = out["gold"]
        lines += ["## (a) Subset emas: model resmi, fine-tune, kontrol pada label yang sama", "",
                  f"{g['crops']} potongan, {g['text_lines']} baris teks, {g['gold_lines']} berlabel emas "
                  f"(tanpa label: {g['text_lines_without_label']['all']}, semuanya ditolak saringan: {g['text_lines_without_label']['rejected']}). "
                  f"Sumber label: {g['label_source']}.", "",
                  "| kelompok | baris | halaman | karakter | resmi | ft (seed 1/2/3) | ftctrl (seed 1/2/3) |", "|---|---|---|---|---|---|---|"]
        for key, c in g["cer"].items():
            lines.append(f"| {key} | {c['lines']} | {c['pages']} | {c['chars']} | {pct(c[OFFICIAL])} | {seeds(c['ft'])} (rata-rata {pct(statistics.mean(c['ft']))}) "
                         f"| {seeds(c['ftctrl'])} (rata-rata {pct(statistics.mean(c['ftctrl']))}) |")
        lines += ["", "| selisih | per seed (poin) | rata-rata | SK 95% halaman | terbukti |", "|---|---|---|---|---|"]
        lines += [fmt_effect(k, e) for k, e in g["effects"].items()]
        for k, e in g["effects"].items():
            if "ci95_hier" in e:
                lines.append(f"\n{k}: SK terbitan [{100 * e['ci95_issues'][0]:+.2f}, {100 * e['ci95_issues'][1]:+.2f}] ({e['issues']} terbitan), "
                             f"hierarkis [{100 * e['ci95_hier'][0]:+.2f}, {100 * e['ci95_hier'][1]:+.2f}], p permutasi {e['p_perm']:.4f}, "
                             f"{e['lines']} baris, {e['pages']} halaman.")
        lines.append("")
    if "leak" in out:
        k = out["leak"]
        p = k["pages"]
        lines += ["## (c) Kebocoran teks antara baris fine-tune dan set segar", "",
                  f"Halaman: segar {p['fresh']} ({p['fresh_with_kept_lines']} berbaris kept), ft_train {p['ft_train']}, ft_val {p['ft_val']}; "
                  f"halaman segar yang juga halaman dev: {p['fresh_also_in_dev']}; bersebelahan dengan halaman ft_train: "
                  f"{p['fresh_adjacent_to_ft_train']}, dengan ft_val: {p['fresh_adjacent_to_ft_val']}.", "",
                  f"| pasangan | baris | sama persis | {k['ngram']}-gram | ditemukan | porsi |", "|---|---|---|---|---|---|"]
        for key in ("fresh_in_ft_train", "fresh_in_ft_val", "ft_val_in_ft_train"):
            o = k[key]
            lines.append(f"| {key} | {o['lines']} | {o['identical_lines']} | {o['ngrams']} | {o['ngrams_found']} | {pct(o['share'])}% |")
        lines += ["", f"Baris segar yang ditandai (sama persis, atau >= {pct(k['threshold'], 0)}% 12-gramnya ada di ft_train): {k['lines_flagged']}.", "",
                  "| selisih | per seed (poin) | rata-rata | SK 95% halaman | terbukti |", "|---|---|---|---|---|"]
        lines += [fmt_effect(f"{name} [{e['lines']} baris]", e) for name, e in k["effects"].items()]
        lines.append("")
    if "audit" in out:
        lines += ["## (d) Label salah: porsi sampel dan taksiran berbobot baris", "",
                  "| set | halaman | dinilai | baris kept | salah | porsi sampel | berbobot (SK halaman) | berbobot, Ragu dihitung salah (SK halaman) |",
                  "|---|---|---|---|---|---|---|---|"]
        for name in ("fresh", "development", "both"):
            a = out["audit"][name]
            ci, cu = a["weighted_ci95_pages"], a["weighted_ci95_pages_with_undecided"]
            lines.append(f"| {name} | {a['pages']} | {a['judged']} | {a['kept_lines']} | {a['differ']} | {pct(a['sample_share'])}% | "
                         f"{pct(a['weighted_share'])}% [{pct(ci[0])}; {pct(ci[1])}] | {pct(a['weighted_share_with_undecided'])}% [{pct(cu[0])}; {pct(cu[1])}] |")
        lines.append("")
    if "manifest" in out:
        lines += ["## (e) Manifes potongan", ""]
        for which, m in out["manifest"].items():
            lines.append(f"{which}: {m['crops']} potongan = {m['primary_metric_lines']} baris kept + {m['labelled_but_filtered']} berlabel tetapi ditolak "
                         f"saringan CER penyelaras (ada di labels_all.tsv) + {m['without_label']} di luar berkas label ({m['with_aligner_draft']} potongan punya draf "
                         f"penyelaras di lines.jsonl); {m['pages']} halaman, {m['issues']} terbitan; status {m['filter_status']}; peran {m['roles']}.")
        files = out["manifest"]["fresh"]["prediction_files"]
        lines += ["", f"Berkas bacaan set segar: {len(files)} model, masing-masing memuat setiap potongan tepat sekali: "
                  f"{all(c['covers_every_crop_once'] for c in files.values())}.", ""]
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["gold", "leak", "audit", "manifest", "table", "all"])
    a = ap.parse_args(argv)
    if a.command == "table":
        print(evidence_table())
        return
    steps = {"gold": analyze_gold, "leak": analyze_leak, "audit": analyze_audit, "manifest": write_manifest}
    names = list(steps) if a.command == "all" else [a.command]
    out = {name: steps[name]() for name in names}
    if a.command == "all":
        (OUT / "summary_fase19.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        (OUT / "summary_fase19.md").write_text(markdown(out), encoding="utf-8")
    print(markdown(out))


if __name__ == "__main__":
    main()
