"""Fase 20: fine-tune dengan terbitan yang benar-benar ditahan (aturan di CLAUDE.md, ditetapkan sebelum ada angka).

Model fine-tune fase 16 memakai 15 terbitan untuk latihan dan 7 terbitan untuk memilih checkpoint, jadi set segar hanya
menahan HALAMAN. Di sini 7 terbitan ditahan sepenuhnya: tidak ada barisnya yang dipakai untuk latihan maupun pemilihan.

  python scripts/fase20.py split            # ft_train_h.tsv (8 terbitan H-latih) + out/rep_seeds/fase20_split.json
  python scripts/fase20.py train [--seed N] # fth_s1..3 dari fase9_ctrl (satu seed bila --seed diberi)
  python scripts/fase20.py read             # set segar dibaca sekali per model fth (berlabel + sisanya), CPU
  python scripts/fase20.py analyze          # titik akhir -> out/rep_seeds/summary_fase20.{json,md}
  python scripts/fase20.py finish           # hasil masuk paper v4, README Kajawen dan CLAUDE.md; PDF dibangun ulang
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
sys.path.append(str(ROOT / "kajawen-lines" / "code"))

import fase16 as f16  # noqa: E402
from rep_seeds import CKPT, OUT, SEEDS, cer, fmt_effect, hier_ci, paired, say, train  # noqa: E402

N_TRAIN, N_TEST, N_VAL = 8, 7, 7
TRAIN_FILE = "ft_train_h.tsv"
MODEL = "fth"
RESAMPLES = f16.RESAMPLES


def issue_order(rows: list[dict]) -> list[str]:
    """Urutan acak terbitan fase 16: terbitan terurut, lalu `random.Random(0).shuffle` (lihat fase16.split_issues)."""
    issues = sorted({f16.issue_of(r["source_id"]) for r in rows})
    random.Random(0).shuffle(issues)
    return issues


def groups(order: list[str]) -> dict[str, list[str]]:
    """8 terbitan pertama = latih, 7 berikutnya = uji ditahan, 7 terakhir = validasi (B fase 16, tidak berubah)."""
    assert len(order) == N_TRAIN + N_TEST + N_VAL, len(order)
    return {"train": sorted(order[:N_TRAIN]), "test": sorted(order[N_TRAIN:N_TRAIN + N_TEST]), "val": sorted(order[N_TRAIN + N_TEST:])}


def kept_rows() -> list[dict]:
    with (f16.KAJAWEN / "labels_all.tsv").open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f, delimiter="\t") if r["status"] == "kept"]


def split() -> dict:
    rows = kept_rows()
    g = groups(issue_order(rows))
    old = json.loads((OUT / "fase16_split.json").read_text(encoding="utf-8"))["issues"]
    assert sorted(g["train"] + g["test"]) == old["A"] and g["val"] == old["B"], "urutan terbitan tidak sama dengan fase 16"
    picked = [r for r in rows if f16.issue_of(r["source_id"]) in g["train"]]
    with (f16.KAJAWEN / TRAIN_FILE).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "text", "source_id", "condition"], delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(picked)
    out = {"seed": 0, "issues": g, "lines": {"ft_train_h": len(picked), "pages": len({r["source_id"] for r in picked})}}
    (OUT / "fase20_split.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


def run_train(seeds=SEEDS) -> None:
    init = str((CKPT / f16.OFFICIAL / "last_snapshot.pt").relative_to(ROOT))
    for s in seeds:
        train(f"{MODEL}_s{s}", f16.FT_ARGS + ["--real-train", f"data/real/kajawen/{TRAIN_FILE}"], init, s)
    say(f"fase 20: training seed {list(seeds)} selesai")


def run_read() -> None:
    for s in SEEDS:
        name = f"{MODEL}_s{s}"
        f16.read_fresh(name)
        f16.read_fresh_rest(name)


def by_issue(rows: list[dict], issues) -> list[dict]:
    return [r for r in rows if f16.issue_of(r["page"]) in issues]


def analyze() -> dict:
    import kajawen_checks as kc

    split_ = json.loads((OUT / "fase20_split.json").read_text(encoding="utf-8"))
    g = {k: set(v) for k, v in split_["issues"].items()}
    lines = {m: {s: f16.fresh_rows(f"{m}_s{s}") for s in SEEDS} for m in (MODEL, "ftctrl", "ft")}
    official = f16.fresh_rows(f16.OFFICIAL)
    part = lambda rows, key: {s: by_issue(rows[s], g[key]) for s in SEEDS}  # noqa: E731
    test_off = by_issue(official, g["test"])
    out = {"seeds": list(SEEDS), "resamples": RESAMPLES, "split": split_,
           "held_out": {"issues": len(g["test"]), "lines": len(test_off), "pages": len({r["page"] for r in test_off}),
                        "chars": sum(len(r["ref"]) for r in test_off)},
           "cer": {}, "effects": {}}
    for key in ("test", "train", "val"):
        out["cer"][key] = {"fase9_ctrl": cer(by_issue(official, g[key])),
                           **{m: [cer(part(lines[m], key)[s]) for s in SEEDS] for m in (MODEL, "ftctrl", "ft")}}
    a, b = part(lines[MODEL], "test"), part(lines["ftctrl"], "test")
    e = paired(a, b, SEEDS, RESAMPLES)
    e["ci95_hier"] = hier_ci(a, b, SEEDS, RESAMPLES)
    e["p_perm"] = f16.perm_p(a, b, SEEDS)
    out["effects"]["fth - ftctrl, terbitan ditahan (utama)"] = e
    for key, label in (("train", "terbitan H-latih"), ("val", "terbitan B (validasi)")):
        out["effects"][f"fth - ftctrl, {label}"] = paired(part(lines[MODEL], key), part(lines["ftctrl"], key), SEEDS, RESAMPLES)
    out["effects"]["fth - fase9_ctrl, terbitan ditahan"] = paired(a, {s: test_off for s in SEEDS}, SEEDS, RESAMPLES)
    out["effects"]["ft - ftctrl, terbitan ditahan (deskriptif: ft melihat terbitan itu)"] = paired(part(lines["ft"], "test"), b, SEEDS, RESAMPLES)
    refs = f16.fresh_page_texts()
    pages = lambda name: [r for r in f16.fresh_page_rows(name, refs) if r["issue"] in g["test"]]  # noqa: E731
    pa, pb = {s: pages(f"{MODEL}_s{s}") for s in SEEDS}, {s: pages(f"ftctrl_s{s}") for s in SEEDS}
    out["page_level"] = {"pages": len(pa[SEEDS[0]]), "ref_chars": sum(len(r["ref"]) for r in pa[SEEDS[0]]),
                         "cer": {MODEL: [cer(pa[s]) for s in SEEDS], "ftctrl": [cer(pb[s]) for s in SEEDS], "fase9_ctrl": cer(pages(f16.OFFICIAL))},
                         "fth - ftctrl": {"pages": kc.paired_clusters(pa, pb, "page"), "issues": kc.paired_clusters(pa, pb, "issue")}}
    logs = {}
    for s in SEEDS:
        events = [json.loads(x) for x in (CKPT / f"{MODEL}_s{s}" / "log.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        start = next((x for x in events if x.get("event") == "start"), {})
        logs[f"{MODEL}_s{s}"] = {"device": start.get("device"), "end": next((x for x in events if x.get("event") == "end"), None)}
    out["training"] = logs
    (OUT / "summary_fase20.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    fmt = lambda xs: " / ".join(f"{100 * x:.2f}" for x in xs)  # noqa: E731
    h, c, p = out["held_out"], out["cer"], out["page_level"]
    text = [f"Terbitan ditahan: {h['issues']} terbitan, {h['pages']} halaman segar, {h['lines']} baris kept, {h['chars']} karakter.",
            f"Baris latih fine-tune: {split_['lines']['ft_train_h']} (8 terbitan); validasi tidak berubah (7 terbitan B).", ""]
    for key, label in (("test", "terbitan ditahan"), ("train", "terbitan H-latih"), ("val", "terbitan B")):
        text.append(f"CER tanpa spasi, {label}: resmi {100 * c[key]['fase9_ctrl']:.2f}; fth {fmt(c[key][MODEL])}; ftctrl {fmt(c[key]['ftctrl'])}; ft {fmt(c[key]['ft'])}")
    text += ["", "| selisih | per seed (poin) | rata-rata | SK 95% halaman | terbukti |", "|---|---|---|---|---|"]
    text += [fmt_effect(k, v) for k, v in out["effects"].items()]
    text.append(f"\nUtama: SK hierarkis [{100 * e['ci95_hier'][0]:+.2f}, {100 * e['ci95_hier'][1]:+.2f}]; p permutasi {e['p_perm']:.4f}")
    q = p["fth - ftctrl"]
    text.append(f"CER halaman tanpa penyelaras, {p['pages']} halaman terbitan ditahan: resmi {100 * p['cer']['fase9_ctrl']:.2f}; fth {fmt(p['cer'][MODEL])}; "
                f"ftctrl {fmt(p['cer']['ftctrl'])}; fth - ftctrl {100 * q['pages']['mean_diff']:+.2f}, SK halaman "
                f"[{100 * q['pages']['ci95'][0]:+.2f}, {100 * q['pages']['ci95'][1]:+.2f}], SK terbitan "
                f"[{100 * q['issues']['ci95'][0]:+.2f}, {100 * q['issues']['ci95'][1]:+.2f}], terbukti (halaman): {'ya' if q['pages']['established'] else 'tidak'}")
    (OUT / "summary_fase20.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["split", "train", "read", "analyze", "finish"])
    p.add_argument("--seed", type=int, choices=SEEDS)
    a = p.parse_args(argv)
    if a.command == "train":
        run_train([a.seed] if a.seed else SEEDS)
    elif a.command == "finish":
        import fase20_finish

        fase20_finish.main()
    else:
        {"split": split, "read": run_read, "analyze": analyze}[a.command]()


if __name__ == "__main__":
    main()
