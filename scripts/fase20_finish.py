"""Fase 20, langkah penutup: hasil `summary_fase20.json` masuk paper v4 dan CLAUDE.md, PDF dibangun ulang.

Dijalankan oleh rantai `scripts/run_fase20.sh` tanpa orang, jadi kedua kemungkinan hasil (terbukti / tidak terbukti)
sudah ditulis di sini SEBELUM ada angka, mengikuti aturan fase 20 di CLAUDE.md. Tiap penggantian teks wajib menemukan
kalimat asalnya tepat sekali. Aman dijalankan ulang: paper yang sudah memuat paragrafnya tidak diubah lagi.
"""

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs" / "paper_v4" / "main.tex"
SUMMARY = ROOT / "out" / "rep_seeds" / "summary_fase20.json"
NOTES = ROOT / "CLAUDE.md"
RELEASE = ROOT / "kajawen-lines"
MARK = "% fase20: terbitan yang ditahan"
MAIN = "fth - ftctrl, terbitan ditahan (utama)"

OLD_KNEW = ("The result holds for new pages of issues that the experiment already knew and says nothing yet about a new issue, "
            "publication or typeface.")
NEW_KNEW = ("The result holds for new pages of issues that the experiment already knew. A repetition with seven issues held out "
            "entirely follows below.")
OLD_LIMIT = ("The fresh set holds out pages and not issues: all 22 issues supplied fine-tuning lines or the lines that selected the "
             "checkpoints, so generalization to an unseen issue, publication or typeface is untested, apart from the transfer to "
             "NusaAksara, which is development data.")
OLD_CONCL = "All of this concerns new pages of issues that supplied fine-tuning or validation lines, and labels that follow the aligner or its drafts."
OLD_FUTURE = ("\\textbf{Unseen issues and a Latin reference.} A test on issues, publications and typefaces",
              "\\textbf{Other publications and a Latin reference.} A test on publications and typefaces")
ANCHOR = "Three cautions apply."


def pct(x: float) -> str:
    return f"{100 * x:.2f}"


def signed(x: float) -> str:
    return f"${100 * x:+.2f}$"


def interval(ci) -> str:
    return f"[{signed(ci[0])}, {signed(ci[1])}]"


def listing(values) -> str:
    v = [pct(x) + "\\%" for x in values]
    return f"{v[0]}, {v[1]} and {v[2]}"


def p_text(p: float) -> str:
    return "$p < 0.001$" if p < 0.001 else f"$p = {p:.3f}$"


def texts(s: dict) -> dict:
    """Kalimat paper dari ringkasan. Dua varian: titik akhir utama terbukti atau tidak (aturan fase 20)."""
    h, c, e, pg = s["held_out"], s["cer"]["test"], s["effects"][MAIN], s["page_level"]
    fth, ctrl = c["fth"], c["ftctrl"]
    ok = bool(e["established"])
    q = pg["fth - ftctrl"]["pages"]
    devices = {v.get("device") for v in s.get("training", {}).values()}
    para = [
        MARK,
        "All 22 issues supplied fine-tuning or validation lines in that experiment, so this research repeated the fine-tuning with "
        "seven issues held out entirely, under rules fixed before any of its numbers existed.",
        f"The random issue order of the first split was reused. Eight issues supplied {s['split']['lines']['ft_train_h']:,} fine-tuning "
        "lines, the seven validation issues stayed as they were and the remaining seven issues gave no line to training or to "
        "checkpoint selection.",
        "Each of the three new models read the fresh crops once.",
        f"On the {h['lines']:,} fresh lines of the held-out issues ({h['pages']} pages) the three seeds reach {listing(fth)} "
        f"(mean {pct(statistics.mean(fth))}\\%) against {listing(ctrl)} for the same controls (mean {pct(statistics.mean(ctrl))}\\%).",
    ]
    if ok:
        para.append(f"The difference of {signed(e['mean_diff'])} points is established (95\\% CI {interval(e['ci95_pages'])}, hierarchical "
                    f"{interval(e['ci95_hier'])}, {p_text(e['p_perm'])}).")
    else:
        per_seed = ", ".join(signed(x) for x in e["diff_per_seed"])
        para.append(f"The difference of {signed(e['mean_diff'])} points is not established (95\\% CI {interval(e['ci95_pages'])}, hierarchical "
                    f"{interval(e['ci95_hier'])}, {p_text(e['p_perm'])}, per seed {per_seed}).")
    status = {(True, True): "which is also established", (True, False): "which is not established",
              (False, True): "which is established there", (False, False): "which is not established either"}[ok, bool(q["established"])]
    para.append(f"Over the whole pages of those issues without the aligner the difference is {signed(q['mean_diff'])} points "
                f"({interval(q['ci95'])} over {pg['pages']} pages), {status}.")
    if ok:
        para.append("Fine-tuning therefore keeps its gain on issues of the same magazine that contributed nothing.")
    else:
        para.append("For issues that contributed nothing, the gain from fine-tuning is therefore not shown.")
    caveat = "With about half as many real lines as the first models"
    if devices == {"cpu"}:
        caveat += " and with CPU training against GPU training for the controls"
    para.append(caveat + ", the size of the difference is not comparable with $-2.97$ points. Seven models, none of them selected from those "
                "readings, had already read the fresh pages.")
    if ok:
        limit = ("The fresh set holds out pages and not issues. A repetition with seven issues held out from training and checkpoint "
                 "selection keeps the gain (Section~\\ref{sec:finetune}). Those issues belong to the same magazine, so generalization "
                 "to another publication or typeface is untested, apart from the transfer to NusaAksara, which is development data.")
        concl = (f"On seven issues held out from training and checkpoint selection the gain is {signed(e['mean_diff'])} points with about "
                 "half the real lines. All of this concerns one magazine and labels that follow the aligner or its drafts.")
    else:
        limit = ("The fresh set holds out pages and not issues. In a repetition with seven issues held out from training and checkpoint "
                 "selection the gain is not established (Section~\\ref{sec:finetune}), so generalization to an unseen issue, publication "
                 "or typeface is unsupported, apart from the transfer to NusaAksara, which is development data.")
        concl = (f"On seven issues held out from training and checkpoint selection the gain ({signed(e['mean_diff'])} points) is not "
                 "established. All of this concerns one magazine and labels that follow the aligner or its drafts.")
    return {"paragraph": para[0] + "\n" + " ".join(para[1:]), "limit": limit, "concl": concl, "established": ok}


def swap(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, f"kalimat asal harus ada tepat sekali ({text.count(old)}): {old[:70]}"
    return text.replace(old, new)


def edit_paper(s: dict) -> bool:
    tex = PAPER.read_text(encoding="utf-8")
    if MARK in tex:
        print("paper sudah memuat paragraf fase 20, tidak diubah")
        return False
    t = texts(s)
    tex = swap(tex, OLD_KNEW, NEW_KNEW)
    tex = swap(tex, ANCHOR, t["paragraph"] + "\n\n" + ANCHOR)
    tex = swap(tex, OLD_LIMIT, t["limit"])
    tex = swap(tex, OLD_CONCL, t["concl"])
    if t["established"]:
        tex = swap(tex, *OLD_FUTURE)
    PAPER.write_text(tex, encoding="utf-8")
    return True


def build_pdf() -> dict:
    env = {**os.environ, "XDG_CACHE_HOME": str(ROOT / ".tools" / "cache")}
    r = subprocess.run([str(ROOT / ".tools" / "tectonic" / "tectonic"), "--outdir", str(PAPER.parent), str(PAPER)],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    log = r.stdout + r.stderr
    info = subprocess.run(["pdfinfo", str(PAPER.with_suffix(".pdf"))], capture_output=True, text=True).stdout
    pages = next((int(x.split()[1]) for x in info.splitlines() if x.startswith("Pages:")), None)
    return {"exit": r.returncode, "pages": pages, "overfull": log.count("Overfull"), "undefined": log.count("undefined"),
            "tail": log.strip().splitlines()[-3:]}


def note(s: dict, pdf: dict) -> str:
    """Butir hasil untuk CLAUDE.md (ditulis mesin; diperiksa ulang orang atau Claude sesudahnya)."""
    h, c, e, pg = s["held_out"], s["cer"], s["effects"], s["page_level"]
    f = lambda xs: " / ".join(pct(x) for x in xs)  # noqa: E731
    ci = lambda v: f"[{100 * v[0]:+.2f}; {100 * v[1]:+.2f}]"  # noqa: E731
    m = e[MAIN]
    eff = lambda k: f"{100 * e[k]['mean_diff']:+.2f} {ci(e[k]['ci95_pages'])} ({'terbukti' if e[k]['established'] else 'tidak terbukti'})"  # noqa: E731
    q = pg["fth - ftctrl"]
    best = {k: (v.get("end") or {}).get("best_cer") for k, v in s.get("training", {}).items()}
    return (
        f"  **Hasil fase 20 ({time.strftime('%Y-%m-%d %H:%M')}; `out/rep_seeds/summary_fase20.{{json,md}}`; butir ini ditulis otomatis oleh "
        "`scripts/fase20_finish.py` di akhir rantai tanpa orang; set segar kini 10 pembacaan, NusaAksara tidak dibaca).** "
        f"Baris latih nyata {s['split']['lines']['ft_train_h']} (8 terbitan). Terbitan ditahan: {h['issues']} terbitan, {h['pages']} halaman segar, "
        f"{h['lines']} baris kept, {h['chars']} karakter. CER tanpa spasi di terbitan ditahan: resmi {pct(c['test']['fase9_ctrl'])}%; `fth` {f(c['test']['fth'])}% "
        f"(rata-rata {pct(statistics.mean(c['test']['fth']))}); `ftctrl` {f(c['test']['ftctrl'])}% ({pct(statistics.mean(c['test']['ftctrl']))}); `ft` fase 16 "
        f"{f(c['test']['ft'])}% (deskriptif). **Titik akhir utama `fth` - `ftctrl` {100 * m['mean_diff']:+.2f} {ci(m['ci95_pages'])}, per seed "
        f"{' / '.join(f'{100 * x:+.2f}' for x in m['diff_per_seed'])}, hierarkis {ci(m['ci95_hier'])}, p permutasi {m['p_perm']:.4f} -> "
        f"{'TERBUKTI' if m['established'] else 'TIDAK terbukti'}.** Sekunder: terbitan H-latih {eff('fth - ftctrl, terbitan H-latih')}; terbitan B "
        f"{eff('fth - ftctrl, terbitan B (validasi)')}; `fth` - resmi di terbitan ditahan {eff('fth - fase9_ctrl, terbitan ditahan')}; CER halaman tanpa "
        f"penyelaras ({pg['pages']} halaman terbitan ditahan): resmi {pct(pg['cer']['fase9_ctrl'])}%, `fth` {f(pg['cer']['fth'])}%, `ftctrl` {f(pg['cer']['ftctrl'])}%, "
        f"selisih {100 * q['pages']['mean_diff']:+.2f}, SK halaman {ci(q['pages']['ci95'])}, SK terbitan {ci(q['issues']['ci95'])} "
        f"({'terbukti' if q['pages']['established'] else 'tidak terbukti'} atas halaman). CER val nyata terbaik tiap `fth`: {best}. "
        "Batasan: `fth` dilatih di CPU dan `ftctrl` di GPU, baris nyata separuh `ft`, satu majalah, satu penyelaras label, set segar sudah dibaca tujuh model. "
        f"Paper v4: paragraf baru di \"Fresh Test Set and Fine-Tuning on Real Lines\", kalimat batasan, butir kesimpulan{', judul arah riset' if m['established'] else ''}; "
        f"abstrak \"Most earlier studies\"; PDF {pdf.get('pages')} halaman (overfull di log: {pdf.get('overfull')}). Angka resmi tidak berubah. "
        "Belum: bagian notebook untuk fase 20 (`build_nb.py` tidak diubah), `kajawen-lines/data/ft_train_h.tsv` dirilis tetapi bacaan `fth` belum masuk `kajawen-lines/predictions`, model `fth` tidak dirilis."
    )


def edit_notes(s: dict, pdf: dict) -> None:
    text = NOTES.read_text(encoding="utf-8")
    if "**Hasil fase 20 (" in text:
        return
    lines = text.split("\n")
    at = next(i for i, x in enumerate(lines) if x.startswith("- **Fase 20:"))
    end = at + 1
    while end < len(lines) and lines[end].startswith("  "):
        end += 1
    lines.insert(end, note(s, pdf))
    NOTES.write_text("\n".join(lines), encoding="utf-8")


def release(s: dict) -> bool:
    """Baris fine-tune percobaan ini ikut rilis Kajawen (label sama dengan `data/ft_train.tsv`, hanya 8 terbitan)."""
    src, dst = ROOT / "data" / "real" / "kajawen" / "ft_train_h.tsv", RELEASE / "data" / "ft_train_h.tsv"
    if not src.exists():
        return False
    dst.write_bytes(src.read_bytes())
    readme = RELEASE / "README.md"
    text = readme.read_text(encoding="utf-8")
    if "`data/ft_train_h.tsv`" not in text:
        row = next(x for x in text.split("\n") if x.startswith("| `data/ft_train.tsv` |"))
        n, g = s["split"]["lines"]["ft_train_h"], s["split"]["issues"]
        extra = (f"| `data/ft_train_h.tsv` | {n:,} of those lines, from eight of the 15 issues: the fine-tuning lines of the held-out-issue "
                 f"experiment, in which seven issues ({', '.join(g['test'])}) give no line to training or to checkpoint selection |")
        readme.write_text(swap(text, row, row + "\n" + extra), encoding="utf-8")
    return True


def main() -> None:
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    changed = edit_paper(s)
    pdf = build_pdf()
    print("paper diubah:", changed, "| PDF:", json.dumps(pdf, ensure_ascii=False))
    edit_notes(s, pdf)
    release(s)
    (ROOT / "out" / "rep_seeds" / "fase20_finish.json").write_text(json.dumps({"paper_changed": changed, "pdf": pdf}, indent=1), encoding="utf-8")
    if pdf["exit"]:
        sys.exit("PDF gagal dibangun")


if __name__ == "__main__":
    main()
