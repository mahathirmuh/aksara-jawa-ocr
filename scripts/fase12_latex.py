"""Fase 12: tabel LaTeX (IEEEtran + booktabs, bahasa Inggris) dari ringkasan replikasi, pembanding attention, dan Kajawen.

  python scripts/fase12_latex.py      # -> docs/paper_final/fase12_tables.tex (isinya disalin ke main.tex: Overleaf satu berkas)
"""

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "out" / "rep_seeds"
KJ = ROOT / "out" / "kajawen"
ARM_NAMES = {"full": "Full recipe", "nofonts": "No extra fonts", "notrack": "No syllable gaps", "nostd": "No standard spelling",
             "noscan": "No scan-like augm."}
EFFECT_NAMES = {f"{arm} - full": name for arm, name in ARM_NAMES.items()} | {"attn_full - rep_full": "Attention minus CRNN"}
SEEDS = (1, 2, 3)


def pct(x: float, d: int = 2) -> str:
    return f"{100 * x:.{d}f}"


def signed(x: float, d: int = 2) -> str:
    return f"${100 * x:+.{d}f}$"


def ci_row(cols: int, c, last: bool = False) -> str:
    """Baris kedua: selang kepercayaan kecil di kolom terakhir."""
    cell = f"{{\\scriptsize [{signed(c[0])}, {signed(c[1])}]}}"
    return " & " * (cols - 1) + cell + (r" \\" if last else r" \\[1pt]")


def delta(e: dict) -> str:
    """Selisih rata-rata, dengan tanda bintang bila terbukti (di dalam satu mode matematika)."""
    return f"${100 * e['mean_diff']:+.2f}{'^{\\ast}' if e['established'] else ''}$"


def seeds_table(s: dict) -> str:
    rows = []
    for arm, name in ARM_NAMES.items():
        cer = s["cer"][arm]["cetak"]
        eff = s["factors"].get(arm)
        change = "--" if eff is None else delta(eff)
        rows.append(f"{name} & {' & '.join(pct(x) for x in cer)} & {pct(statistics.mean(cer))} & {change} \\\\")
        if eff is not None:
            rows.append(ci_row(6, eff["ci95_pages"]))
    hw = ", ".join(f"{ARM_NAMES[a].lower()} {pct(statistics.mean(s['cer'][a]['tulisan tangan']))}" for a in ARM_NAMES)
    full = s["cer"]["full"]["cetak"]
    return "\n".join([
        r"\begin{table}[t]",
        r"\caption{Leave-one-factor-out replication: CER (\%) on the 308 printed lines, three seeds per arm}",
        r"\label{tab:seeds}",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Arm & Seed 1 & Seed 2 & Seed 3 & Mean & $\Delta$ \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\columnwidth}\footnotesize",
        r"All arms continue the same base checkpoint for 3,000 steps and differ only in the seed and in one factor of the data "
        r"recipe. $\Delta$: arm minus full recipe, mean of the three seed-wise differences in percentage points, with the 95\% "
        r"bootstrap interval over pages below; $^{\ast}$: established (all three differences share a sign and the interval "
        rf"excludes zero). Standard deviation of the full recipe over seeds: {pct(statistics.stdev(full))} points. Handwritten "
        rf"lines, mean of three seeds: {hw}.",
        r"\end{minipage}",
        r"\end{table}",
    ])


def attn_table(a: dict, synth: dict) -> str:
    rows = []
    for key, name in (("rep_full", "CRNN (BiLSTM, CTC)"), ("attn_full", "Attention enc.--dec.")):
        cer = a["cer"][key]
        syn = [synth[f"{key}_s{s}"]["cer"] for s in SEEDS if f"{key}_s{s}" in synth]
        syn_cell = pct(statistics.mean(syn)) if len(syn) == len(SEEDS) else "--"
        rows.append(f"{name} & {' & '.join(pct(x) for x in cer['cetak'])} & {pct(statistics.mean(cer['cetak']))} & "
                    f"{pct(statistics.mean(a['ned_printed'][key]))} & {syn_cell} \\\\")
    e = a["attn_minus_crnn_printed"]
    all_lines = {k: pct(statistics.mean(a["cer"][k]["semua"])) for k in ("rep_full", "attn_full")}
    return "\n".join([
        r"\begin{table}[t]",
        r"\caption{Two recogniser families trained on identical synthetic data: CER (\%) on the printed lines}",
        r"\label{tab:attn}",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"Model & Seed 1 & Seed 2 & Seed 3 & Mean & NED & Synth. \\",
        r"\midrule",
        *rows,
        r"\midrule",
        rf"\multicolumn{{4}}{{@{{}}l}}{{Attention minus CRNN}} & {delta(e)} & \multicolumn{{2}}{{l@{{}}}}"
        rf"{{\scriptsize [{signed(e['ci95_pages'][0])}, {signed(e['ci95_pages'][1])}]}} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\columnwidth}\footnotesize",
        r"Both models use the same CNN, data pipeline, optimiser, schedule and number of steps (base recipe, then 3,000 steps "
        r"of the full recipe from their own base model). NED: printed lines, mean of three seeds. Synth.: single-line CER on "
        r"200 clean synthetic validation lines, mean of three seeds. $^{\ast}$: all three seed differences share a sign and the "
        rf"95\% page-bootstrap interval excludes zero. All 745 lines: CRNN {all_lines['rep_full']}\%, attention "
        rf"{all_lines['attn_full']}\% (the attention model repeats syllables on many handwritten lines).",
        r"\end{minipage}",
        r"\end{table}",
    ])


def kajawen_table(k: dict) -> str:
    m = k["models"]
    rows = []
    if "fase9_ctrl" in m:
        o = m["fase9_ctrl"]
        rows.append(f"Official model & {pct(o['cer'])} & {{\\scriptsize [{pct(o['ci95_pages'][0])}, {pct(o['ci95_pages'][1])}]}} & "
                    f"{pct(o['ned'])} \\\\")
    for prefix, name in (("rep_full_s", "Full recipe, 3 seeds"), ("attn_full_s", "Attention, 3 seeds")):
        runs = [m[f"{prefix}{s}"] for s in SEEDS if f"{prefix}{s}" in m]
        if len(runs) == len(SEEDS):
            cers = [r["cer"] for r in runs]
            rows.append(f"{name} & {pct(statistics.mean(cers))} & {{\\scriptsize SD {pct(statistics.stdev(cers))}}} & "
                        f"{pct(statistics.mean(r['ned'] for r in runs))} \\\\")
    for arm in ("nofonts", "notrack", "nostd", "noscan"):
        runs = [m[f"rep_{arm}_s{s}"] for s in SEEDS if f"rep_{arm}_s{s}" in m]
        if len(runs) == len(SEEDS):
            cers = [r["cer"] for r in runs]
            rows.append(f"\\quad {ARM_NAMES[arm]} & {pct(statistics.mean(cers))} & {{\\scriptsize SD {pct(statistics.stdev(cers))}}} & "
                        f"{pct(statistics.mean(r['ned'] for r in runs))} \\\\")
    eff_rows = []
    for name, e in k["effects"].items():
        eff_rows.append(f"{EFFECT_NAMES.get(name, name)} & {delta(e)} & "
                        f"{{\\scriptsize [{signed(e['ci95_pages'][0])}, {signed(e['ci95_pages'][1])}]}} & \\\\")
    d = k["data"]
    literal = ""
    lit = {arm: [m[f"rep_{arm}_s{s}"]["cer_literal"] for s in SEEDS if f"rep_{arm}_s{s}" in m] for arm in ("full", "notrack")}
    if all(len(v) == len(SEEDS) for v in lit.values()):
        literal = (rf" With spaces counted, the arm without syllable gaps reaches {pct(statistics.mean(lit['notrack']))}\%"
                   rf" against {pct(statistics.mean(lit['full']))}\% for the full recipe (spurious spaces between syllables).")
    return "\n".join([
        r"\begin{table}[t]",
        r"\caption{Fresh printed test set (\emph{Kajawen}, 1927--1928): CER (\%) with spaces removed from the output}",
        r"\label{tab:kajawen}",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lrlr@{}}",
        r"\toprule",
        r"Model & CER & & NED \\",
        r"\midrule",
        *rows,
        r"\midrule",
        r"\multicolumn{4}{@{}l}{Differences, percentage points, mean over seeds} \\",
        *eff_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\columnwidth}\footnotesize",
        rf"{d['counts']['kept']:,} lines, {d['kept_pages']} pages from 22 issues, {d['chars']:,} characters; every model read "
        r"the set once. Official model: 95\% page-bootstrap interval in brackets. Arms without a factor: CRNN, same design as "
        r"Table~\ref{tab:seeds}. Differences: arm minus full recipe, or attention minus CRNN, with 95\% page-bootstrap "
        r"interval; $^{\ast}$: all three seed differences share a sign and the interval excludes zero." + literal,
        r"\end{minipage}",
        r"\end{table}",
    ])


def main() -> None:
    parts = []
    if (REP / "summary.json").exists():
        parts.append(seeds_table(json.loads((REP / "summary.json").read_text(encoding="utf-8"))))
    if (REP / "summary_attn.json").exists():
        synth_path = REP / "synthetic_single_line.json"
        synth = json.loads(synth_path.read_text(encoding="utf-8")) if synth_path.exists() else {}
        parts.append(attn_table(json.loads((REP / "summary_attn.json").read_text(encoding="utf-8")), synth))
    if (KJ / "summary.json").exists():
        parts.append(kajawen_table(json.loads((KJ / "summary.json").read_text(encoding="utf-8"))))
    out = ROOT / "docs" / "paper_final" / "fase12_tables.tex"
    out.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
