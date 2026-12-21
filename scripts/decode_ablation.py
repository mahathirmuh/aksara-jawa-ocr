"""Fase 15 (review v3): dari mana perolehan beam + LM berasal, pada checkpoint resmi dan baris nyata yang sama.

Empat cara membaca: greedy, beam 16 tanpa LM, beam + LM ejaan korpus (bobot dari dev: out/review/beam_fase9_ctrl_o5.json, keluaran scripts/beam_eval.py), beam + LM ejaan
baku (bobot resmi src/serve.py). Selisih CER terhadap greedy pada 308 baris cetak dan 745 baris, SK 95% bootstrap halaman.

  python scripts/decode_ablation.py     # -> out/review/decode_ablation.json (tanpa teks label)
"""

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "scripts"))

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

from eval_slant import kind  # noqa: E402
from src.beam import greedy_ids, line_log_probs, prefix_beam_search  # noqa: E402
from src.charlm import CharLM  # noqa: E402
from src.infer import load_checkpoint  # noqa: E402
from src.tokenizer import nfc  # noqa: E402

CHECKPOINT = ROOT / "out" / "checkpoints" / "fase9_ctrl" / "last_snapshot.pt"
LABELS = ROOT / "data" / "real" / "nusaaksara" / "labels.tsv"
LM_CORPUS = ROOT / "data" / "charlm" / "o5_n300000_ds0.5.pkl"
LM_STANDARD = ROOT / "data" / "charlm" / "o5_n300000_ds0.5_std0.5.pkl"
OUT = ROOT / "out" / "review" / "decode_ablation.json"
ALPHA_STD, BETA_STD = 0.25, 0.5
WIDTH = 16
RESAMPLES = 10_000


def bootstrap(pages: dict, cond: str, base: str = "greedy", seed: int = 0) -> tuple[float, float]:
    """SK 95% selisih CER gabungan cond - base, halaman diresampel."""
    names, rng, boots = sorted(pages), random.Random(seed), []
    for _ in range(RESAMPLES):
        draw = rng.choices(names, k=len(names))
        chars = sum(pages[p]["chars"] for p in draw)
        boots.append((sum(pages[p][cond] for p in draw) - sum(pages[p][base] for p in draw)) / chars)
    boots.sort()
    return boots[int(0.025 * RESAMPLES)], boots[int(0.975 * RESAMPLES) - 1]


def main() -> None:
    torch.set_num_threads(4)
    chosen = json.loads((ROOT / "out" / "review" / "beam_fase9_ctrl_o5.json").read_text(encoding="utf-8"))["dev"]["chosen"]
    model, tok = load_checkpoint(CHECKPOINT, "cpu")
    lm_c, lm_s = CharLM.load(LM_CORPUS), CharLM.load(LM_STANDARD)
    decoders = {"greedy": lambda lp: greedy_ids(lp),
                "beam_no_lm": lambda lp: prefix_beam_search(lp, tok.charset, None, 0.0, 0.0, WIDTH),
                "beam_lm_corpus": lambda lp: prefix_beam_search(lp, tok.charset, lm_c, chosen["alpha"], chosen["beta"], WIDTH),
                "beam_lm_standard": lambda lp: prefix_beam_search(lp, tok.charset, lm_s, ALPHA_STD, BETA_STD, WIDTH)}
    with LABELS.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    tallies: dict = {"printed": {}, "all": {}}
    for row in rows:
        ref = nfc(row["text"])
        lp = line_log_probs(Image.open(LABELS.parent / row["image_path"]), model)
        hyps = {n: nfc(tok.to_logical(tok.decode(fn(lp)))) for n, fn in decoders.items()}
        for group in ("printed", "all") if kind(row["source_id"]) == "cetak" else ("all",):
            page = tallies[group].setdefault(row["source_id"], {"chars": 0, **{n: 0 for n in decoders}})
            page["chars"] += len(ref)
            for n, hyp in hyps.items():
                page[n] += Levenshtein.distance(ref, hyp)
    out: dict = {"checkpoint": str(CHECKPOINT.relative_to(ROOT)), "beam_width": WIDTH, "resamples": RESAMPLES,
                 "weights": {"beam_no_lm": [0.0, 0.0], "beam_lm_corpus": [chosen["alpha"], chosen["beta"]],
                             "beam_lm_standard": [ALPHA_STD, BETA_STD]}}
    for group, pages in tallies.items():
        chars = sum(p["chars"] for p in pages.values())
        cer = {n: sum(p[n] for p in pages.values()) / chars for n in decoders}
        out[group] = {"lines_chars": chars, "pages": len(pages), "cer": cer,
                      "delta": {n: {"points": 100 * (cer[n] - cer["greedy"]), "ci95": [100 * x for x in bootstrap(pages, n)]}
                                for n in decoders if n != "greedy"}}
    assert round(100 * out["printed"]["cer"]["greedy"], 2) == 12.34, out["printed"]["cer"]
    assert round(100 * out["all"]["cer"]["greedy"], 2) == 20.31, out["all"]["cer"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
