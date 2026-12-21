"""Fase 12: CER inferensi SATU BARIS pada baris val sintetis bersih (font inti, citra sama dengan val training).

Diagnostik pembanding keluarga lain: apakah model attention sudah terlatih pada data sintetis, terlepas dari celah
domain ke cetakan nyata. CRNN dan attention dibaca dengan praproses yang sama (`to_tensor`, tanpa padding batch).

  python scripts/synth_single_line.py --lines 200 rep_full_s1 attn_full_s1 ...   # -> out/rep_seeds/synthetic_single_line.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import train as T  # noqa: E402
from src.decode import cer, greedy_decode  # noqa: E402
from src.infer import load_checkpoint  # noqa: E402
from src.seq2seq import load_attn, strip  # noqa: E402
from src.tokenizer import TOKENIZER_PATH, Tokenizer, nfc  # noqa: E402

OUT = ROOT / "out" / "rep_seeds" / "synthetic_single_line.json"


@torch.no_grad()
def read_all(run: str, items) -> list[str]:
    """Bacaan greedy tiap citra. Referensi TIDAK dihitung dengan tokenizer checkpoint: checkpoint urutan logis (fase 13)
    membawa tabel reorder kosong, sedangkan target `items` dikodekan dengan tokenizer bawaan (urutan visual)."""
    path = ROOT / "out" / "checkpoints" / run / "last.pt"
    config = torch.load(path, map_location="cpu", weights_only=False)["model_config"]
    hyps = []
    if config.get("arch") == "attn":
        model, tok = load_attn(path, "cpu")
        for x, _ in items:
            hyps.append(nfc(tok.decode(strip(model.greedy(x.unsqueeze(0))[0].tolist(), model.eos, model.n_chars))))
    else:
        model, tok = load_checkpoint(path, "cpu")
        for x, _ in items:
            logits = model(x.unsqueeze(0))
            hyps.append(greedy_decode(logits, torch.tensor([logits.shape[1]]), tok)[0])
    return hyps


def references(items, tok: Tokenizer) -> list[str]:
    """Teks logis tiap target, dengan tokenizer yang mengodekannya."""
    return [nfc(tok.to_logical(tok.decode(y.tolist()))) for _, y in items]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--lines", type=int, default=200)
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    tok = Tokenizer.load(TOKENIZER_PATH)
    _, val = T.build_datasets(T.parse_args(["--val-lines", str(a.lines)]), tok)
    items = [it for it in (val[i] for i in range(len(val))) if it is not None]
    refs = references(items, tok)
    report = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for run in a.runs:
        hyps = read_all(run, items)
        report[run] = {"lines": len(refs), "cer": cer(refs, hyps), "exact": sum(r == h for r, h in zip(refs, hyps)),
                       "runaway": sum(len(h) > 1.5 * len(r) for r, h in zip(refs, hyps))}
        print(run, report[run], flush=True)
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
