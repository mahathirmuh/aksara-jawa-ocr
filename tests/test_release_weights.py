"""Berkas rilis bobot (scripts/release_weights.py): hanya isi yang sudah diperiksa, tanpa keadaan pengoptimal."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import release_weights as rw  # noqa: E402


def checkpoint() -> dict:
    return {"model": {"w": torch.ones(2)}, "optimizer": {"state": 1}, "scheduler": {"last": 2}, "step": 7, "best_cer": 0.1,
            "args": {"run": "x"}, "model_config": {"hidden": 4}, "tokenizer": {"charset": ["U+A98F"], "reorder": {}}}


def test_slim_keeps_what_inference_needs_and_drops_training_state():
    out = rw.slim(checkpoint())
    assert tuple(out) == rw.KEEP and "optimizer" not in out and "scheduler" not in out
    assert torch.equal(out["model"]["w"], torch.ones(2)) and out["step"] == 7 and out["args"] == {"run": "x"}


def test_slim_refuses_keys_nobody_looked_at():
    extra = checkpoint() | {"notes": "jalur lokal"}
    with pytest.raises(ValueError, match="notes"):
        rw.slim(extra)


def test_released_file_matches_its_checksum_and_loads():
    if not rw.TARGET.exists():
        pytest.skip("bobot rilis tidak ada di mesin ini")
    listed = (rw.TARGET.parent / "SHA256SUMS").read_text(encoding="utf-8").split()
    assert listed == [rw.sha256(rw.TARGET), rw.TARGET.name]
    from src.infer import load_checkpoint

    model, tokenizer = load_checkpoint(rw.TARGET)
    assert sum(p.numel() for p in model.parameters()) == 4_590_909 and len(tokenizer.charset) == 92
    assert set(torch.load(rw.TARGET, map_location="cpu", weights_only=True)) == set(rw.KEEP)
