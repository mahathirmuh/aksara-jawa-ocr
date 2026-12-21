"""Test fase 13: ablasi urutan logis (src.train --logical-order). Bawaannya tetap urutan visual (CLAUDE.md invariant 7)."""

from pathlib import Path

import pytest
import torch

from src import train
from src.dataset import TRAIN_FONTS, SyntheticLines
from src.decode import greedy_decode
from src.tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
NOTO = str(TRAIN_FONTS[0])
TALING = "ꦺ"
LINE = "ꦏꦺꦴꦠ ꦱꦺꦤꦶ"  # kota seni: taling-tarung dan taling, keduanya digambar di kiri aksara dasar


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return Tokenizer.load(ROOT / "data" / "tokenizer.json")


class Stub:
    def state_dict(self) -> dict:
        return {}


def test_visual_order_is_still_the_default(tok):
    args = train.parse_args(["--run", "x"])
    assert args.logical_order is False
    assert train.run_tokenizer(args, tok) is tok
    assert tok.to_visual(LINE).startswith(TALING)  # taling dipindah ke depan aksara dasarnya


def test_logical_tokenizer_keeps_unicode_order_both_ways(tok):
    logical = train.run_tokenizer(train.parse_args(["--run", "x", "--logical-order"]), tok)
    assert logical.charset == tok.charset and logical.n_classes == tok.n_classes
    assert logical.reorder == {} and logical.prebase == frozenset()
    assert logical.to_visual(LINE) == LINE == logical.to_logical(LINE)
    assert tok.to_visual(LINE) != LINE  # kontrol: tokenizer biasa memang me-reorder baris ini


def test_targets_follow_the_order_of_the_run(tok):
    logical = Tokenizer(tok.charset, {})
    for t, expect in ((tok, tok.to_visual(LINE)), (logical, LINE)):
        item = SyntheticLines([LINE], t, [NOTO], deterministic=True, seed=0)[0]
        assert item is not None
        assert t.decode(item[1].tolist()) == expect


def test_logical_checkpoint_carries_an_empty_reorder_table(tok):
    """src.infer membangun tokenizer dari checkpoint; tabel kosong = keluaran dibaca tanpa reorder."""
    args = train.parse_args(["--run", "x", "--logical-order"])
    logical = train.run_tokenizer(args, tok)
    saved = train.checkpoint_payload(Stub(), Stub(), Stub(), 0, 1.0, args, (32,), logical)["tokenizer"]
    assert saved["reorder"] == {}
    loaded = Tokenizer([chr(int(cp[2:], 16)) for cp in saved["charset"]], saved["reorder"])
    assert loaded.to_logical(LINE) == LINE
    visual = train.checkpoint_payload(Stub(), Stub(), Stub(), 0, 1.0, train.parse_args(["--run", "x"]), (32,), tok)
    assert visual["tokenizer"]["reorder"]  # run bawaan tetap menyimpan tabel reorder


def emitting(ids: list[int], n_classes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Logits satu-panas yang memancarkan `ids`; tiap karakter diikuti blank supaya collapse CTC tidak menggabungkannya."""
    seq = [i for c in ids for i in (c, 0)]
    logits = torch.full((1, len(seq), n_classes), -10.0)
    logits[0, torch.arange(len(seq)), torch.tensor(seq)] = 10.0
    return logits, torch.tensor([len(seq)])


def test_greedy_decoding_follows_the_order_of_the_checkpoint(tok):
    logical = Tokenizer(tok.charset, {})
    visual_out = emitting(tok.encode(tok.to_visual(LINE)), tok.n_classes)
    assert greedy_decode(*emitting(logical.encode(LINE), tok.n_classes), logical) == [LINE]
    assert greedy_decode(*visual_out, tok) == [LINE]
    # Tanpa tabel reorder, keluaran berurutan visual tidak dikembalikan ke urutan logis.
    assert greedy_decode(*visual_out, logical) == [tok.to_visual(LINE)] != [LINE]


def test_checkpoint_order_is_read_from_its_reorder_table(tok):
    assert train.checkpoint_order({"tokenizer": {"reorder": {k: list(v) for k, v in tok.reorder.items()}}}) == "visual"
    assert train.checkpoint_order({"tokenizer": {"reorder": {}}}) == "logical"
    assert train.checkpoint_order({}) == "visual"  # checkpoint tanpa tokenizer: urutan visual seperti semua run lama


def test_runs_cannot_mix_orders():
    visual, logical = {"tokenizer": {"reorder": {"L A9BA": [1, 0]}}}, {"tokenizer": {"reorder": {}}}
    train.check_order(train.parse_args(["--run", "x"]), visual, "--init")
    train.check_order(train.parse_args(["--run", "x", "--logical-order"]), logical, "--init")
    with pytest.raises(SystemExit, match="--init: checkpoint dilatih dengan urutan visual"):
        train.check_order(train.parse_args(["--run", "x", "--logical-order"]), visual, "--init")
    with pytest.raises(SystemExit, match="--resume: checkpoint dilatih dengan urutan logis"):
        train.check_order(train.parse_args(["--run", "x"]), logical, "--resume")


def test_start_record_names_the_order():
    record = train.start_record(train.parse_args(["--run", "x", "--logical-order"]), 0, 1, "cpu")
    assert record["args"]["logical_order"] is True
