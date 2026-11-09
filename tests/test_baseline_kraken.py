"""Test fase 14: baseline kraken (scripts/baseline_kraken.py). Bagian yang butuh kraken dilewati di venv tanpa kraken."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "scripts"))

import baseline_kraken as bk  # noqa: E402
import eval_kajawen as ek  # noqa: E402
import rep_seeds as rs  # noqa: E402
from src.render import EmptyRender, RenderClipped  # noqa: E402

SPEC = ("[1,120,0,1 Cr3,13,32 Do0.1,2 Mp2,2 Cr3,13,32 Do0.1,2 Mp2,2 Cr3,9,64 Do0.1,2 Mp2,2 Cr3,9,64 Do0.1,2 "
        "S1(1x0)1,3 Lbx200 Do0.1,2 Lbx200 Do0.1,2 Lbx200 Do]")


def test_w4_changes_only_the_third_pooling():
    w4 = bk.w4_spec(SPEC)
    assert w4.count("Mp2,2") == 2 and w4.count("Mp2,1") == 1
    assert w4.index("Mp2,1") > w4.rindex("Mp2,2")  # pooling terakhir
    assert w4.replace("Mp2,1", "Mp2,2") == SPEC
    with pytest.raises(ValueError):
        bk.w4_spec("[1,48,0,1 Cr3,3,32 Mp2,2 Lbx100 Do]")


class Lines:
    """Sumber data palsu: indeks -> perilaku yang diminta."""

    def __init__(self, items):
        self.items = items
        self.calls = []

    def __len__(self):
        return len(self.items)

    def sample(self, idx):
        self.calls.append(idx)
        item = self.items[idx]
        if isinstance(item, Exception):
            raise item
        return item


def dataset(items, cache=False):
    gt = bk.SynthGT(Lines(items), "ab ", cache=cache)
    gt.transforms = lambda img: img  # citra palsu lewat apa adanya
    return gt


def test_failed_render_moves_to_the_next_line():
    pytest.importorskip("kraken")
    gt = dataset([RenderClipped("x"), ("img", "ab"), EmptyRender("y")])
    gt.no_encode()
    assert gt[0] == {"image": "img", "target": "ab"}
    assert gt.source.calls == [0, 1]
    assert gt[2]["image"] == "img"  # memutar ke awal; indeks 0 gagal lagi lalu indeks 1


def test_other_render_failures_are_raised_not_swallowed():
    pytest.importorskip("kraken")
    gt = dataset([RuntimeError("RAQM mati"), ("img", "ab")])
    gt.no_encode()
    with pytest.raises(RuntimeError):
        gt[0]


def test_preprocessing_failure_skips_the_sample_like_kraken():
    pytest.importorskip("kraken")
    gt = dataset([("bad", "ab"), ("good", "a")])
    gt.no_encode()
    gt.transforms = lambda img: 1 / 0 if img == "bad" else img
    assert gt[0] == {"image": "good", "target": "a"}


def test_codec_covers_the_whole_charset_and_targets_are_whitespace_normalized():
    pytest.importorskip("kraken")
    gt = dataset([("img", "  a b ")])
    gt.no_encode()
    assert gt[0]["target"] == "a b"  # jalur teks kraken, tidak mengubah urutan
    gt.encode()
    assert set(gt.codec.c2l) == {"a", "b", " "}  # semua kelas ada walau tidak muncul di sampel
    assert gt[0]["target"].tolist() == gt.codec.encode("a b").tolist()


def test_cache_renders_each_index_once():
    pytest.importorskip("kraken")
    gt = dataset([("img", "ab")], cache=True)
    gt.no_encode()
    assert gt[0] == gt[0]
    assert gt.source.calls == [0]


def test_kraken_checkpoints_reach_the_existing_evaluation(tmp_path, monkeypatch):
    run = tmp_path / "kraken_full_s1"
    run.mkdir()
    (run / "last.safetensors").touch()
    monkeypatch.setattr(rs, "CKPT", tmp_path)
    monkeypatch.setattr(ek, "CKPT", tmp_path)
    assert rs.last_checkpoint("kraken_full_s1") == run / "last.safetensors"
    assert ek.checkpoint("kraken_full_s1") == run / "last.safetensors"
    monkeypatch.setattr(bk, "load_kraken_reader", lambda path, device: ("kraken", path, device))
    monkeypatch.setitem(sys.modules, "baseline_kraken", bk)
    assert rs.load_reader(run / "last.safetensors", "cpu") == ("kraken", run / "last.safetensors", "cpu")


def test_crnn_checkpoint_is_still_preferred_when_both_exist(tmp_path, monkeypatch):
    run = tmp_path / "x"
    run.mkdir()
    (run / "last.pt").touch()
    (run / "last.safetensors").touch()
    monkeypatch.setattr(rs, "CKPT", tmp_path)
    assert rs.last_checkpoint("x") == run / "last.pt"


def test_budget_matches_the_crnn_replication():
    assert bk.BATCH == 32 and bk.BASE_STEPS == 3000 and bk.FULL_STEPS == 3000 and bk.TARGET_CER == 0.005
    assert "--extra-fonts" in rs.FULL and "--extra-fonts" not in rs.BASE  # resep data CRNN dipakai ulang, bukan disalin


def test_each_stage_runs_in_its_own_process_with_the_same_arguments(monkeypatch):
    import json

    calls, trained = [], []
    monkeypatch.setattr(bk.subprocess, "run", lambda cmd, check: calls.append((cmd, check)))
    bk.stage("kraken_base", recipe="base", arch="default", seed=0, steps=3, eval_every=1, init=Path("a/b.safetensors"), target=0.01)
    (cmd, check), = calls
    assert check and cmd[-2] == "_stage"
    assert json.loads(cmd[-1]) == {"name": "kraken_base", "recipe": "base", "arch": "default", "seed": 0, "steps": 3,
                                   "eval_every": 1, "init": "a/b.safetensors", "target": 0.01}
    monkeypatch.setattr(bk, "train", lambda **kw: trained.append(kw))
    bk.main(cmd[-2:])
    assert trained == [json.loads(cmd[-1])]
