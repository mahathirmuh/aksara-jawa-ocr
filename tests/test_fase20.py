"""Fase 20: pembagian terbitan yang ditahan dan resep fine-tune `fth`."""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "scripts"))

import fase16  # noqa: E402
import fase20  # noqa: E402


def fake_rows(n=22):
    return [{"source_id": f"kajawen_19{27 + i // 12}-{1 + i % 12:02d}-10_p{p:02d}"} for i in range(n) for p in (3, 7)]


def test_issue_order_is_the_fase16_shuffle():
    rows = fake_rows()
    issues = sorted({fase16.issue_of(r["source_id"]) for r in rows})
    expect = list(issues)
    random.Random(0).shuffle(expect)
    assert fase20.issue_order(rows) == expect
    assert fase20.issue_order(rows[::-1]) == expect


def test_groups_are_disjoint_and_keep_the_fase16_validation_issues():
    order = fase20.issue_order(fake_rows())
    g = fase20.groups(order)
    assert [len(g[k]) for k in ("train", "test", "val")] == [8, 7, 7]
    assert not set(g["train"]) & set(g["test"]) and not set(g["test"]) & set(g["val"]) and not set(g["train"]) & set(g["val"])
    assert g["val"] == sorted(order[15:]), "validasi = kelompok B fase 16 (7 terbitan terakhir)"
    assert sorted(g["train"] + g["test"]) == sorted(order[:15]), "latih + ditahan = kelompok A fase 16"
    assert g["train"] == sorted(order[:8])


def test_by_issue_filters_lines_on_the_issue_of_their_page():
    rows = [{"page": "kajawen_1927-08-04_p05"}, {"page": "kajawen_1928-01-04_p11"}, {"page": "kajawen_1927-08-04_p09"}]
    assert fase20.by_issue(rows, {"1927-08-04"}) == [rows[0], rows[2]]
    assert fase20.by_issue(rows, set()) == []


def test_training_uses_the_ft_recipe_with_only_the_real_lines_changed(monkeypatch):
    calls = []
    monkeypatch.setattr(fase20, "train", lambda name, args, init, seed: calls.append((name, args, init, seed)))
    monkeypatch.setattr(fase20, "say", lambda *a: None)
    fase20.run_train()
    assert [c[0] for c in calls] == ["fth_s1", "fth_s2", "fth_s3"] and [c[3] for c in calls] == [1, 2, 3]
    for _, args, init, _ in calls:
        assert args[:len(fase16.FT_ARGS)] == fase16.FT_ARGS
        assert args[len(fase16.FT_ARGS):] == ["--real-train", "data/real/kajawen/ft_train_h.tsv"]
        assert init == "out/checkpoints/fase9_ctrl/last_snapshot.pt"
    calls.clear()
    fase20.run_train([2])
    assert [c[0] for c in calls] == ["fth_s2"]


# ----------------------------------------------------------------------------------------------------------------------
# Langkah penutup: kalimat paper dari ringkasan

import copy  # noqa: E402

import pytest  # noqa: E402

import fase20_finish as ff  # noqa: E402


def summary(established=True, page_established=True, device="cpu"):
    eff = {"diff_per_seed": [-0.03, -0.025, -0.031], "mean_diff": -0.0287, "ci95_pages": [-0.033, -0.0248], "established": established}
    return {
        "split": {"lines": {"ft_train_h": 649}},
        "held_out": {"issues": 7, "pages": 13, "lines": 592, "chars": 21095},
        "cer": {k: {"fase9_ctrl": 0.0626, "fth": [0.04, 0.041, 0.039], "ftctrl": [0.0662, 0.062, 0.0644], "ft": [0.0359, 0.0366, 0.034]}
                for k in ("test", "train", "val")},
        "effects": {ff.MAIN: {**eff, "ci95_hier": [-0.0338, -0.0239], "p_perm": 0.0006},
                    "fth - ftctrl, terbitan H-latih": eff, "fth - ftctrl, terbitan B (validasi)": eff, "fth - fase9_ctrl, terbitan ditahan": eff},
        "page_level": {"pages": 14, "cer": {"fase9_ctrl": 0.134, "fth": [0.1, 0.102, 0.1], "ftctrl": [0.139, 0.131, 0.136]},
                       "fth - ftctrl": {"pages": {"mean_diff": -0.0342, "ci95": [-0.0448, -0.0264], "established": page_established},
                                        "issues": {"mean_diff": -0.0342, "ci95": [-0.043, -0.0282], "established": page_established}}},
        "training": {f"fth_s{s}": {"device": device, "end": {"best_cer": 0.06}} for s in (1, 2, 3)},
    }


def test_paper_sentences_follow_the_outcome_and_the_prose_rules():
    yes, no = ff.texts(summary()), ff.texts(summary(False, False))
    assert "is established (95\\% CI [$-3.30$, $-2.48$], hierarchical [$-3.38$, $-2.39$], $p < 0.001$)" in yes["paragraph"]
    assert "keeps its gain on issues of the same magazine" in yes["paragraph"] and "keeps the gain" in yes["limit"]
    assert "is not established" in no["paragraph"] and "per seed $-3.00$, $-2.50$, $-3.10$" in no["paragraph"]
    assert "is therefore not shown" in no["paragraph"] and "not established" in no["limit"] and "not established" in no["concl"]
    assert "which is also established" in yes["paragraph"] and "which is not established either" in no["paragraph"]
    assert "which is not established." in ff.texts(summary(True, False))["paragraph"]
    assert "which is established there" in ff.texts(summary(False, True))["paragraph"]
    assert "649 fine-tuning lines" in yes["paragraph"] and "592 fresh lines" in yes["paragraph"] and "(mean 4.00\\%)" in yes["paragraph"]
    assert "CPU training" in yes["paragraph"] and "CPU training" not in ff.texts(summary(device="cuda"))["paragraph"]
    for t in (yes, no):
        for text in t.values():
            if isinstance(text, str):
                assert ";" not in text and ", and " not in text and "first study" not in text


def test_p_value_and_sign_formatting():
    assert ff.p_text(0.0001) == "$p < 0.001$" and ff.p_text(0.0312) == "$p = 0.031$"
    assert ff.signed(0.0123) == "$+1.23$" and ff.signed(-0.02) == "$-2.00$"


def test_paper_edit_needs_every_anchor_exactly_once_and_is_idempotent(tmp_path, monkeypatch):
    tex = ff.PAPER.read_text(encoding="utf-8")
    if ff.MARK in tex:
        pytest.skip("paper sudah memuat paragraf fase 20")
    paper = tmp_path / "main.tex"
    paper.write_text(tex, encoding="utf-8")
    monkeypatch.setattr(ff, "PAPER", paper)
    for variant in (summary(), summary(False, False)):
        paper.write_text(tex, encoding="utf-8")
        assert ff.edit_paper(copy.deepcopy(variant)) is True
        new = paper.read_text(encoding="utf-8")
        assert ff.MARK in new and ff.OLD_KNEW not in new and ff.OLD_LIMIT not in new and ff.OLD_CONCL not in new
        assert new.index(ff.MARK) < new.index(ff.ANCHOR) and new.count(ff.ANCHOR) == 1
        assert ("Other publications and a Latin reference" in new) == variant["effects"][ff.MAIN]["established"]
        assert ff.edit_paper(variant) is False and paper.read_text(encoding="utf-8") == new
    paper.write_text(tex.replace(ff.OLD_LIMIT, "x"), encoding="utf-8")
    with pytest.raises(AssertionError):
        ff.edit_paper(summary())


def test_notes_entry_goes_under_the_fase20_rule_once(tmp_path, monkeypatch):
    notes = tmp_path / "CLAUDE.md"
    notes.write_text("- **Fase 19:** a\n  b\n- **Fase 20: aturan** c\n  d\n- **Commit** e\n", encoding="utf-8")
    monkeypatch.setattr(ff, "NOTES", notes)
    ff.edit_notes(summary(), {"pages": 19, "overfull": 0})
    lines = notes.read_text(encoding="utf-8").split("\n")
    assert lines[3] == "  d" and lines[4].startswith("  **Hasil fase 20 (") and lines[5] == "- **Commit** e"
    assert "TERBUKTI" in lines[4] and "-2.87 [-3.30; -2.48]" in lines[4] and "PDF 19 halaman" in lines[4]
    ff.edit_notes(summary(), {"pages": 19, "overfull": 0})
    assert notes.read_text(encoding="utf-8").count("**Hasil fase 20 (") == 1


def test_release_copies_the_training_lines_and_adds_one_readme_row(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "data" / "real" / "kajawen").mkdir(parents=True)
    (root / "kajawen-lines" / "data").mkdir(parents=True)
    (root / "data" / "real" / "kajawen" / "ft_train_h.tsv").write_text("image_path\ttext\nimages/a.png\tx\n", encoding="utf-8")
    (root / "kajawen-lines" / "README.md").write_text("| Path | What |\n|---|---|\n| `data/ft_train.tsv` | 1,199 lines |\n| `data/ft_val.tsv` | 660 |\n", encoding="utf-8")
    monkeypatch.setattr(ff, "ROOT", root)
    monkeypatch.setattr(ff, "RELEASE", root / "kajawen-lines")
    s = summary()
    s["split"]["issues"] = {"test": ["1927-08-04", "1927-08-25"]}
    assert ff.release(s) and ff.release(s)
    assert (root / "kajawen-lines" / "data" / "ft_train_h.tsv").read_text(encoding="utf-8").endswith("images/a.png\tx\n")
    lines = (root / "kajawen-lines" / "README.md").read_text(encoding="utf-8").split("\n")
    assert lines[3].startswith("| `data/ft_train_h.tsv` | 649 of those lines") and "1927-08-04, 1927-08-25" in lines[3]
    assert lines[4].startswith("| `data/ft_val.tsv`") and sum("ft_train_h" in x for x in lines) == 1
