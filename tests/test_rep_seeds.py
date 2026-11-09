"""Fase 15: lengan baru berbeda dari resep penuh hanya pada hal yang direncanakan (aturan di CLAUDE.md)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "scripts"))

import rep_seeds as rs  # noqa: E402


def test_nodrop_changes_only_the_space_removal():
    nodrop = rs.ARMS_F15["nodrop"]
    i = rs.FULL.index("--drop-space-prob")
    assert rs.FULL[i + 1] != "0" and nodrop[i + 1] == "0"
    assert nodrop[:i + 1] + nodrop[i + 2:] == rs.FULL[:i + 1] + rs.FULL[i + 2:]


def test_bare_keeps_the_budget_and_drops_every_ingredient():
    for flag in ("--train-lines", "--lr", "--steps", "--eval-every"):
        assert rs.BARE[rs.BARE.index(flag) + 1] == rs.FULL[rs.FULL.index(flag) + 1]
    for flag in ("--augment", "--drop-space-prob", "--track-prob", "--standard-prob", "--font-fixes", "--extra-fonts"):
        assert flag not in rs.BARE
