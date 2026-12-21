"""Notebook ikut git, jadi keluarannya tidak boleh memuat citra atau label NusaAksara (lisensi non-komersial, HANYA test)."""

import base64
import csv
import hashlib
import io
import re
import unicodedata
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "aksara_ocr.ipynb"
LABELS = ROOT / "data" / "real" / "nusaaksara" / "labels.tsv"


def real_rows() -> list[dict]:
    if not LABELS.exists():
        pytest.skip("data NusaAksara tidak ada di mesin ini")
    with LABELS.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def digest(img: Image.Image) -> str:
    pixels = np.asarray(img)
    return hashlib.sha1(repr(pixels.shape).encode() + pixels.tobytes()).hexdigest()


def test_notebook_shows_no_nusaaksara_examples_by_default():
    assert "SHOW_NUSAAKSARA = False" in (ROOT / "notebooks" / "build_nb.py").read_text(encoding="utf-8")
    if NOTEBOOK.exists():
        assert "SHOW_NUSAAKSARA = False" in NOTEBOOK.read_text(encoding="utf-8")


def test_notebook_output_has_no_nusaaksara_label_or_file_name():
    if not NOTEBOOK.exists():
        pytest.skip("notebook belum dibangun")
    text = unicodedata.normalize("NFC", NOTEBOOK.read_text(encoding="utf-8"))
    leaked = [r["image_path"] for r in real_rows() if len(r["text"]) >= 8 and unicodedata.normalize("NFC", r["text"]) in text]
    assert not leaked
    assert not re.search(r"Jawa_\d+_\d+", text)


def test_notebook_output_has_no_nusaaksara_crop():
    if not NOTEBOOK.exists():
        pytest.skip("notebook belum dibangun")
    known = set()
    for row in real_rows():
        img = Image.open(LABELS.parent / row["image_path"])
        known |= {digest(img.convert("L")), digest(img.convert("RGB"))}
    blobs = re.findall(r"(?:image/png\":\s*\"|data:image/png;base64,)([A-Za-z0-9+/=\\n]+)", NOTEBOOK.read_text(encoding="utf-8"))
    assert blobs, "notebook tanpa keluaran citra: pola pencarian perlu diperiksa"
    for blob in blobs:
        img = Image.open(io.BytesIO(base64.b64decode(blob.replace("\\n", ""))))
        assert not {digest(img.convert("L")), digest(img.convert("RGB"))} & known
