"""Pemindai kebocoran dan penggantian istilah di scripts/make_anonymous.py (tanpa git, pada folder sementara)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_anonymous", ROOT / "scripts" / "make_anonymous.py")
ma = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ma)


def test_clean_tree_passes(tmp_path):
    (tmp_path / "a.md").write_text("A CRNN reads Javanese script lines. wawancarane Hendrik", encoding="utf-8")
    (tmp_path / "b.bin").write_bytes(bytes(range(256)) * 4)
    assert ma.scan(tmp_path) == []


def test_planted_name_fails(tmp_path):
    (tmp_path / "clean.md").write_text("nothing here", encoding="utf-8")
    (tmp_path / "note.md").write_text("Contact Dwi Sunaryono", encoding="utf-8")
    found = dict(ma.scan(tmp_path))
    assert list(found) == ["note.md"]


def test_name_in_utf16_binary_and_path(tmp_path):
    (tmp_path / "x.dat").write_bytes(b"\x00\x01" + "Amaliah".encode("utf-16-le") + b"\xff")
    (tmp_path / "Mahathir_notes.txt").write_text("ok", encoding="utf-8")
    found = dict(ma.scan(tmp_path))
    assert set(found) == {"x.dat", "Mahathir_notes.txt"}


def test_extra_terms_are_scanned(tmp_path):
    (tmp_path / "a.txt").write_text("private token XyZ123", encoding="utf-8")
    assert ma.scan(tmp_path) == []
    assert [r for r, _ in ma.scan(tmp_path, ["xyz123"])] == ["a.txt"]


def test_anonymize_text_removes_identity():
    text = ("Copyright (c) 2026 Dhayu Intan Nareswari, Mahathir Muhammad, Dwi Sunaryono, Bilqis Amaliah, Wawan Firgiawan\n"
            "Nareswari, D. I., Muhammad, M., Sunaryono, D., Amaliah, B., Firgiawan, W. (2026)\n"
            "https://github.com/mahathirmuh/aksara-jawa-ocr /home/s2_giga/mahathir/trial/aksara-jawa-ocr/out "
            "dwi.syn@its.ac.id 6025252008@student.its.ac.id Institut Teknologi Sepuluh Nopember (ITS) giga-rtx5090 "
            "kernel mahathir-aksara-ocr, reader Affandi, Hendrik stays")
    out = ma.anonymize_text(text)
    tmp = [p.search(out) for p in ma.leak_patterns()]
    assert not any(tmp), out
    assert "Hendrik stays" in out and "Anonymous Authors" in out


def test_exclusions():
    assert ma.excluded("CLAUDE.md", ma.EXCLUDE)
    assert ma.excluded("docs/paper_v4/main.tex", ma.EXCLUDE)
    assert ma.excluded("02_Review_Dhayu_Mahathir_OCR.pdf", ma.EXCLUDE)
    assert not ma.excluded("src/model.py", ma.EXCLUDE)
    assert ma.excluded("docs/paper_cas_v2/18_dec_2026/blind/01_cover_letter.pdf", ma.EXCLUDE_NONBLIND)
    assert not ma.excluded("docs/paper_v4/main.tex", ma.EXCLUDE_NONBLIND)


def test_readme_section_crlf_and_affiliation():
    """git archive di Windows menghasilkan CRLF: bagian penulis README tetap harus terbuang, dan sisa afiliasi
    (Department of Informatics, Surabaya 60111) tidak boleh lolos; Surabaya sebagai kata contoh tetap."""
    text = ("## Penulis dan sitasi\r\n\r\nX; Department of Informatics, Institut Teknologi Sepuluh Nopember, Surabaya.\r\n"
            "\r\n## Isi\r\n")
    assert "Surabaya" not in ma.README_SECTION.sub("## Penulis\n", text)
    aff = ma.anonymize_text("Department of Informatics, Institut Teknologi Sepuluh Nopember (ITS), Surabaya 60111")
    assert "Surabaya" not in aff and "Informatics" not in aff
    assert "Surabaya" in ma.anonymize_text("Aku lunga menyang Surabaya karo Bima")
