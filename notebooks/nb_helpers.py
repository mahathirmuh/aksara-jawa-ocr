"""Pembantu notebook paper: alih aksara ke Latin, anotasi manusia NusaAksara, dan bacaan beam + LM.

Alih aksara adalah tahap alur di luar OCR, jadi kodenya tidak masuk `src/` atau `scripts/` (aturan Scope di CLAUDE.md). Sumber
kebenarannya `web/app/Support/Transliterator.php` dan `TextMetrics.php`; berkas ini porting Python-nya, supaya tabel Latin di paper
bisa dihitung di mesin tanpa PHP. Kesetaraannya diperiksa dengan kasus uji PHP dan dengan angka paper.
"""

import json
import unicodedata
import urllib.request
from pathlib import Path

CONS = {
    "ꦏ": "k", "ꦐ": "q", "ꦑ": "k", "ꦒ": "g", "ꦓ": "g", "ꦔ": "ng", "ꦕ": "c", "ꦖ": "c",
    "ꦗ": "j", "ꦘ": "ny", "ꦙ": "jh", "ꦚ": "ny", "ꦛ": "th", "ꦜ": "th", "ꦝ": "dh", "ꦞ": "dh",
    "ꦟ": "n", "ꦠ": "t", "ꦡ": "t", "ꦢ": "d", "ꦣ": "dh", "ꦤ": "n", "ꦥ": "p", "ꦦ": "p",
    "ꦧ": "b", "ꦨ": "b", "ꦩ": "m", "ꦪ": "y", "ꦫ": "r", "ꦬ": "r", "ꦭ": "l", "ꦮ": "w",
    "ꦯ": "s", "ꦰ": "s", "ꦱ": "s", "ꦲ": "h",
}
NUKTA = {"p": "f", "w": "v", "j": "z", "k": "kh", "g": "gh"}
SWARA = {"ꦄ": "a", "ꦅ": "i", "ꦆ": "i", "ꦇ": "i", "ꦈ": "u", "ꦉ": "rê", "ꦊ": "lê", "ꦋ": "lêu", "ꦌ": "é", "ꦍ": "ai", "ꦎ": "o"}
VOWEL = {"ꦶ": "i", "ꦷ": "i", "ꦸ": "u", "ꦹ": "u", "ꦼ": "ê", "ꦻ": "ai"}
FINAL = {"ꦁ": "ng", "ꦂ": "r", "ꦃ": "h", "ꦀ": "ng"}
PUNCT = {"꧈": ",", "꧉": ".", "꧌": "(", "꧍": ")", "ꧏ": "²", "꧇": "", "꧊": "", "꧋": "", "꧃": "", "꧄": "", "꧅": "", "꧆": "", "꧁": "", "꧂": ""}
TALING, TARUNG, PANGKON, NUKTA_SIGN, PENGKAL, CAKRA, KERET = "ꦺ", "ꦴ", "꧀", "꦳", "ꦾ", "ꦿ", "ꦽ"
OTHER_MARKS = {TALING, TARUNG, PANGKON, NUKTA_SIGN, PENGKAL, CAKRA, KERET}


def is_javanese(ch: str) -> bool:
    return 0xA980 <= ord(ch) <= 0xA9DF


def is_mark(ch: str) -> bool:
    return ch in VOWEL or ch in FINAL or ch in OTHER_MARKS


def to_latin(text: str) -> str:
    """Transliterator::toLatin baris demi baris."""
    chars = list(unicodedata.normalize("NFC", text))
    n, out, i = len(chars), [], 0
    while i < n:
        ch = chars[i]
        if ch in CONS or ch in SWARA:
            prev = chars[i - 1] if i > 0 else None
            word_start = prev is None or not is_javanese(prev) or prev in PUNCT
            if ch in SWARA:
                onset, vowel = "", SWARA[ch]
            else:
                onset, vowel = CONS[ch], "a"
                if ch == "ꦲ" and word_start:
                    onset = ""
            medial, final, taling = "", "", False
            j = i + 1
            while j < n and is_mark(chars[j]):
                m = chars[j]
                if m == NUKTA_SIGN:
                    onset = NUKTA.get(onset, onset)
                elif m == PENGKAL:
                    medial += "y"
                elif m == CAKRA:
                    medial += "r"
                elif m == KERET:
                    medial, vowel = medial + "r", "ê"
                elif m == PANGKON:
                    vowel = ""
                elif m == TALING:
                    taling, vowel = True, "é"
                elif m == TARUNG:
                    vowel = "o" if taling else "a"
                elif m in VOWEL:
                    vowel = VOWEL[m]
                elif m in FINAL:
                    final += FINAL[m]
                j += 1
            if ch == "ꦚ" and vowel == "" and medial == "" and final == "" and j < n and chars[j] in ("ꦕ", "ꦗ"):
                onset = "n"
            out.append(onset + medial + vowel + final)
            i = j
        elif 0xA9D0 <= ord(ch) <= 0xA9D9:
            out.append(str(ord(ch) - 0xA9D0))
            i += 1
        elif ch in PUNCT:
            out.append(PUNCT[ch])
            i += 1
        elif is_mark(ch):
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def letters_only(text: str) -> str:
    """TextMetrics::lettersOnly: huruf kecil, hanya huruf (kategori Unicode L)."""
    return "".join(ch for ch in text.lower() if unicodedata.category(ch).startswith("L"))


def fetch_annotations(path: Path, field: str = "transliteration") -> dict[str, str]:
    """Transliterasi manusia NusaAksara (berkas -> teks), diunduh sekali ke `path` (folder data yang diabaikan git)."""
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    import io  # satu berkas parquet: endpoint /filter dan /rows sering gagal (HTTP 500, 429)

    import pyarrow.parquet as pq

    url = "https://huggingface.co/api/datasets/NusaAksara/NusaAksara/parquet/Image%20Transliteration/train/0.parquet"
    request = urllib.request.Request(url, headers={"User-Agent": "aksara-jawa-ocr-notebook"})
    with urllib.request.urlopen(request, timeout=120) as response:
        table = pq.read_table(io.BytesIO(response.read()), columns=["image", "transliteration", "script"]).to_pylist()
    got = {row["image"].rsplit("/", 1)[-1].split("?")[0]: row[field] for row in table if row["script"] == "jawa"}
    path.write_text(json.dumps(got, ensure_ascii=False, indent=0), encoding="utf-8")
    return got


def read_beam(checkpoint, lm_path, labels: Path, out: Path, alpha: float = 0.25, beta: float = 0.5, width: int = 16) -> int:
    """Bacaan beam + LM satu checkpoint untuk semua baris nyata (format sama dengan rep_seeds.predict_run); tidak diulang bila sudah ada."""
    import csv
    import sys

    from PIL import Image

    out = Path(out)
    if out.exists():
        return 0
    from eval_slant import kind
    from src.beam import line_log_probs, prefix_beam_search
    from src.charlm import CharLM
    from src.infer import load_checkpoint
    from src.tokenizer import nfc

    assert "eval_slant" in sys.modules
    model, tok = load_checkpoint(checkpoint, "cpu")
    lm = CharLM.load(lm_path)
    with Path(labels).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    tmp = out.with_suffix(".part")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            lp = line_log_probs(Image.open(Path(labels).parent / row["image_path"]), model, "cpu")
            hyp = nfc(tok.to_logical(tok.decode(prefix_beam_search(lp, tok.charset, lm, alpha, beta, width))))
            f.write(json.dumps({"image": row["image_path"], "page": row["source_id"], "kind": kind(row["source_id"]),
                                "ref": nfc(row["text"]), "hyp": hyp}, ensure_ascii=False) + "\n")
    tmp.rename(out)
    return len(rows)
