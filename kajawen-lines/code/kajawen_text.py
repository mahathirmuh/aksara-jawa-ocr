"""Kajawen (Wikisource): bersihkan transkripsi halaman dan pilih halaman uji.

Kode ini sengaja DI LUAR repo aksara-jawa-ocr (scope repo: tanpa analisis tata letak / deteksi baris).

  python kajawen_text.py select      # -> selection.json (aturan pemilihan tetap, tidak melihat model)
  python kajawen_text.py select-fresh  # -> selection_fresh.json (fase 16: seed 1, halaman di luar selection.json)
"""

import json
import random
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
JAVA = re.compile(r"[ꦀ-꧟]")
LATIN = re.compile(r"[A-Za-z0-9]")
SEED = 0
PER_ISSUE = 2
MIN_JAVA = 1500          # halaman padat teks
MAX_LATIN_SHARE = 0.02   # huruf Latin / angka Arab per karakter aksara


def clean(wikitext: str) -> str:
    """Teks halaman seperti terbaca di citra (urutan transkripsi), tanpa markup wiki, ZWSP, dan baris kosong ganda."""
    t = re.sub(r"<noinclude>.*?</noinclude>", "", wikitext, flags=re.S)
    t = re.sub(r"\[\[Category:[^\]]*\]\]", "", t)
    t = re.sub(r"\{\{[Mm]issing image[^{}]*\}\}", "", t)
    for _ in range(3):  # templat Jv/Jawa bisa membungkus tag; buka dari dalam
        t = re.sub(r"\{\{Jv/Jawa\|(?:1=)?([^{}]*)\}\}", r"\1", t)
    t = re.sub(r"<br\s*/?>", "\n", t)
    t = re.sub(r"<hr\s*/?>", "\n", t)
    t = re.sub(r"<[^<>]+>", "", t)
    t = re.sub(r"\[Foto\]|\[foto\]", "", t)
    t = t.replace("'''", "").replace("''", "")
    t = t.replace("​", "").replace(" ", " ")
    t = unicodedata.normalize("NFC", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    return t.strip()


def issue_of(title: str) -> str:
    """'Page:Kajawen 31 1927-08-04.pdf/3' -> tanggal terbitan (djvu dan pdf terbitan yang sama = satu sumber)."""
    m = re.search(r"(\d{4}-\d{2}-\d{2})", title)
    return m.group(1)


def stats(text: str) -> tuple[int, int]:
    return len(JAVA.findall(text)), len(LATIN.findall(text))


def select(fresh: bool = False) -> dict:
    """Pilih 2 halaman per terbitan dengan aturan tetap. `fresh` (fase 16): seed 1, hanya halaman di LUAR selection.json,
    hasilnya selection_fresh.json (set uji segar yang belum pernah dibaca model mana pun)."""
    wiki = json.loads((HERE / "wikitext.json").read_text(encoding="utf-8"))
    used = set(json.loads((HERE / "selection.json").read_text(encoding="utf-8"))["pages"]) if fresh else set()
    by_issue = defaultdict(list)
    for title, d in sorted(wiki.items()):
        if ".djvu/" in title:          # terbitan 1927-02-10 juga ada sebagai PDF; satu berkas saja per terbitan
            continue
        if not d["quality"] or d["quality"] < 1:
            continue
        java, latin = stats(clean(d["content"]))
        if java >= MIN_JAVA and latin <= MAX_LATIN_SHARE * java and title not in used:
            by_issue[issue_of(title)].append(title)
    rng = random.Random(SEED + 1 if fresh else SEED)
    chosen = {}
    for issue in sorted(by_issue):
        pages = sorted(by_issue[issue], key=lambda t: int(t.rsplit("/", 1)[1]))
        for title in sorted(rng.sample(pages, min(PER_ISSUE, len(pages))), key=lambda t: int(t.rsplit("/", 1)[1])):
            d = wiki[title]
            java, latin = stats(clean(d["content"]))
            chosen[title] = {"issue": issue, "revid": d["revid"], "user": d["user"], "timestamp": d["timestamp"],
                             "quality": d["quality"], "java_chars": java, "latin_chars": latin}
    rule = {"seed": SEED + 1 if fresh else SEED, "fresh": fresh, "excluded_pages": len(used), "per_issue": PER_ISSUE, "min_java": MIN_JAVA, "max_latin_share": MAX_LATIN_SHARE,
            "eligible_per_issue": {k: len(v) for k, v in sorted(by_issue.items())}}
    out = {"rule": rule, "pages": chosen}
    (HERE / ("selection_fresh.json" if fresh else "selection.json")).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(chosen)} halaman dari {len(by_issue)} terbitan; eligible per terbitan: {rule['eligible_per_issue']}")
    return out


if __name__ == "__main__":
    {"select": select, "select-fresh": lambda: select(fresh=True)}[sys.argv[1]]()
