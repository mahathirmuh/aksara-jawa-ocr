"""Gambar 3 dan 4 paper versi jurnal (docs/paper_v4): contoh data dan CER aksara lawan CER Latin.

Tanpa citra NusaAksara (lisensinya tidak mengizinkan citranya masuk docs/); baris cetak nyata diambil dari Kajawen (domain publik).

  python scripts/fig_v4.py      # -> docs/paper_v4/fig3_examples.png, fig4_cer.png
"""

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from src.augment import build_augment  # noqa: E402
from src.infer import normalize_polarity  # noqa: E402
from src.render import render_line  # noqa: E402
from src.spelling import standardize  # noqa: E402

OUT = ROOT / "docs" / "paper_v4"
NOTO = ROOT / "fonts" / "NotoSansJavanese-Regular.ttf"
TULADHA = ROOT / "fonts" / "TuladhaJejegOT-Regular.ttf"
JAVATEXT = ROOT / "fonts" / "heldout" / "javatext.ttf"
KAJAWEN = ROOT / "kajawen-lines"
PAGE, COLUMN = "1927-05-26_p03", 1
SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
W, STRIP_H = 1300, 66  # lebar panel dan tinggi tampilan satu baris (piksel)


def fit(im: Image.Image, max_w: int = W, h: int = STRIP_H) -> Image.Image:
    im = im.convert("L")
    w = round(im.width * h / im.height)
    if w > max_w:
        w, h = max_w, round(im.height * max_w / im.width)
    return im.resize((w, h), Image.LANCZOS)


def lines() -> list[str]:
    val = (ROOT / "data" / "splits" / "val.txt").read_text(encoding="utf-8").splitlines()
    return [t for t in val if 34 <= len(t) <= 48 and "ꦺ" in t and re.search("꧀[ꦏ-ꦲ]", t) and not re.search("[꧐-꧙]", t) and " " in t]


def page_excerpt() -> Image.Image:
    """Bagian atas satu kolom halaman Kajawen dengan kotak baris hasil profil proyeksi."""
    rows = [json.loads(x) for x in (KAJAWEN / "data" / "lines.jsonl").read_text(encoding="utf-8").splitlines()]
    boxes = [r["box"] for r in rows if r["page"] == PAGE and r["col"] == COLUMN and r["status"] == "kept"][2:7]
    page = Image.open(KAJAWEN / "code" / "pages" / f"{PAGE}.png").convert("RGB")
    x0, y0 = min(b[0] for b in boxes) - 12, min(b[1] for b in boxes) - 12
    x1, y1 = max(b[2] for b in boxes) + 12, max(b[3] for b in boxes) + 12
    crop = page.crop((x0, y0, x1, y1))
    draw = ImageDraw.Draw(crop)
    for b in boxes:
        draw.rectangle((b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0), outline=(214, 39, 40), width=4)
    scale = W / crop.width
    return crop.resize((W, round(crop.height * scale)), Image.LANCZOS)


def real_crops() -> list[Image.Image]:
    rows = [json.loads(x) for x in (KAJAWEN / "data" / "lines.jsonl").read_text(encoding="utf-8").splitlines()]
    kept = [r for r in rows if r["page"] == PAGE and r["col"] == COLUMN and r["status"] == "kept"]
    return [normalize_polarity(Image.open(KAJAWEN / "data" / kept[i]["image"]).convert("L")) for i in (3, 5)]


def panel(items: list, font, small) -> Image.Image:
    """items: ('h', judul) atau ('s', tag, keterangan, citra)."""
    h = 8
    for it in items:
        h += 42 if it[0] == "h" else 34 + it[3].height + 12
    canvas = Image.new("RGB", (W + 20, h), "white")
    draw = ImageDraw.Draw(canvas)
    y = 4
    for it in items:
        if it[0] == "h":
            draw.text((8, y + 6), it[1], font=font, fill=(0, 0, 0))
            y += 42
        else:
            draw.text((8, y), f"({it[1]}) {it[2]}", font=small, fill=(0, 0, 0))
            y += 34
            canvas.paste(it[3].convert("RGB"), (10, y))
            draw.rectangle((9, y - 1, 10 + it[3].width, y + it[3].height), outline=(120, 120, 120))
            y += it[3].height + 12
    return canvas


def fig3() -> None:
    picks = lines()
    fase5, heavy = build_augment("fase5"), build_augment("heavy")
    rng = lambda s: random.Random(s)  # noqa: E731
    a = picks[3]
    nosp = picks[11].replace(" ", "")
    std = standardize(picks[23]).replace(" ", "") if standardize(picks[23]) else picks[23].replace(" ", "")
    left = [("h", "Training data: synthetic lines"),
            ("s", "a", "Noto Sans Javanese, clean", fit(render_line(a, NOTO, size=64, pad=8))),
            ("s", "b", "Tuladha Jejeg OT, spaces removed", fit(render_line(nosp, TULADHA, size=64, pad=8))),
            ("s", "c", "standard spelling, syllable gap 0.3 em", fit(render_line(std, NOTO, size=64, pad=8, tracking=0.3))),
            ("s", "d", "degradations, Noto Sans Javanese", fit(fase5(render_line(picks[31], NOTO, size=64, pad=8), rng(5)))),
            ("s", "e", "degradations, Tuladha Jejeg OT", fit(fase5(render_line(picks[37], TULADHA, size=60, pad=8), rng(7)))),
            ("s", "f", "degradations, spaces removed", fit(fase5(render_line(picks[41].replace(" ", ""), NOTO, size=70, pad=8), rng(11)))),
            ("s", "g", "degradations, Tuladha Jejeg OT", fit(fase5(render_line(picks[47], TULADHA, size=56, pad=8), rng(17))))]
    crops = real_crops()
    right = [("h", "Test data: synthetic, held-out font"),
             ("s", "h", "G1: Javanese Text, clean", fit(render_line(picks[53], JAVATEXT, size=64, pad=8))),
             ("s", "i", "G2: Javanese Text, eight degradations", fit(heavy(render_line(picks[53], JAVATEXT, size=64, pad=8), rng(3)))),
             ("h", "Test data: real printed lines (Kajawen, public domain)"),
             ("s", "j", "part of a page, with the line boxes", page_excerpt()),
             ("s", "k", "line crop", fit(crops[0])),
             ("s", "l", "line crop", fit(crops[1]))]
    font, small = ImageFont.truetype(BOLD, 30), ImageFont.truetype(SANS, 26)
    pl, pr = panel(left, font, small), panel(right, font, small)
    sheet = Image.new("RGB", (pl.width + pr.width + 60, max(pl.height, pr.height)), "white")
    sheet.paste(pl, (0, 0))
    sheet.paste(pr, (pl.width + 60, 0))
    sheet.save(OUT / "fig3_examples.png", dpi=(300, 300), optimize=True)
    print("fig3", sheet.size)


def fig4() -> None:
    """Sumbu dan warna seperti Gambar 4 draf v3; angka = Tabel 'CER in Javanese script and in Latin letters' (baris cetak)."""
    groups = ["Correct\nscript", "Baseline", "Proposed,\ngreedy", "Proposed,\nbeam + LM"]
    script = [None, 82.18, 12.34, 10.77]
    latin = [7.09, 61.48, 19.30, 16.62]
    shade = ["#c6efce", "#ffc7ce", "#ffeb9c", "#ffeb9c"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(3.45, 2.9))
    for i, c in enumerate(shade):
        ax.axvspan(i - 0.5, i + 0.5, color=c, alpha=0.75, lw=0, zorder=0)
    width = 0.34
    for i in range(4):
        if script[i] is not None:
            ax.bar(i - width / 2, script[i], width, color="#1f77d0", zorder=2, label="Javanese script" if i == 1 else None)
            ax.text(i - width / 2, script[i] + 1.2, f"{script[i]:.1f}", ha="center", fontsize=8.5)
        ax.bar(i + width / 2, latin[i], width, color="#ee6c2f", zorder=2, label="Latin letters" if i == 1 else None)
        ax.text(i + width / 2, latin[i] + 1.2, f"{latin[i]:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(4), groups)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0, 92)
    ax.set_ylabel("CER on printed lines (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_cer.png", dpi=300)
    print("fig4 ok")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig3()
    fig4()
