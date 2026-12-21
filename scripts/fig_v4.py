"""Gambar 1-4 paper versi jurnal (docs/paper_v4), hitam-putih: tanda aksara, alur data, contoh data, CER aksara lawan CER Latin.

Tanpa citra NusaAksara (lisensinya tidak mengizinkan citranya masuk docs/); baris cetak nyata diambil dari Kajawen (domain publik).

  python scripts/fig_v4.py      # -> docs/paper_v4/fig1_signs.png, fig2_flow.png, fig3_examples.png, fig4_cer.png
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
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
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
        draw.rectangle((b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0), outline=(60, 60, 60), width=4)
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


INK, LINE = "#1a1a1a", "#555555"


def canvas(w: int, h: int, inches: float):
    """Sumbu dalam satuan piksel rancangan (y ke bawah), supaya koordinat kotak bisa ditulis langsung."""
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(inches, inches * h / w))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    return fig, ax


def box(ax, x0, y0, x1, y1, text="", size=7.5, lw=0.8, fill="white", ls="-", weight="normal", radius=10):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={radius}", ec=INK, fc=fill, lw=lw, ls=ls))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=size, color=INK, weight=weight, linespacing=1.15)


def arrow(ax, a, b, lw=0.8, ls="-"):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.16", color=LINE, lw=lw, ls=ls, shrinkA=0, shrinkB=0))


def fig1() -> None:
    """Letak tanda aksara di sekitar aksara dasar (isi sama dengan Gambar 1 draf v3)."""
    fig, ax = canvas(655, 598, 3.4)
    box(ax, 43, 25, 612, 125, "Above: wulu → i,  pepet → ê,\ncecak → ng,  layar → r")
    box(ax, 7, 175, 208, 400, "Left\n(pre-base):\ntaling → é,\ndrawn first,\nstored after")
    box(ax, 447, 192, 648, 381, "Right:\ntarung → o\n(with taling),\nwignyan → h")
    box(ax, 43, 456, 612, 579, "Below: suku → u,  cakra → r,  keret → rê.\nPasangan after pangkon: the vowel a\nof the previous letter is dropped")
    box(ax, 256, 199, 399, 376, lw=1.2, radius=6)
    ax.text(327, 247, "\uA98F", ha="center", va="center", fontsize=23, color=INK, fontproperties=FontProperties(fname=str(NOTO), size=23))
    ax.text(327, 335, "base\nletter ka", ha="center", va="center", fontsize=7.5, color=LINE, linespacing=1.15)
    for a, b in (((327, 125), (327, 199)), ((208, 287), (256, 287)), ((447, 287), (399, 287)), ((327, 456), (327, 376))):
        arrow(ax, a, b)
    fig.savefig(OUT / "fig1_signs.png", dpi=400)
    plt.close(fig)
    print("fig1 ok")


def fig2() -> None:
    """Alur data (isi sama dengan Gambar 2 draf v3); bingkai tiap split dibedakan lewat judulnya."""
    fig, ax = canvas(1366, 945, 6.6)
    S = 7.2
    box(ax, 10, 10, 1357, 85, fill="#efefef")
    ax.text(24, 47, "Fixed before\ntraining", ha="left", va="center", fontsize=S, weight="bold", color=INK, linespacing=1.15)
    ax.text(203, 47, "The split of the corpus by article and gates G1 to G4 with their targets. The VLM prompt was fixed\nbefore any VLM read a test line. Each split is used only for the role written in its frame.", ha="left", va="center", fontsize=S, color=INK, linespacing=1.2)
    box(ax, 14, 121, 258, 205, "Javanese\nWikipedia,\n70,923 articles", S)
    box(ax, 14, 241, 258, 356, "Transliterated,\nround trip\nchecked,\n1,034,357 lines", S)
    box(ax, 14, 392, 258, 507, "Split by article:\nno article in\ntwo splits", S, lw=1.5, weight="bold")
    box(ax, 14, 765, 258, 869, "NusaAksara\nbenchmark,\nnot in the corpus", S)
    arrow(ax, (136, 205), (136, 241))
    arrow(ax, (136, 356), (136, 392))
    ax.plot([258, 274, 274], [450, 450, 262], color=LINE, lw=0.8, solid_capstyle="butt")
    ax.plot([274, 274], [450, 712], color=LINE, lw=0.8, solid_capstyle="butt")
    for y in (262, 496, 712):
        arrow(ax, (274, y), (312, y))
    arrow(ax, (258, 828), (312, 828))
    frames = ((293, 105, 954, 376, "TRAIN split, 931,958 lines: fit", 124), (293, 403, 954, 557, "VALIDATION split, 51,756 lines: monitor and tune", 422),
              (293, 637, 1356, 889, "TEST data: score only", 655))
    for x0, y0, x1, y1, title, ty in frames:
        box(ax, x0, y0, x1, y1, lw=0.8, ls=(0, (3, 2)), radius=6)
        ax.text(305, ty, title, ha="left", va="center", fontsize=S, weight="bold", color=INK)
    box(ax, 312, 169, 600, 356, "Rendered while\ntraining, never\nstored: 9 fonts,\n12 degradations", S)
    box(ax, 630, 155, 934, 260, "Train the CRNN:\nCNN + BiLSTM + CTC", S)
    box(ax, 630, 280, 934, 356, "Character 5-gram LM\nfrom training lines", S)
    box(ax, 312, 451, 600, 541, "Validation CER\nduring training", S)
    box(ax, 630, 451, 934, 541, "300 dev lines rendered\nlike training: tune α, β", S)
    box(ax, 989, 196, 1352, 507, "Frozen recognizer\n+ LM, α = 0.25,\nβ = 0.5\n\nnothing changes\nafter this point", S, lw=1.5, weight="bold")
    box(ax, 312, 668, 600, 758, "First 10,000 of\n50,643 test lines", S)
    box(ax, 630, 668, 908, 758, "Rendered in held-out\nfont Javanese Text", S)
    box(ax, 312, 783, 908, 873, "308 printed and 437 handwritten real line crops", S)
    box(ax, 934, 668, 1145, 873, "Frozen model\nreads the line,\ntransliterator\nwrites Latin", S, lw=1.2)
    box(ax, 1169, 668, 1346, 772, "Scores:\nCER, NED,\nLatin CER", S, fill="#efefef")
    box(ax, 1169, 797, 1346, 873, "Ground truth\nlabels", S, fill="#efefef")
    arrow(ax, (600, 207), (630, 207))
    for y in (207, 318, 496):
        arrow(ax, (934, y), (989, y))
    arrow(ax, (1107, 507), (1107, 668), lw=1.3)
    ax.text(1118, 545, "model", ha="left", va="center", fontsize=S, color=LINE)
    arrow(ax, (600, 713), (630, 713))
    dash = (0, (2.5, 2))
    for y in (713, 828):
        arrow(ax, (908, y), (934, y), ls=dash)
    arrow(ax, (1145, 720), (1169, 720), ls=dash)
    arrow(ax, (1258, 797), (1258, 772), ls=dash)
    ax.plot([293, 1352], [587, 587], color=INK, lw=1.5, ls=(0, (5, 3)))
    ax.text(303, 606, "No test image, label or text crosses this line upward", ha="left", va="center", fontsize=S, weight="bold", color=INK)
    ax.plot([700, 762], [925, 925], color=LINE, lw=0.8, ls=dash)
    ax.text(772, 925, "evaluation path", ha="left", va="center", fontsize=S, color=INK)
    ax.plot([990, 1052], [925, 925], color=INK, lw=1.5, ls=(0, (5, 3)))
    ax.text(1062, 925, "leakage barrier", ha="left", va="center", fontsize=S, color=INK)
    fig.savefig(OUT / "fig2_flow.png", dpi=300)
    plt.close(fig)
    print("fig2 ok")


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
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(3.45, 2.9))
    width = 0.34
    for i in range(4):
        if script[i] is not None:
            ax.bar(i - width / 2, script[i], width, color="#3a3a3a", zorder=2, label="Javanese script" if i == 1 else None)
            ax.text(i - width / 2, script[i] + 1.2, f"{script[i]:.1f}", ha="center", fontsize=8.5)
        ax.bar(i + width / 2, latin[i], width, color="#bdbdbd", edgecolor="#3a3a3a", linewidth=0.5, zorder=2, label="Latin letters" if i == 1 else None)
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
    fig1()
    fig2()
    fig3()
    fig4()
