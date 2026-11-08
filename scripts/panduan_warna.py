"""Panduan berwarna Fase 0: tiap bagian huruf diberi warna menurut perannya, supaya posisi bisa dicek tanpa membaca aksara.

Glyph dan posisinya dari HarfBuzz (uharfbuzz) pada berkas font yang sama dengan training; kolom terakhir = glyph cmap
berjajar tanpa shaping (seperti layout BASIC Pillow), yaitu render yang SALAH.
"""

import sys
import unicodedata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import uharfbuzz as hb
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MPath

REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "out" / "shaping" / "panduan_warna.png"
FONTS = [("Noto Sans Javanese\n(font inti)", REPO / "fonts/NotoSansJavanese-Regular.ttf"),
         ("Tuladha Jejeg OT\n(font inti)", REPO / "fonts/TuladhaJejegOT-Regular.ttf"),
         ("javatext Microsoft\n(pembanding BENAR)", REPO / "fonts/heldout/javatext.ttf")]
WRONG = ("TANPA shaping (Noto)\n= contoh SALAH", REPO / "fonts/NotoSansJavanese-Regular.ttf")
COLORS = {"aksara": "#111111", "taling": "#d62728", "tarung": "#ff7f0e", "pasangan": "#1f6fd1",
          "pangkon": "#2ca02c", "sandhangan": "#9b3fd1"}
LEGEND = [("aksara dasar (ka)", "aksara"), ("taling", "taling"), ("tarung", "tarung"),
          ("pasangan (aksara di bawah/samping)", "pasangan"), ("pangkon", "pangkon"),
          ("sandhangan (wulu/suku/layar/cakra)", "sandhangan")]
CASES = [
    ("01 taling", "A98F A9BA", "MERAH harus di KIRI hitam"),
    ("02 taling-tarung", "A98F A9BA A9B4", "MERAH di kiri, ORANYE di kanan:\nmengapit hitam"),
    ("03 pasangan", "A98F A9C0 A9A0", "BIRU harus di BAWAH hitam;\nHIJAU (pangkon) tidak tampak"),
    ("04 susun-3", "A98F A9C0 A9A0 A9C0 A9A9", "dua BIRU di bawah hitam,\nmasih bisa dibedakan"),
    ("12 pasangan samping", "A98F A9C0 A9A5", "BIRU di SAMPING kanan hitam,\nbukan di bawah"),
    ("11 pangkon akhir", "A98F A9C0", "HIJAU (pangkon) TERLIHAT\ndi kanan hitam"),
    ("05 wulu", "A98F A9B6", "UNGU di ATAS hitam"),
    ("06 suku", "A98F A9B8", "UNGU di BAWAH hitam"),
    ("07 layar", "A98F A982", "UNGU di ATAS-KANAN hitam"),
    ("08 cakra", "A98F A9BF", "UNGU melingkari hitam\ndari kiri-bawah"),
]


def to_text(cps: str) -> str:
    return "".join(chr(int(h, 16)) for h in cps.split())


def role(text: str, i: int) -> str:
    ch = text[i]
    if ch == "ꦺ":
        return "taling"
    if ch == "ꦴ":
        return "tarung"
    if ch == "꧀":
        return "pangkon"
    if unicodedata.category(ch) == "Lo":
        return "pasangan" if i > 0 and text[i - 1] == "꧀" else "aksara"
    return "sandhangan"


class Pen:
    def __init__(self, dx: float, dy: float):
        self.dx, self.dy, self.verts, self.codes = dx, dy, [], []

    def _add(self, pts, code):
        for p in pts:
            self.verts.append((p[0] + self.dx, p[1] + self.dy))
            self.codes.append(code)

    def moveTo(self, p): self._add([p], MPath.MOVETO)
    def lineTo(self, p): self._add([p], MPath.LINETO)
    def qCurveTo(self, *pts): self._add(pts, MPath.CURVE3)
    def curveTo(self, *pts): self._add(pts, MPath.CURVE4)

    def closePath(self):
        self.verts.append((0.0, 0.0))
        self.codes.append(MPath.CLOSEPOLY)


def shaped(font, text):
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    buf.cluster_level = hb.BufferClusterLevel.CHARACTERS
    buf.flags = hb.BufferFlags.DO_NOT_INSERT_DOTTED_CIRCLE
    hb.shape(font, buf, {})
    x, out = 0, []
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        out.append((info.codepoint, info.cluster, x + pos.x_offset, pos.y_offset))
        x += pos.x_advance
    return out


def nominal(font, text):
    x, out = 0, []
    for i, ch in enumerate(text):
        gid = font.get_nominal_glyph(ord(ch))
        out.append((gid, i, x, 0))
        x += font.get_glyph_h_advance(gid)
    return out


def draw(ax, font, glyphs, text):
    clusters = {g[1] for g in glyphs}
    xs, ys = [], []
    for gid, cl, x, y in glyphs:
        r = role(text, cl)
        # Ligatur pangkon + aksara (pasangan) diberi cluster pangkon: warnai sebagai pasangan.
        if r == "pangkon" and cl + 1 < len(text) and unicodedata.category(text[cl + 1]) == "Lo" and cl + 1 not in clusters:
            r = "pasangan"
        pen = Pen(x, y)
        font.draw_glyph_with_pen(gid, pen)
        if not pen.verts:
            continue
        ax.add_patch(PathPatch(MPath(pen.verts, pen.codes), facecolor=COLORS[r], edgecolor="none"))
        pts = [v for v, c in zip(pen.verts, pen.codes) if c != MPath.CLOSEPOLY]
        xs += [p[0] for p in pts]
        ys += [p[1] for p in pts]
    pad = 80
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect("equal")
    ax.axis("off")


fonts = [(name, hb.Font(hb.Face(hb.Blob.from_file_path(str(path))))) for name, path in FONTS]
wrong_font = hb.Font(hb.Face(hb.Blob.from_file_path(str(WRONG[1]))))
ncol = len(fonts) + 2
fig, axes = plt.subplots(len(CASES), ncol, figsize=(15, 1.45 * len(CASES) + 1.2),
                         gridspec_kw={"width_ratios": [1.7] + [1] * (ncol - 1)})
for r, (name, cps, expect) in enumerate(CASES):
    text = to_text(cps)
    axes[r, 0].axis("off")
    axes[r, 0].text(0, 0.5, f"{name}\n{expect}", va="center", fontsize=10)
    for c, (fname, font) in enumerate(fonts, start=1):
        draw(axes[r, c], font, shaped(font, text), text)
    draw(axes[r, ncol - 1], wrong_font, nominal(wrong_font, text), text)
    if r == 0:
        for c, (fname, _) in enumerate(fonts, start=1):
            axes[r, c].set_title(fname, fontsize=10)
        axes[r, ncol - 1].set_title(WRONG[0], fontsize=10, color="#b00000")
fig.legend(handles=[Patch(color=COLORS[k], label=label) for label, k in LEGEND], loc="upper center", ncol=3,
           fontsize=10, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Panduan Fase 0: cocokkan POSISI WARNA dengan kalimat di kiri. Kolom merah paling kanan = contoh salah.",
             y=1.035, fontsize=12)
plt.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(OUT, dpi=110, bbox_inches="tight")
print(OUT)
