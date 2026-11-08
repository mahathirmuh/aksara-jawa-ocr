"""Gambar contoh paper (fase 13): render sintetis satu baris val dan satu baris Kajawen (domain publik) dengan label & bacaan.

Tanpa citra NusaAksara (lisensinya tidak mengizinkan citra masuk docs/).

  python scripts/fig_examples.py      # -> docs/paper/fig_examples.png
"""

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from src.augment import Augment  # noqa: E402
from src.infer import normalize_polarity  # noqa: E402
from src.render import render_line  # noqa: E402

NOTO = ROOT / "fonts" / "NotoSansJavanese-Regular.ttf"
TULADHA = ROOT / "fonts" / "TuladhaJejegOT-Regular.ttf"
ABM = ROOT / "fonts" / "extra" / "abmAksaJawa-Bold.ttf"
KAJAWEN = "images/1927-05-26_p03_c1_l002.png"   # baris pertama 1927 dengan 2-3 galat, 24-34 karakter (dipilih tanpa melihat isi)
LABEL_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
H, LABEL_W, GAP, MAXW = 80, 46, 10, 1500


def main() -> None:
    val = (ROOT / "data" / "splits" / "val.txt").read_text(encoding="utf-8").splitlines()
    pick = next(line for line in val if 20 <= len(line) <= 26 and "ꦺ" in line
                and re.search("꧀[ꦏ-ꦲ]", line) and not re.search("[꧐-꧙]", line))
    preds = (ROOT / "out" / "kajawen" / "pred" / "fase9_ctrl.jsonl").read_text(encoding="utf-8").splitlines()
    pred = {json.loads(line)["image"]: json.loads(line) for line in preds}[KAJAWEN]
    print("teks sintetis:", pick)
    print("label:", pred["ref"])
    print("bacaan:", pred["hyp"])
    strips = [
        ("a", render_line(pick, NOTO, size=64, pad=8)),
        ("b", render_line(pick, TULADHA, size=64, pad=8, tracking=0.3)),
        ("c", Augment(["tight", "stroke", "binarize", "speckle"], 1.0, True)(render_line(pick, ABM, size=64, pad=8),
                                                                           random.Random(5))),
        ("d", normalize_polarity(Image.open(ROOT / "data" / "real" / "kajawen" / KAJAWEN).convert("L"))),
        ("e", render_line(pred["ref"], NOTO, size=52, pad=6)),
        ("f", render_line(pred["hyp"].replace(" ", ""), NOTO, size=52, pad=6)),
    ]
    scaled = []
    for tag, im in strips:
        im = im.convert("L")
        w = round(im.width * H / im.height)
        size = (MAXW, round(im.height * MAXW / im.width)) if w > MAXW else (w, H)
        scaled.append((tag, im.resize(size, Image.LANCZOS)))
    width = LABEL_W + max(im.width for _, im in scaled)
    height = sum(max(H, im.height) for _, im in scaled) + GAP * (len(scaled) - 1)
    canvas = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(LABEL_FONT, 30)
    y = 0
    for tag, im in scaled:
        rowh = max(H, im.height)
        draw.text((4, y + rowh // 2 - 18), f"({tag})", font=font, fill=0)
        canvas.paste(im, (LABEL_W, y + (rowh - im.height) // 2))
        y += rowh + GAP
    out = ROOT / "docs" / "paper" / "fig_examples.png"
    canvas.save(out, dpi=(400, 400))
    print(out.relative_to(ROOT), canvas.size)


if __name__ == "__main__":
    main()
