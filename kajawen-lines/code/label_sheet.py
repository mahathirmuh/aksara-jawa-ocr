"""Lembar cek label: potongan baris + label dirender (Noto), untuk membandingkan awal/akhir baris secara visual.

  python label_sheet.py DATA_DIR OUT.png N SEED     # DATA_DIR berisi labels_all.tsv dan images/
"""
import csv, random, sys
from pathlib import Path
from PIL import Image, ImageDraw
REPO = Path(__file__).resolve().parents[2]       # akar repo aksara-jawa-ocr
sys.path.insert(0, str(REPO))
from src.render import render_line
data, out, n, seed = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
rows = [r for r in csv.DictReader(open(data / "labels_all.tsv", encoding="utf-8"), delimiter="\t") if r["status"] == "kept"]
rows = random.Random(seed).sample(rows, min(n, len(rows)))
H = 56
tiles = []
for r in rows:
    a = Image.open(data / r["image_path"]).convert("L")
    a = a.resize((max(1, round(a.width * H / a.height)), H))
    b = render_line(r["text"], REPO / "fonts/NotoSansJavanese-Regular.ttf", 48)
    b = b.resize((max(1, round(b.width * H / b.height)), H))
    tiles.append((a, b))
W = max(max(a.width, b.width) for a, b in tiles)
sheet = Image.new("L", (W, len(tiles) * (2 * H + 14)), 255)
d = ImageDraw.Draw(sheet)
for i, (a, b) in enumerate(tiles):
    y = i * (2 * H + 14)
    sheet.paste(a, (0, y)); sheet.paste(b, (0, y + H + 2))
    d.line([(0, y + 2 * H + 8), (W, y + 2 * H + 8)], fill=0, width=2)
scale = min(1.0, 1600 / W)
sheet.resize((round(W * scale), round(sheet.height * scale))).save(out)
print(out, sheet.size)
