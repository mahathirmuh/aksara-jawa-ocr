"""Potong halaman Kajawen menjadi potongan baris (kolom lewat profil vertikal, baris lewat profil horizontal).

Di luar repo (scope repo: tanpa deteksi baris). Aturannya tidak disetel pada keluaran model mana pun.

  python kajawen_segment.py pages/1928-01-04_p14.png [...]   # -> lines/<halaman>/*.png, lines.json, overlay/*.png
  python kajawen_segment.py all
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent


def ink_mask(gray: np.ndarray) -> np.ndarray:
    """Latar dinormalkan (foto halaman bercahaya tidak rata), lalu ambang Otsu."""
    g = gray.astype(np.float32)
    k = 8
    small = g[: g.shape[0] // k * k, : g.shape[1] // k * k].reshape(g.shape[0] // k, k, g.shape[1] // k, k).mean((1, 3))
    bg = ndi.grey_closing(small, size=(9, 9))
    bg = ndi.uniform_filter(bg, 5)
    bg = np.kron(bg, np.ones((k, k), np.float32))
    bg = np.pad(bg, ((0, g.shape[0] - bg.shape[0]), (0, g.shape[1] - bg.shape[1])), mode="edge")
    norm = np.clip(g / np.maximum(bg, 1), 0, 1)
    hist, edges = np.histogram(norm, bins=256, range=(0, 1))
    p = hist / hist.sum()
    omega, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    sigma = (mu[-1] * omega - mu) ** 2 / np.maximum(omega * (1 - omega), 1e-12)
    t = edges[int(np.argmax(sigma))]
    return norm < min(t, 0.75)


def line_pitch(ink: np.ndarray) -> float:
    prof = ink.sum(1).astype(np.float64)
    prof -= prof.mean()
    ac = np.correlate(prof, prof, "full")[len(prof) - 1:]
    lo, hi = 20, min(400, len(ac) - 1)
    return float(lo + np.argmax(ac[lo:hi]))


def clean_components(ink: np.ndarray, pitch: float) -> np.ndarray:
    """Buang bintik kecil, garis (rule), dan bidang besar (foto, bingkai) sebelum membuat profil."""
    lab, n = ndi.label(ink)
    if n == 0:
        return ink
    objs = ndi.find_objects(lab)
    areas = ndi.sum(ink, lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool)
    for i, (sl, a) in enumerate(zip(objs, areas), start=1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if a < (0.06 * pitch) ** 2:                   # bintik
            continue
        if h > 2.5 * pitch or w > 12 * pitch:          # foto, bingkai, garis panjang
            continue
        if w > 4 * pitch and h < 0.12 * pitch:         # garis mendatar
            continue
        keep[i] = True
    return keep[lab]


def mask_photos(ink: np.ndarray, gray: np.ndarray, pitch: float) -> np.ndarray:
    """Foto (raster) lolos dari saringan komponen (pecah jadi komponen kecil, dan bagian gelapnya hilang oleh normalisasi
    latar). Kenali dari kecerahan MENTAH per blok seukuran jarak baris: blok teks tipis tetap dekat warna kertas, blok foto
    jauh lebih gelap. Seluruh kotak pembatas tiap foto (+1 blok) dihapus, supaya bagian terangnya ikut tertutup."""
    k = max(8, int(pitch))
    hb, wb = ink.shape[0] // k, ink.shape[1] // k
    mean = gray[: hb * k, : wb * k].astype(np.float32).reshape(hb, k, wb, k).mean((1, 3))
    dark = ndi.binary_opening(mean < 0.7 * np.median(mean), structure=np.ones((2, 2), bool))
    photo = np.zeros_like(dark)
    lab, n = ndi.label(dark)
    for sl in ndi.find_objects(lab):
        if (sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start) >= 4:
            photo[max(0, sl[0].start - 1): sl[0].stop + 1, max(0, sl[1].start - 1): sl[1].stop + 1] = True
    mask = np.zeros_like(ink)
    mask[: hb * k, : wb * k] = np.kron(photo, np.ones((k, k), bool))
    return ink & ~mask


def find_gutter(ink: np.ndarray, pitch: float) -> int | None:
    """Celah antarkolom = posisi x di tengah halaman yang paling jarang dilewati tinta, dihitung per BARIS PIKSEL berisi
    teks (bukan jumlah tinta), supaya judul selebar halaman dan celah sempit tidak menyembunyikannya."""
    rows = ink[ink.any(1)]
    if len(rows) == 0:
        return None
    g = max(2, int(0.05 * pitch))
    cs = np.cumsum(np.pad(rows.astype(np.int32), ((0, 0), (1, 0))), axis=1)
    w = ink.shape[1]
    xs = np.arange(g, w - g)
    frac = ((cs[:, xs + g + 1] - cs[:, xs - g]) > 0).mean(0)   # porsi baris piksel bertinta di [x-g, x+g]
    lo, hi = int(0.3 * w) - g, int(0.7 * w) - g
    i = lo + int(np.argmin(frac[lo:hi]))
    x = int(xs[i])
    # dua sisi harus berisi teks (bukan tepi halaman kosong)
    left, right = rows[:, : max(1, x - g)].any(1).mean(), rows[:, x + g:].any(1).mean()
    return x if frac[i] < 0.25 and left > 0.3 and right > 0.3 else None


def segment_column(ink: np.ndarray, x0: int, x1: int, pitch: float) -> list[tuple[int, int, int, int]]:
    col = ink[:, x0:x1]
    prof = ndi.uniform_filter1d(col.sum(1).astype(np.float64), max(3, int(0.15 * pitch)))
    if prof.max() <= 0:
        return []
    peaks, _ = find_peaks(prof, distance=max(2, int(0.6 * pitch)), prominence=0.15 * prof.max())
    boxes = []
    for i, p in enumerate(peaks):
        top = int(np.argmin(prof[peaks[i - 1]:p])) + peaks[i - 1] if i else max(0, int(p - 0.75 * pitch))
        bot = int(np.argmin(prof[p:peaks[i + 1]])) + p if i + 1 < len(peaks) else min(len(prof), int(p + 0.75 * pitch))
        band = col[top:bot]
        ys, xs = np.nonzero(band)
        if len(ys) == 0:
            continue
        y0, y1, bx0, bx1 = top + ys.min(), top + ys.max() + 1, x0 + xs.min(), x0 + xs.max() + 1
        if y1 - y0 < 0.3 * pitch or bx1 - bx0 < 0.5 * pitch:
            continue
        boxes.append((int(bx0), int(y0), int(bx1), int(y1)))
    return boxes


def segment(path: Path) -> dict:
    gray = np.asarray(Image.open(path).convert("L"))
    raw = ink_mask(gray)
    pitch = line_pitch(raw)
    ink = clean_components(mask_photos(raw, gray, pitch), pitch)
    pitch = line_pitch(ink)
    gx = find_gutter(ink, pitch)
    cols = [(0, gx), (gx, ink.shape[1])] if gx else [(0, ink.shape[1])]
    lines = []
    for c, (x0, x1) in enumerate(cols):
        for j, box in enumerate(segment_column(ink, x0, x1, pitch)):
            lines.append({"col": c, "idx": j, "box": box})
    return {"page": path.stem, "size": list(gray.shape[::-1]), "pitch": pitch, "gutter": gx, "lines": lines}


def save(path: Path, seg: dict) -> None:
    gray = Image.open(path).convert("L")
    out = HERE / "lines" / seg["page"]
    out.mkdir(parents=True, exist_ok=True)
    for ln in seg["lines"]:
        name = f"{seg['page']}_c{ln['col']}_l{ln['idx']:03d}.png"
        gray.crop(ln["box"]).save(out / name)
        ln["image"] = f"{seg['page']}/{name}"
    ov = gray.convert("RGB")
    d = ImageDraw.Draw(ov)
    for ln in seg["lines"]:
        d.rectangle(ln["box"], outline=(255, 0, 0) if ln["col"] == 0 else (0, 0, 255), width=4)
    if seg["gutter"]:
        d.line([(seg["gutter"], 0), (seg["gutter"], ov.height)], fill=(0, 160, 0), width=4)
    (HERE / "overlay").mkdir(exist_ok=True)
    ov.resize((ov.width // 3, ov.height // 3)).save(HERE / "overlay" / f"{seg['page']}.png")


def main(args: list[str]) -> None:
    paths = sorted((HERE / "pages").glob("*.png")) if args == ["all"] else [Path(a) for a in args]
    db_path = HERE / "lines.json"
    db = json.loads(db_path.read_text(encoding="utf-8")) if db_path.exists() else {}
    for p in paths:
        seg = segment(p)
        save(p, seg)
        db[seg["page"]] = seg
        print(f"{seg['page']}: pitch {seg['pitch']:.0f}, gutter {seg['gutter']}, {len(seg['lines'])} baris "
              f"({sum(l['col'] == 0 for l in seg['lines'])} + {sum(l['col'] == 1 for l in seg['lines'])})", flush=True)
    db_path.write_text(json.dumps(db, ensure_ascii=False, indent=0), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
