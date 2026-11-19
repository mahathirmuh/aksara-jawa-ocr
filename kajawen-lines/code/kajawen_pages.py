"""Unduh PDF asli Kajawen (Wikimedia Commons) untuk halaman terpilih dan render halaman itu pada resolusi pindaian asli.

  python kajawen_pages.py           # -> pdf/<berkas>.pdf, pages/<terbitan>_p<N>.png (abu-abu), pages.json
  python kajawen_pages.py selection_fresh.json   # fase 16: halaman set uji segar ditambahkan ke pages.json
"""

import json
import re
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
UA = {"User-Agent": "aksara-jawa-ocr research script (https://github.com/mahathirmuh/aksara-jawa-ocr)"}


def api(**p) -> dict:
    p |= dict(format="json", formatversion="2")
    url = "https://wikisource.org/w/api.php?" + urllib.parse.urlencode(p)
    for attempt in range(5):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60)
            time.sleep(2)
            return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(30 * (attempt + 1))
    raise RuntimeError("API terus menolak (429)")


def download(file_title: str, dest: Path) -> dict:
    info = api(action="query", titles=file_title, prop="imageinfo", iiprop="url|size|sha1")["query"]["pages"][0]["imageinfo"][0]
    if not dest.exists() or dest.stat().st_size != info["size"]:
        req = urllib.request.Request(info["url"].split("?")[0], headers=UA)
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(urllib.request.urlopen(req, timeout=600).read())
        tmp.rename(dest)
        time.sleep(5)
    return {"url": info["url"].split("?")[0], "size": info["size"], "sha1": info["sha1"]}


def native_ppi(pdf: Path, page: int) -> tuple[int, int]:
    """ppi citra pindaian terbesar di halaman itu (PDF berisi foto halaman dalam beberapa potongan mendatar)."""
    out = subprocess.run(["pdfimages", "-list", "-f", str(page), "-l", str(page), str(pdf)], capture_output=True,
                         text=True, check=True).stdout.splitlines()[2:]
    rows = [r.split() for r in out if r.strip()]
    best = max(rows, key=lambda r: int(r[3]) * int(r[4]))
    return int(best[12]), int(best[13])


def main(selection: str = "selection.json") -> None:
    """Render halaman di berkas pilihan; pages.json DITAMBAH (halaman lama tetap), supaya set segar fase 16 ikut terdaftar."""
    sel = json.loads((HERE / selection).read_text(encoding="utf-8"))["pages"]
    (HERE / "pdf").mkdir(exist_ok=True)
    (HERE / "pages").mkdir(exist_ok=True)
    meta_path = HERE / "pages.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    files = sorted({t.split(":", 1)[1].rsplit("/", 1)[0] for t in sel})
    sources = {}
    for f in files:
        dest = HERE / "pdf" / f.replace(" ", "_")
        sources[f] = download("File:" + f, dest)
        print("unduh", f, sources[f]["size"], flush=True)
    for title in sel:
        f, n = title.split(":", 1)[1].rsplit("/", 1)
        pdf = HERE / "pdf" / f.replace(" ", "_")
        key = f"{sel[title]['issue']}_p{int(n):02d}"
        out = HERE / "pages" / f"{key}.png"
        rx, ry = native_ppi(pdf, int(n))
        if not out.exists():
            subprocess.run(["pdftoppm", "-f", n, "-l", n, "-rx", str(rx), "-ry", str(ry), "-gray", "-png", "-singlefile",
                            str(pdf), str(out.with_suffix(""))], check=True)
        meta[key] = {"title": title, "file": f, "page": int(n), "ppi": [rx, ry], **sources[f]}
        print("render", key, rx, ry, flush=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
