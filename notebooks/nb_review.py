"""Analisis untuk menjawab `Review_Paper_Aksara_Jawa_v3_ID.pdf` (fase 15; aturannya di CLAUDE.md, ditetapkan sebelum ada angka).

Semua bagian memakai alih aksara Latin atau bacaan yang sudah ada dan tidak melatih apa pun. Karena alih aksara adalah tahap di luar
OCR, kodenya ada di `notebooks/`, bukan `src/` atau `scripts/` (aturan Scope). Keluaran hanya angka ringkas di `out/review/*.json`:
tidak ada teks label, transliterasi, atau citra NusaAksara.

  python notebooks/nb_review.py pages       # sensitivitas pemilahan halaman cetak / tulisan tangan
  python notebooks/nb_review.py sheets      # lembar buta untuk pemilahan kedua (out/tmp/review/blind/, diabaikan git)
  python notebooks/nb_review.py agreement F # F = JSON {ID: printed|handwritten}: kesepakatan dengan pemilahan pertama
  python notebooks/nb_review.py translit    # penguraian 7,09%: konvensi, tumpang tindih galat, angka dan tanda baca
  python notebooks/nb_review.py corpus      # penyaring round-trip: jumlah terbuang, transliterator pada baris terbuang
  python notebooks/nb_review.py spaces      # CER baseline dengan spasi dibuang (persilangan batang Gambar 4)
  python notebooks/nb_review.py fig5        # gambar galat kualitatif dari baris Kajawen -> docs/paper_v4/fig5_errors.png
"""

import json
import random
import re
import statistics
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

import nb_helpers as nb  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

OUT = ROOT / "out" / "review"
PRED = ROOT / "out" / "rep_seeds" / "pred"
REAL = ROOT / "data" / "real" / "nusaaksara"
TRANSLIT = REAL / "transliteration.json"
BLIND = ROOT / "out" / "tmp" / "review" / "blind"
OFFICIAL = "fase9_ctrl"
KS = (1, 2, 3, 5, 9)
DRAWS = 10_000
E_FAMILY = "eéèêë"
E1 = str.maketrans({c: "e" for c in E_FAMILY})


def load_pred(name: str) -> list[dict]:
    return [json.loads(line) for line in (PRED / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def save(name: str, obj: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(obj, indent=1, ensure_ascii=False)[:6000])


def normalize(text: str, level: int) -> str:
    """Huruf saja, lalu penyetaraan kumulatif: 1 = keluarga e, 2 = huruf ganda jadi satu, 3 = dh -> d dan th -> t."""
    s = nb.letters_only(text)
    if level >= 1:
        s = s.translate(E1)
    if level >= 2:
        s = re.sub(r"(.)\1+", r"\1", s)
    if level >= 3:
        s = s.replace("dh", "d").replace("th", "t")
    return s


def rate(pairs) -> float:
    edits = chars = 0
    for ref, hyp in pairs:
        edits += Levenshtein.distance(ref, hyp)
        chars += len(ref)
    return edits / max(1, chars)


# ----------------------------------------------------------------------------------------------------------------------
# Sensitivitas pemilahan halaman (keberatan utama 3)


def page_table(run: str = OFFICIAL) -> dict:
    ann = nb.fetch_annotations(TRANSLIT)
    table: dict[str, dict] = {}
    for r in load_pred(run):
        p = table.setdefault(r["page"], {"kind": r["kind"], "e": 0, "n": 0, "le": 0, "ln": 0, "lines": 0})
        ref, hyp = nb.letters_only(ann[Path(r["image"]).name]), nb.letters_only(nb.to_latin(r["hyp"]))
        p["e"] += Levenshtein.distance(r["ref"], r["hyp"])
        p["n"] += len(r["ref"])
        p["le"] += Levenshtein.distance(ref, hyp)
        p["ln"] += len(ref)
        p["lines"] += 1
    return table


def printed_cer(table: dict, printed: set, edits: str, chars: str) -> float:
    return sum(table[p][edits] for p in printed) / sum(table[p][chars] for p in printed)


def worst(table: dict, printed: set, k: int, edits: str, chars: str, sign: int) -> float:
    """Membalik k halaman satu per satu, tiap langkah yang paling menggeser CER cetak ke arah `sign`."""
    current = set(printed)
    for _ in range(k):
        best = None
        for p in table:
            trial = current ^ {p}
            if not trial:
                continue
            value = printed_cer(table, trial, edits, chars)
            if best is None or sign * value > sign * best[0]:
                best = (value, trial)
        current = best[1]
    return printed_cer(table, current, edits, chars)


def flips(table: dict, printed: set, pool: list, k: int, edits: str, chars: str, rng: random.Random) -> dict:
    values = sorted(printed_cer(table, printed ^ set(rng.sample(pool, k)), edits, chars) for _ in range(DRAWS))
    return {"mean": statistics.mean(values), "p2.5": values[int(0.025 * DRAWS)], "p97.5": values[int(0.975 * DRAWS) - 1],
            "min": values[0], "max": values[-1]}


def pages() -> dict:
    table = page_table()
    printed = {p for p, v in table.items() if v["kind"] == "cetak"}
    written = set(table) - printed
    metrics = {"script": ("e", "n"), "latin": ("le", "ln")}
    out = {"run": OFFICIAL, "draws": DRAWS, "seed": 0, "pages": {"printed": len(printed), "handwritten": len(written)},
           "lines": {"printed": sum(table[p]["lines"] for p in printed), "handwritten": sum(table[p]["lines"] for p in written)},
           "base": {m: printed_cer(table, printed, *c) for m, c in metrics.items()}, "flip": {}}
    rng = random.Random(0)
    for m, c in metrics.items():
        out["flip"][m] = {}
        for k in KS:
            entry = {"any_page": flips(table, printed, sorted(table), k, *c, rng),
                     "printed_to_handwritten": flips(table, printed, sorted(printed), k, *c, rng),
                     "worst_up": worst(table, printed, k, *c, 1), "worst_down": worst(table, printed, k, *c, -1)}
            if k <= len(written):
                entry["handwritten_to_printed"] = flips(table, printed, sorted(written), k, *c, rng)
            out["flip"][m][str(k)] = entry
    assert round(100 * out["base"]["script"], 2) == 12.34 and round(100 * out["base"]["latin"], 2) == 19.30, out["base"]
    save("page_sensitivity", out)
    return out


def sheets(per_page: int = 4, per_sheet: int = 10) -> dict:
    """Lembar kontak dengan ID acak (tanpa nomor halaman), untuk pemilahan kedua yang buta. Peta ID ada di luar folder lembar."""
    from PIL import Image, ImageDraw, ImageFont

    rows = load_pred(OFFICIAL)
    by_page: dict[str, list[str]] = {}
    for r in rows:
        by_page.setdefault(r["page"], []).append(r["image"])
    rng = random.Random(20261109)
    order = sorted(by_page)
    rng.shuffle(order)
    ids = {page: f"P{i + 1:03d}" for i, page in enumerate(order)}
    BLIND.mkdir(parents=True, exist_ok=True)
    (BLIND.parent / "blind_map.json").write_text(json.dumps(ids, indent=0), encoding="utf-8")
    font = ImageFont.load_default(size=24)  # Noto Sans Javanese tidak punya huruf Latin
    line_h, line_w, cols, gap = 46, 820, 2, 18
    block_h = 34 + per_page * (line_h + 8) + gap
    for s in range(0, len(order), per_sheet):
        chunk = order[s:s + per_sheet]
        n_rows = (len(chunk) + 1) // 2
        sheet = Image.new("RGB", (cols * (line_w + gap) + gap, n_rows * block_h + gap), "white")
        draw = ImageDraw.Draw(sheet)
        for i, page in enumerate(chunk):
            x, y = gap + (i % cols) * (line_w + gap), gap + (i // cols) * block_h
            draw.text((x, y), ids[page], fill=(200, 0, 0), font=font)
            picked = rng.sample(by_page[page], min(per_page, len(by_page[page])))
            yy = y + 34
            for image in picked:
                img = Image.open(REAL / image).convert("L")
                w = max(1, round(img.width * line_h / img.height))
                img = img.resize((min(w, line_w), line_h))
                sheet.paste(img.convert("RGB"), (x, yy))
                yy += line_h + 8
        sheet.save(BLIND / f"sheet_{s // per_sheet + 1:02d}.png")
    return {"pages": len(order), "sheets": (len(order) + per_sheet - 1) // per_sheet}


def agreement(path: str) -> dict:
    ids = json.loads((BLIND.parent / "blind_map.json").read_text(encoding="utf-8"))
    second = json.loads(Path(path).read_text(encoding="utf-8"))
    table = page_table()
    assert set(ids) == set(table) and set(second) == set(ids.values()), "lembar dan jawaban tidak cocok"
    first = {ids[p]: ("printed" if v["kind"] == "cetak" else "handwritten") for p, v in table.items()}
    same = sum(first[i] == second[i] for i in first)
    n = len(first)
    p_first, p_second = [sum(d[i] == "printed" for i in d) / n for d in (first, second)]
    chance = p_first * p_second + (1 - p_first) * (1 - p_second)
    pages_of = {v: k for k, v in ids.items()}
    differ = [i for i in first if first[i] != second[i]]
    # CER cetak bila semua halaman yang tidak disepakati mengikuti pemilahan kedua
    printed = {p for p, v in table.items() if v["kind"] == "cetak"} ^ {pages_of[i] for i in differ}
    out = {"pages": n, "agree": same, "percent": 100 * same / n, "kappa": (same / n - chance) / (1 - chance),
           "disagreements": len(differ),
           "disagreement_lines": sum(table[pages_of[i]]["lines"] for i in differ),
           "first_printed": sum(v == "printed" for v in first.values()), "second_printed": sum(v == "printed" for v in second.values()),
           "printed_cer_if_second": {"script": printed_cer(table, printed, "e", "n"), "latin": printed_cer(table, printed, "le", "ln"),
                                     "lines": sum(table[p]["lines"] for p in printed), "pages": len(printed)}}
    save("page_agreement", out)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Penguraian galat Latin (keberatan utama 7, catatan minor 7)


def by_kind(rows: list[dict], fn) -> dict:
    return {"printed": fn([r for r in rows if r["kind"] == "cetak"]), "handwritten": fn([r for r in rows if r["kind"] == "tulisan tangan"]),
            "all": fn(rows)}


def op_category(op, hyp: str, ref: str) -> str:
    tag, i, j = op
    if tag == "replace":
        a, b = hyp[i], ref[j]
        if a in E_FAMILY and b in E_FAMILY:
            return "e_family"
        if {a, b} <= set("aoå"):
            return "a_o"
        return "other_substitution"
    ch = hyp[i] if tag == "delete" else ref[j]
    text = hyp if tag == "delete" else ref
    pos = i if tag == "delete" else j
    if ch == "h":
        return "dh_th" if pos > 0 and text[pos - 1] in "dt" else "letter_h"
    if (pos > 0 and text[pos - 1] == ch) or (pos + 1 < len(text) and text[pos + 1] == ch):
        return "doubled_letter"
    return "other_indel"


def keep_all(text: str) -> str:
    """Huruf kecil, huruf + angka + koma + titik: dipakai untuk menilai aturan angka dan pada yang tidak dinilai CER huruf saja."""
    return "".join(ch for ch in text.lower() if unicodedata.category(ch).startswith("L") or ch.isdigit() or ch in ",.")


def translit() -> dict:
    ann = nb.fetch_annotations(TRANSLIT)
    greedy = load_pred(OFFICIAL)
    beam = {r["image"]: r["hyp"] for r in load_pred(f"{OFFICIAL}_beam")}
    rows = []
    for r in greedy:
        rows.append({"kind": r["kind"], "human": ann[Path(r["image"]).name], "T_ref": nb.to_latin(r["ref"]),
                     "T_hyp": nb.to_latin(r["hyp"]), "T_beam": nb.to_latin(beam[r["image"]])})
    levels = {"E0_letters_only": 0, "E1_e_family": 1, "E2_doubled": 2, "E3_dh_th": 3}
    out: dict = {"run": OFFICIAL, "note": "E1 sampai E3 kumulatif; selisih terhadap E0 = batas atas bagian konvensi", "levels": {}}
    for name, lv in levels.items():
        out["levels"][name] = {
            source: by_kind(rows, lambda rr: rate((normalize(r["human"], lv), normalize(r[col], lv)) for r in rr))
            for source, col in (("transliterator_alone", "T_ref"), ("greedy", "T_hyp"), ("beam_lm", "T_beam"))}
    base = out["levels"]["E0_letters_only"]["transliterator_alone"]["printed"]
    assert round(100 * base, 2) == 7.09, base

    # Tumpang tindih: galat pengenalan dinilai langsung di ruang Latin (T(keluaran) lawan T(label benar)), tanpa konvensi acuan manusia
    out["additivity"] = {src: by_kind(rows, lambda rr: rate((nb.letters_only(r["T_ref"]), nb.letters_only(r[col])) for r in rr))
                         for src, col in (("greedy", "T_hyp"), ("beam_lm", "T_beam"))}

    # Rincian suntingan (deskriptif, sesudah melihat hasil): transliterator saja lawan acuan manusia
    counts: dict = {}
    for r in rows:
        if r["kind"] != "cetak":
            continue
        ref, hyp = nb.letters_only(r["human"]), nb.letters_only(r["T_ref"])
        for op in Levenshtein.editops(hyp, ref):
            cat = op_category(op, hyp, ref)
            counts[cat] = counts.get(cat, 0) + 1
    total = sum(counts.values())
    out["edit_categories_printed"] = {"total_edits": total, "counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
                                      "share": {k: v / total for k, v in counts.items()}}

    out["with_digits_and_punctuation"] = {
        source: by_kind(rows, lambda rr: rate((keep_all(r["human"]), keep_all(r[col])) for r in rr))
        for source, col in (("transliterator_alone", "T_ref"), ("greedy", "T_hyp"))}
    printed = [r for r in rows if r["kind"] == "cetak"]
    count = lambda col, chars: sum(ch in chars for r in printed for ch in r[col])  # noqa: E731
    out["punctuation_counts_printed"] = {
        "human": {"digits": count("human", "0123456789"), "comma": count("human", ","), "period": count("human", ".")},
        "transliterator": {"digits": count("T_ref", "0123456789"), "comma": count("T_ref", ","), "period": count("T_ref", ".")}}
    save("translit_conventions", out)
    return out


def spaces() -> dict:
    out = {}
    for run in ("rep_base", OFFICIAL):
        rows = [r for r in load_pred(run) if r["kind"] == "cetak"]
        out[run] = {"cer": rate((r["ref"], r["hyp"]) for r in rows),
                    "cer_output_spaces_removed": rate((r["ref"], r["hyp"].replace(" ", "")) for r in rows),
                    "output_spaces": sum(r["hyp"].count(" ") for r in rows), "reference_spaces": sum(r["ref"].count(" ") for r in rows)}
    save("spaces", out)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Penyaring round-trip korpus (keberatan utama 8)


def score_lines(lines: list[tuple]) -> dict:
    res = {"lines": len(lines), "mean_roundtrip_cer": statistics.mean(x[2] for x in lines)}
    for name, lv in (("E0_letters_only", 0), ("E1_e_family", 1), ("E2_doubled", 2), ("E3_dh_th", 3)):
        res[name] = rate((normalize(latin, lv), normalize(nb.to_latin(aks), lv)) for latin, aks, _ in lines)
    return res


def corpus(sample: int = 2000, seed: int = 0) -> dict:
    import src.corpus as c

    c.MAX_PASANGAN_CHAIN = 10**9  # korpus yang dipakai semua run dibangun tanpa batas ini (butir Korpus di CLAUDE.md)
    stats = json.loads(c.STATS_PATH.read_text(encoding="utf-8"))
    rng = random.Random(c.SEED)  # urutan angka acak sama dengan src.corpus.main, jadi barisnya sama persis
    articles, vocab = set(), set()
    for article_id, words in c.iter_paragraphs():
        articles.add(article_id)
        vocab.update(w for w in words if w is not None)
    lookup = {w: (w, aks, back) for w, (aks, back) in c.transliterate_words(vocab).items() if c.valid_aksara(aks)}
    sampler = random.Random(seed)
    rejected, kept, candidates, passed = [], [], 0, 0
    for _, words in c.iter_paragraphs():
        for entries in c.chunk_paragraph(words, lookup, rng):
            candidates += 1
            latin = " ".join(e[0] for e in entries)
            trip = c.roundtrip_cer(latin, " ".join(e[2] for e in entries))
            item = (latin, unicodedata.normalize("NFC", " ".join(e[1] for e in entries)), trip)
            if trip > c.MAX_ROUNDTRIP_CER:
                rejected.append(item)
                continue
            passed += 1
            if len(kept) < sample:  # reservoir: tiap baris lolos punya peluang sama
                kept.append(item)
            elif (j := sampler.randrange(passed)) < sample:
                kept[j] = item
    assert (candidates, passed) == (stats["candidates"], stats["roundtrip_passed"]), (candidates, passed)
    assert len(lookup) == stats["vocab_valid"], len(lookup)
    picked = sampler.sample(rejected, min(sample, len(rejected)))
    out = {"candidates": candidates, "passed": passed, "rejected": len(rejected), "rejected_share": len(rejected) / candidates,
           "threshold": c.MAX_ROUNDTRIP_CER, "sample_seed": seed, "rejected_sample": score_lines(picked), "kept_sample": score_lines(kept)}
    save("corpus_filter", out)
    return out


def fig5(run: str = OFFICIAL, lo: int = 30, hi: int = 55) -> dict:
    """Gambar galat kualitatif: baris Kajawen pada persentil tetap CER baris (tanpa memilih dengan mata); tanpa citra NusaAksara."""
    from PIL import Image, ImageChops, ImageDraw, ImageFont

    from src.align import syllable_diff
    from src.infer import normalize_polarity
    from src.render import load_font, syllable_origins

    rows = [json.loads(x) for x in (ROOT / "out" / "kajawen" / "pred" / f"{run}.jsonl").read_text(encoding="utf-8").splitlines()]
    pool = []
    for r in rows:
        hyp = r["hyp"].replace(" ", "")
        if r["status"] == "kept" and lo <= len(r["ref"]) <= hi:
            pool.append({**r, "hyp": hyp, "cer": Levenshtein.distance(r["ref"], hyp) / len(r["ref"])})
    pool.sort(key=lambda r: (r["cer"], r["image"]))
    quantiles = (0.25, 0.50, 0.75, 0.90)
    picks = [pool[int(q * (len(pool) - 1))] for q in quantiles]
    noto = ROOT / "fonts" / "NotoSansJavanese-Regular.ttf"
    size, crop_h, left, max_w, row_gap = 40, 62, 118, 1300, 26
    jv = load_font(noto, size)
    latin_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 25)
    latin_bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 25)
    tag_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
    jv_h, lat_h = 112, 40
    mark, shade = (0, 0, 0), (222, 222, 222)   # hitam-putih: suku kata galat diarsir, huruf galat tebal bergaris bawah
    blocks = []
    for tag, r in zip("abcd", picks):
        block = Image.new("RGB", (left + max_w, crop_h + 2 * jv_h + lat_h + row_gap + 14), "white")
        draw = ImageDraw.Draw(block)
        crop = normalize_polarity(Image.open(ROOT / "data" / "real" / "kajawen" / r["image"]).convert("L")).convert("RGB")
        w = min(max_w, round(crop.width * crop_h / crop.height))
        block.paste(crop.resize((w, crop_h), Image.LANCZOS), (left, 0))
        draw.text((4, 14), f"({tag})", fill="black", font=tag_font)
        yy = crop_h + 4
        draw.text((4, yy + 32), "Label", fill="black", font=tag_font)
        draw.text((left, yy), r["ref"], fill="black", font=jv)
        yy += jv_h
        draw.text((4, yy + 32), "Output", fill="black", font=tag_font)
        origins = syllable_origins(r["hyp"], jv)
        ends = [x for _, x in origins[1:]] + [jv.getlength(r["hyp"])]
        i = 0
        for seg in syllable_diff(r["ref"], r["hyp"]):
            if seg["s"] == "del":   # suku kata label yang tidak terbaca: segitiga di posisinya
                x = left + (origins[i][1] if i < len(origins) else jv.getlength(r["hyp"]))
                draw.polygon([(x - 7, yy + 104), (x + 7, yy + 104), (x, yy + 90)], fill=mark)
                continue
            if seg["s"] != "ok":
                draw.rectangle([left + origins[i][1], yy + 4, left + ends[i], yy + 100], fill=shade)
            i += 1
        draw.text((left, yy), r["hyp"], fill="black", font=jv)
        yy += jv_h
        draw.text((4, yy + 4), "Latin", fill="black", font=tag_font)
        ref_lat, hyp_lat = nb.to_latin(r["ref"]), nb.to_latin(r["hyp"])
        wrong = {j for t, _, j in Levenshtein.editops(ref_lat, hyp_lat) if t in ("replace", "insert")}
        x = left
        for j, ch in enumerate(hyp_lat):
            font_j = latin_bold if j in wrong else latin_font
            draw.text((x, yy + 2), ch, fill="black", font=font_j)
            if j in wrong:
                draw.line([(x, yy + 33), (x + font_j.getlength(ch), yy + 33)], fill="black", width=2)
            x += font_j.getlength(ch)
        bbox = ImageChops.invert(block.convert("L")).getbbox()
        blocks.append(block.crop((0, 0, bbox[2] + 6, block.height)))
    col = max(b.width for b in blocks)
    gutter = 40
    canvas = Image.new("RGB", (2 * col + gutter, 2 * blocks[0].height), "white")
    for k, b in enumerate(blocks):   # (a) (b) di baris atas, (c) (d) di baris bawah
        canvas.paste(b, ((k % 2) * (col + gutter), (k // 2) * blocks[0].height))
    canvas.save(ROOT / "docs" / "paper_v4" / "fig5_errors.png", dpi=(300, 300), optimize=True)
    return {"pool_lines": len(pool), "quantiles": quantiles, "images": [r["image"] for r in picks],
            "line_cer": [round(100 * r["cer"], 2) for r in picks], "size": canvas.size}


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "agreement":
        agreement(sys.argv[2])
    else:
        result = {"pages": pages, "sheets": sheets, "translit": translit, "corpus": corpus, "spaces": spaces, "fig5": fig5}[cmd]()
        if cmd in ("sheets", "fig5"):
            print(result)


if __name__ == "__main__":
    main()
