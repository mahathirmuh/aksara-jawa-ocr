"""Tabel CER per seed (NusaAksara cetak dan Kajawen) untuk semua lengan tiga-seed -> docs/paper_v4/tab_seeds_each.tex.

Menjawab catatan review ("tampilkan tiap seed"). Hanya membaca ringkasan yang sudah ada di out/rep_seeds dan out/kajawen.
Isi berkas keluaran DISALIN ke main.tex (paper tidak memakai \\input).
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RS, KJ = ROOT / "out" / "rep_seeds", ROOT / "out" / "kajawen"
ROWS = [("Full recipe", "full"), ("No extra fonts", "nofonts"), ("No syllable spacing", "notrack"), ("No standard spelling", "nostd"),
        ("No scan-like degradations", "noscan"), ("No space removal", "nodrop"), ("None of the factors", "bare"),
        ("Logical order", "logical"), ("kraken, default network", "kraken"), ("kraken, width stride 4", "krakenw4")]


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def values() -> dict[str, tuple[list[float], list[float]]]:
    """lengan -> (CER cetak NusaAksara per seed, CER Kajawen tanpa spasi per seed)."""
    s, f15, lg, kr, kj = (load(RS / "summary.json"), load(RS / "summary_fase15.json"), load(RS / "summary_logical.json"),
                          load(RS / "summary_kraken.json"), load(KJ / "summary.json"))
    out = {arm: (s["cer"][arm]["cetak"], [kj["models"][f"rep_{arm}_s{i}"]["cer"] for i in (1, 2, 3)])
           for arm in ("full", "nofonts", "notrack", "nostd", "noscan")}
    for arm in ("nodrop", "bare"):
        out[arm] = (f15["cer"][f"rep_{arm}"]["cetak"], f15["effects"][f"rep_{arm} - rep_full"]["kajawen"]["cer"])
    out["logical"] = (lg["cer"]["rep_logical"]["cetak"], lg["kajawen"]["cer"]["rep_logical"])
    for arm, key in (("kraken", "default"), ("krakenw4", "w4")):
        out[arm] = (kr["arms"][key]["cer"]["cetak"], kr["arms"][key]["cer_kajawen"])
    assert out["full"][0] == f15["cer"]["rep_full"]["cetak"] == lg["cer"]["rep_full"]["cetak"] == kr["reference"]["cer_printed"]
    return out


def main() -> None:
    data = values()
    lines = []
    for label, arm in ROWS:
        printed, kajawen = data[arm]
        assert len(printed) == len(kajawen) == 3
        lines.append(f"{label} & " + " & ".join(f"{100 * v:.2f}" for v in printed + kajawen) + r" \\")
        if arm in ("full", "bare", "logical"):
            lines.append(r"\midrule")
    target = ROOT / "docs" / "paper_v4" / "tab_seeds_each.tex"
    target.write_text("\n".join(lines[:-1] if lines[-1] == r"\midrule" else lines) + "\n", encoding="utf-8")
    print(target.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
