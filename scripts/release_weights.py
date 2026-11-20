"""Rilis bobot model resmi ke folder `weights/` repo ini (fase 16, syarat 5; keputusan user 2026-11-20).

  python scripts/release_weights.py        # -> weights/aksara-jawa-ocr-fase9_ctrl.pt + SHA256SUMS

Berkas rilis = checkpoint resmi TANPA keadaan pengoptimal dan jadwal (hanya dipakai untuk melanjutkan latihan): bobot, konfigurasi
model, tokenizer, argumen latihan, langkah. Bobotnya sama persis dengan `out/checkpoints/fase9_ctrl/last_snapshot.pt`, dan berkasnya
dibaca `src.infer.load_checkpoint` tanpa perubahan. Lisensi bobot: CC BY-NC 4.0 (`weights/LICENSE`).
"""

import hashlib
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SOURCE = ROOT / "out" / "checkpoints" / "fase9_ctrl" / "last_snapshot.pt"
TARGET = ROOT / "weights" / "aksara-jawa-ocr-fase9_ctrl.pt"
KEEP = ("model", "model_config", "tokenizer", "args", "step", "best_cer")
DROP = ("optimizer", "scheduler")


def slim(checkpoint: dict) -> dict:
    """Checkpoint untuk dibaca saja: kunci di luar KEEP dan DROP ditolak supaya tidak ada isi yang ikut terbit tanpa diperiksa."""
    unknown = set(checkpoint) - set(KEEP) - set(DROP)
    if unknown:
        raise ValueError(f"kunci checkpoint yang belum diperiksa: {sorted(unknown)}")
    return {k: checkpoint[k] for k in KEEP}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    full = torch.load(SOURCE, map_location="cpu", weights_only=False)
    TARGET.parent.mkdir(exist_ok=True)
    torch.save(slim(full), TARGET)
    back = torch.load(TARGET, map_location="cpu", weights_only=True)  # berkas rilis hanya berisi tensor dan tipe dasar
    assert back["model"].keys() == full["model"].keys()
    assert all(torch.equal(back["model"][k], v) for k, v in full["model"].items()), "bobot rilis berbeda dari checkpoint resmi"
    digest = sha256(TARGET)
    (TARGET.parent / "SHA256SUMS").write_text(f"{digest}  {TARGET.name}\n", encoding="utf-8")
    print(f"{TARGET.relative_to(ROOT)}: {TARGET.stat().st_size / 2**20:.1f} MiB, sha256 {digest}")
    print(f"sumber {SOURCE.relative_to(ROOT)}: sha256 {sha256(SOURCE)}, langkah {full['step']}")


if __name__ == "__main__":
    main()
