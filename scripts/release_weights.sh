#!/usr/bin/env bash
# Rilis bobot model resmi sebagai aset GitHub release (fase 16, syarat 5). JANGAN dijalankan sebelum user memutuskan:
# repo private, dan lisensi font latih tambahan belum jelas. Butuh `gh auth` yang sah.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="${1:-weights-fase9_ctrl}"
CKPT=out/checkpoints/fase9_ctrl/last_snapshot.pt
sha256sum "$CKPT" | tee out/tmp/weights.sha256
cp "$CKPT" out/tmp/aksara-jawa-ocr-fase9_ctrl.pt
gh release create "$TAG" out/tmp/aksara-jawa-ocr-fase9_ctrl.pt out/tmp/weights.sha256 docs/MODEL_CARD.md \
  --title "Weights: fase9_ctrl (CRNN-CTC, printed Javanese script)" --notes-file docs/MODEL_CARD.md
