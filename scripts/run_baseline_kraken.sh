#!/usr/bin/env bash
# Fase 14: baseline kraken (aturan di CLAUDE.md). Lengan berurutan: dua proses sekaligus kehabisan memori GPU (32 GB, terukur 2026-11-08).
# Dijalankan terlepas dari sesi: setsid nohup bash scripts/run_baseline_kraken.sh > out/tmp/baseline/chain.log 2>&1 &
cd "$(dirname "$0")/.."
export NVIDIA_TF32_OVERRIDE=0 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-kraken/bin/python
say() { echo "$(date +%H:%M:%S) $*"; }
say "baseline kraken mulai"
for arch in default w4; do
  $PY scripts/baseline_kraken.py run "$arch" || { say "training $arch GAGAL"; exit 1; }
done
for arch in default w4; do
  $PY scripts/baseline_kraken.py read "$arch" || { say "pembacaan $arch GAGAL"; exit 1; }
done
$PY scripts/baseline_kraken.py analyze || { say "analisis GAGAL"; exit 1; }
say "baseline kraken selesai"
