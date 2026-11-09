#!/usr/bin/env bash
# Fase 15 (review v3, aturan di CLAUDE.md): rep_nodrop dan rep_bare x 3 seed, satu per satu, lalu baca Kajawen dan analisis.
# Jalankan terlepas dari sesi: setsid nohup bash scripts/run_fase15.sh > out/rep_seeds/fase15.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export NVIDIA_TF32_OVERRIDE=0
PY=.venv-aksara/bin/python
"$PY" scripts/rep_seeds.py fase15
"$PY" scripts/eval_kajawen.py predict rep_nodrop_s1 rep_nodrop_s2 rep_nodrop_s3 rep_bare_s1 rep_bare_s2 rep_bare_s3
"$PY" scripts/rep_seeds.py fase15_analyze
echo "fase 15 selesai $(date '+%F %T')"
