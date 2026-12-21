#!/usr/bin/env bash
# Fase 13 (aturan di CLAUDE.md repo, ditetapkan sebelum ada angka): label Kajawen dari dua penyelaras alternatif,
# bacaan Kajawen dan val sintetis untuk run urutan logis, lalu analisis. Semua di CPU; training di rep_seeds.py fase13.
# setsid nohup bash run_fase13.sh > logs/run_fase13.log 2>&1 &
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"   # akar repo aksara-jawa-ocr
PY="$REPO/.venv-aksara/bin/python"
KJ="$(cd "$(dirname "$0")" && pwd)"            # kajawen-lines/code
ended() { [ -f "$REPO/out/checkpoints/$1/log.jsonl" ] && grep -q '"event": "end"' "$REPO/out/checkpoints/$1/log.jsonl"; }
say() { echo "$(date +%H:%M:%S) $*"; }

for r in rep_logical_s1 rep_logical_s2 rep_logical_s3 align_noscan_s4 align_nofonts_s4; do
  until ended "$r"; do sleep 60; done
done
say "training fase 13 selesai"

cd "$KJ"
for a in noscan nofonts; do
  out="$REPO/data/real/kajawen_alt_$a"
  if [ ! -f "$out/labels_all.tsv" ]; then
    rm -rf "$out"
    $PY kajawen_align.py "$REPO/out/checkpoints/align_${a}_s4/last.pt" --out "$out"
    say "label penyelaras $a: $(($(wc -l < "$out/labels.tsv") - 1)) baris"
  fi
done

cd "$REPO"
$PY scripts/eval_kajawen.py predict rep_logical_s1 rep_logical_s2 rep_logical_s3
$PY scripts/synth_single_line.py rep_logical_s1 rep_logical_s2 rep_logical_s3
$PY scripts/eval_kajawen.py sensitivity
$PY scripts/rep_seeds.py logical
$PY scripts/rep_seeds.py hier
say "fase 13 selesai"
