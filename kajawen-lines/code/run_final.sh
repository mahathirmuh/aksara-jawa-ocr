#!/usr/bin/env bash
# Set uji Kajawen final: tunggu penyelaras align_s4, buat label, lalu satu pembacaan per checkpoint (CPU).
# setsid nohup bash run_final.sh > logs/run_final.log 2>&1 &
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"   # akar repo aksara-jawa-ocr
PY="$REPO/.venv-aksara/bin/python"
KJ="$(cd "$(dirname "$0")" && pwd)"            # kajawen-lines/code
ended() { [ -f "$REPO/out/checkpoints/$1/log.jsonl" ] && grep -q '"event": "end"' "$REPO/out/checkpoints/$1/log.jsonl"; }
say() { echo "$(date +%H:%M:%S) $*"; }

until ended align_s4; do sleep 60; done
say "align_s4 selesai; membuat label Kajawen"
rm -rf "$REPO/data/real/kajawen"
cd "$KJ" && $PY kajawen_align.py "$REPO/out/checkpoints/align_s4/last.pt" --out "$REPO/data/real/kajawen"
n=$(($(wc -l < "$REPO/data/real/kajawen/labels.tsv") - 1))
say "label: $n baris"
[ "$n" -ge 1000 ] || { say "terlalu sedikit baris, berhenti"; exit 1; }

cd "$REPO"
A="fase9_ctrl rep_full_s1 rep_nofonts_s1 rep_notrack_s1 rep_nostd_s1 rep_noscan_s1 rep_full_s2 rep_nofonts_s2"
B="rep_notrack_s2 rep_nostd_s2 rep_noscan_s2 rep_full_s3 rep_nofonts_s3 rep_notrack_s3 rep_nostd_s3 rep_noscan_s3"
for r in $A $B; do until ended "$r" || [ "$r" = fase9_ctrl ]; do sleep 60; done; done
$PY scripts/eval_kajawen.py predict $A &
$PY scripts/eval_kajawen.py predict $B &
wait
say "CRNN selesai dibaca; menunggu attention"
attn_failed() { grep -q "GAGAL\|Traceback\|RuntimeError" "$REPO/out/rep_seeds/attn.log"; }
for s in 1 2 3; do until ended "attn_full_s$s" || attn_failed; do sleep 60; done; done
if attn_failed; then
  say "antrean attention gagal; Kajawen dianalisis tanpa attention"
else
  $PY scripts/eval_kajawen.py predict attn_full_s1 attn_full_s2 &
  $PY scripts/eval_kajawen.py predict attn_full_s3 &
  wait
fi
$PY scripts/eval_kajawen.py analyze
say "Kajawen selesai"
