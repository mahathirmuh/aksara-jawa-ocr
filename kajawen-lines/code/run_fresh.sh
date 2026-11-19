#!/usr/bin/env bash
# Fase 16: set uji segar Kajawen (selection_fresh.json): render, potong, labeli dengan penyelaras align_s4 -> data/real/kajawen_fresh.
# setsid nohup bash run_fresh.sh > logs/run_fresh.log 2>&1 &
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; PY="$REPO/.venv-aksara/bin/python"; KJ="$(cd "$(dirname "$0")" && pwd)"
cd "$KJ"
say() { echo "$(date +%H:%M:%S) $*"; }
say "render halaman segar"
$PY kajawen_pages.py selection_fresh.json
PAGES=$($PY -c "import json; s=json.load(open('selection_fresh.json'))['pages']; print(' '.join(sorted(f\"{v['issue']}_p{int(t.rsplit('/',1)[1]):02d}\" for t,v in s.items())))")
say "potong baris: $PAGES"
$PY kajawen_segment.py $(for p in $PAGES; do echo pages/$p.png; done)
say "penyelaras align_s4 -> data/real/kajawen_fresh"
rm -rf "$REPO/data/real/kajawen_fresh"
$PY kajawen_align.py "$REPO/out/checkpoints/align_s4/last.pt" --out "$REPO/data/real/kajawen_fresh" --pages $PAGES
say "selesai: $(($(wc -l < "$REPO/data/real/kajawen_fresh/labels.tsv") - 1)) baris kept"
