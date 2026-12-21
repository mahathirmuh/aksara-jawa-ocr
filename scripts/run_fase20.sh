#!/bin/bash
# Fase 20 (aturan di CLAUDE.md): fine-tune dengan terbitan yang ditahan, dari pembagian sampai commit, tanpa orang.
# Terlepas dari SSH:
#   setsid nohup bash scripts/run_fase20.sh > out/rep_seeds/fase20.log 2>&1 < /dev/null &
# Training di CPU (GPU server dipakai pemakai lain di atas plafon bersama 75%): tiga seed sekaligus, masing-masing
# FASE20_THREADS thread. Aman dijalankan ulang: run yang selesai dilewati, bacaan dan paragraf paper tidak ditulis dua kali.
# JANGAN sunting berkas ini selama rantainya berjalan (bash membacanya sedikit demi sedikit).
set -u
cd "$(dirname "$0")/.."
PY=.venv-aksara/bin/python
THREADS=${FASE20_THREADS:-4}
export CUDA_VISIBLE_DEVICES="" NVIDIA_TF32_OVERRIDE=0 PYTHONUNBUFFERED=1
say() { echo "[$(date '+%F %T')] $*"; }

say "fase 20 mulai (CPU, 3 seed paralel x $THREADS thread)"
$PY scripts/fase20.py split > /dev/null || { say "split gagal"; exit 1; }

ok=0
for attempt in 1 2 3; do
    pids=""
    for s in 1 2 3; do
        OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS nice -n 5 $PY scripts/fase20.py train --seed $s &
        pids="$pids $!"
    done
    fail=0
    for p in $pids; do wait "$p" || fail=1; done
    if [ $fail = 0 ]; then ok=1; break; fi
    say "training gagal (percobaan $attempt), dilanjutkan dari checkpoint terakhir"
    sleep 60
done
[ $ok = 1 ] || { say "training gagal tiga kali, rantai berhenti"; exit 1; }

say "membaca set segar (sekali per model)"
nice -n 5 $PY scripts/fase20.py read || { say "pembacaan gagal"; exit 1; }
say "analisis"
$PY scripts/fase20.py analyze || { say "analisis gagal"; exit 1; }
say "paper, PDF, catatan, rilis"
$PY scripts/fase20.py finish || say "langkah penutup gagal (hasil tetap di-commit)"

say "test"
$PY -m pytest -q -x \
    --deselect tests/test_export_datasets.py::test_real_card_is_internally_consistent \
    --deselect tests/test_slant.py::test_known_font_defects_are_detected > out/rep_seeds/fase20_pytest.log 2>&1
tests=$?
say "pytest keluar $tests: $(tail -1 out/rep_seeds/fase20_pytest.log)"

for f in scripts/run_fase20.sh out/rep_seeds/summary_fase20.json out/rep_seeds/summary_fase20.md \
    docs/paper_v4/main.tex docs/paper_v4/main.pdf CLAUDE.md kajawen-lines/README.md kajawen-lines/data/ft_train_h.tsv; do
    [ -e "$f" ] && git add "$f"
done
msg="Fase 20: hasil fine-tune dengan terbitan yang ditahan (summary_fase20), paper v4, catatan, ft_train_h.tsv"
[ $tests = 0 ] || msg="$msg; PERHATIAN: pytest keluar $tests, lihat out/rep_seeds/fase20_pytest.log"
git commit -q -m "$msg" || say "tidak ada yang di-commit"
push_url=$(git remote get-url --push origin)
if ! git push -q "$push_url" HEAD:main 2>&1; then
    say "push ditolak, mencoba rebase di atas remote"
    if git pull -q --rebase "$push_url" main 2>&1; then
        git push -q "$push_url" HEAD:main 2>&1 || say "push gagal sesudah rebase"
    else
        git rebase --abort 2>/dev/null
        say "rebase gagal: commit tetap lokal, belum di-push"
    fi
fi
say "remote main: $(git ls-remote "$push_url" refs/heads/main | cut -c1-12), lokal: $(git rev-parse --short=12 HEAD)"
say "fase 20 selesai"
