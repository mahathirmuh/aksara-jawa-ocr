"""Fase 12, antrean GPU sesudah replikasi 3 seed: penyelaras Kajawen + pembanding attention (aturan di CLAUDE.md).

1. tunggu `scripts/rep_seeds.py run` selesai (out/rep_seeds/run.log);
2. paralel: `align_s4` (resep full, seed 4; penyelaras label Kajawen, TIDAK dievaluasi) dan `attn_overfit32` (sanity);
3. sanity attention: inferensi SATU BARIS pada 32 sampel overfit harus < 1% CER (1.000 langkah, lalu 3.000 bila belum
   lulus), kalau tidak jalur attention berhenti;
4. `attn_base` (resep rep_base), lalu `attn_full_s1..3` (resep full dari attn_base/best.pt, 2 paralel);
5. prediksi 745 baris NusaAksara dan set Kajawen untuk attn_full_s1..3 (CPU, satu pembacaan per checkpoint), ringkasan.

  setsid nohup python scripts/run_fase12_attn.py > out/rep_seeds/attn.log 2>&1 &
"""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "scripts"))

import rep_seeds as R  # noqa: E402

LOGS = R.OUT / "logs"
ENV = {**os.environ, "NVIDIA_TF32_OVERRIDE": "0", "PYTHONUNBUFFERED": "1"}


def wait_replication() -> None:
    log = R.OUT / "run.log"
    while True:
        text = log.read_text(encoding="utf-8") if log.exists() else ""
        if "semua run dan prediksi selesai" in text:
            return
        if "Traceback" in text or "RuntimeError" in text:
            raise SystemExit("replikasi gagal; antrean attention tidak dijalankan")
        time.sleep(60)


def train(module: str, name: str, args: list[str], init: str | None = None, seed: int | None = None,
          workers: int = R.WORKERS) -> None:
    if R.finished(name):
        R.say(f"{name}: sudah selesai, dilewati")
        return
    cmd = [sys.executable, "-m", module, "--run", name, *args, "--workers", str(workers)]
    if init:
        cmd += ["--init", init]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    if (R.CKPT / name / "last.pt").exists():
        cmd.append("--resume")
    LOGS.mkdir(parents=True, exist_ok=True)
    R.say(f"{name}: mulai")
    with open(LOGS / f"{name}.out", "a", encoding="utf-8") as out:
        out.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        out.flush()
        code = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=ENV).returncode
    if code:
        raise RuntimeError(f"{name}: training gagal (exit {code}), lihat {LOGS / (name + '.out')}")
    R.say(f"{name}: selesai")


def check_overfit(name: str = "attn_overfit32") -> float:
    """Inferensi satu baris (tanpa padding batch) pada 32 sampel yang dihafal, checkpoint AKHIR; sama dengan gerbang 4a CRNN.

    Bukan best.pt: best.pt dipilih dari val batch saat training, dan pada dekoder attention val batch menyesatkan (terukur
    2026-11-07, attn_dbg_long: val batch 12,4% karena satu sampel berpadding mengulang suku kata terakhir, sedangkan
    inferensi satu baris 0,28%; best.pt attn_overfit32 = langkah 25, keluaran nyaris kosong)."""
    import torch

    from src import train as T
    from src.decode import cer
    from src.seq2seq import load_attn, strip
    from src.tokenizer import TOKENIZER_PATH, Tokenizer, nfc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, tok = load_attn(R.CKPT / name / "last.pt", device)
    args = T.parse_args(["--overfit", "32"])
    _, val_ds = T.build_datasets(args, Tokenizer.load(TOKENIZER_PATH))
    refs, hyps = [], []
    for i in range(len(val_ds)):
        item = val_ds[i]
        if item is None:
            continue
        x, y = item
        out = model.greedy(x.unsqueeze(0).to(device))[0].tolist()
        hyps.append(nfc(tok.decode(strip(out, model.eos, model.n_chars))))
        refs.append(nfc(tok.to_logical(tok.decode(y.tolist()))))
    score = cer(refs, hyps)
    exact = sum(r == h for r, h in zip(refs, hyps))
    (R.OUT / f"{name}_check.json").write_text(json.dumps({"cer_single_line": score, "exact": exact, "n": len(refs),
                                                          "errors": [(r, h) for r, h in zip(refs, hyps) if r != h][:10]},
                                                         ensure_ascii=False, indent=1), encoding="utf-8")
    R.say(f"{name}: inferensi satu baris CER {score:.4%}, {exact}/{len(refs)} persis")
    return score


def main() -> None:
    wait_replication()
    R.say("replikasi selesai; antrean attention + penyelaras mulai")
    base_init = str((R.CKPT / "rep_base" / "best.pt").relative_to(ROOT))
    with ThreadPoolExecutor(2) as pool:
        aligner = pool.submit(train, "src.train", "align_s4", R.ARMS["full"], base_init, 4)
        pool.submit(train, "src.train_seq2seq", "attn_overfit32", ["--overfit", "32", "--epochs", "1000",
                                                                    "--eval-every", "25"], None, None, 2).result()
        passed = check_overfit("attn_overfit32") < 0.01
        if not passed:
            # 2026-11-07: 1.000 langkah (anggaran 4a CRNN) GAGAL (116%), tetapi loss latih masih turun. Dekoder
            # autoregresif menghafal lebih lambat, jadi sanity yang sama diulang dengan 3.000 langkah sebelum menyimpulkan
            # bug struktural. Kriteria tidak berubah: < 1% CER inferensi satu baris.
            R.say("attn_overfit32 belum lulus dalam 1.000 langkah; diulang 3.000 langkah (attn_dbg_long)")
            pool.submit(train, "src.train_seq2seq", "attn_dbg_long", ["--overfit", "32", "--epochs", "3000",
                                                                       "--eval-every", "50"], None, None, 1).result()
            passed = check_overfit("attn_dbg_long") < 0.01
        if not passed:
            R.say("sanity attention GAGAL (>= 1%) juga dengan 3.000 langkah: bug struktural, jalur attention berhenti (aturan 4a)")
            aligner.result()
            return
        pool.submit(train, "src.train_seq2seq", "attn_base", R.BASE).result()
        attn_init = str((R.CKPT / "attn_base" / "best.pt").relative_to(ROOT))
        aligner.result()
        jobs = [pool.submit(train, "src.train_seq2seq", f"attn_full_s{s}", R.ARMS["full"], attn_init, s) for s in R.SEEDS]
        for j in jobs:
            j.result()
    R.say("training attention selesai; prediksi NusaAksara")
    R.analyze_attn()
    R.say("prediksi Kajawen attention (satu pembacaan per checkpoint)")
    for cmd in (["predict", *(f"attn_full_s{s}" for s in R.SEEDS)], ["analyze"]):
        subprocess.run([sys.executable, "scripts/eval_kajawen.py", *cmd], cwd=ROOT, check=True, env=ENV)
    R.say("antrean fase 12 attention selesai")


if __name__ == "__main__":
    main()
