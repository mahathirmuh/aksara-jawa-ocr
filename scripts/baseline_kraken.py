"""Fase 14: baseline toolkit kraken pada data sintetis yang SAMA dengan CRNN replikasi (aturan di CLAUDE.md, sebelum ada angka).

Jaringan, pengoptimal, praproses, dan dekoder milik kraken; yang diganti hanya sumber data pelatihnya: `SyntheticLines` yang
sama dengan `rep_base`/`rep_full`, dirender saat diminta (citra latih tidak pernah ditulis ke disk). Bobot akhir disimpan sebagai
`out/checkpoints/<run>/last.safetensors` dan dibaca skrip evaluasi lama lewat `rep_seeds.load_reader`.

Dijalankan dengan venv kraken (torch-nya sendiri); `analyze` juga jalan di `.venv-aksara`:

  .venv-kraken/bin/python scripts/baseline_kraken.py overfit default     # sanity: 32 sampel, CER satu baris < 1%
  .venv-kraken/bin/python scripts/baseline_kraken.py run default         # tahap dasar lalu 3 seed
  .venv-kraken/bin/python scripts/baseline_kraken.py read default        # sekali per model: NusaAksara, Kajawen, sintetis bersih
  .venv-kraken/bin/python scripts/baseline_kraken.py analyze             # -> out/rep_seeds/summary_kraken.{json,md}

ARCH: `default` (jaringan bawaan persis, run `kraken_*`) atau `w4` (langkah lebar 4, run `krakenw4_*`).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")  # FP32, seperti semua run pembanding (lihat CLAUDE.md)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "scripts"))

from rep_seeds import (  # noqa: E402
    BASE, CKPT, FULL, KINDS, OUT, SEEDS, WORKERS, base_record, cer, finished, fmt_effect, hier_ci, kajawen_rows, load_pred, ned,
    paired, predict_run, say,
)

PREFIX = {"default": "kraken", "w4": "krakenw4"}
BATCH = 32
BASE_STEPS = 3_000
EXTENDED_STEPS = 9_000  # perpanjangan sekali bila tahap dasar belum konvergen
FULL_STEPS = 3_000
BASE_EVAL = 250
FULL_EVAL = 1_000
TARGET_CER = 0.005  # berhenti lebih awal, seperti rep_base
CONVERGED_CER = 0.02  # di atas ini tahap dasar diperpanjang sekali
OVERFIT_LINES = 32
OVERFIT_STEPS = 3_000
OVERFIT_TARGET = 0.01


def w4_spec(spec: str) -> str:
    """Satu-satunya perubahan lengan `w4`: pooling KETIGA tidak lagi memperkecil lebar (langkah lebar 8 -> 4)."""
    parts = spec.split(" Mp2,2 ")
    if len(parts) != 4:
        raise ValueError(f"spesifikasi tak terduga: {spec}")
    return " Mp2,2 ".join(parts[:3]) + " Mp2,1 " + parts[3]


def spec_for(arch: str) -> str:
    from kraken.configs import VGSLRecognitionTrainingConfig

    spec = VGSLRecognitionTrainingConfig().spec
    return spec if arch == "default" else w4_spec(spec)


class SynthGT:
    """Kontrak dataset pelatihan kraken (`GroundTruthDataset`) di atas `SyntheticLines`: citra dirender saat diminta.

    Teks tetap urutan logis NFC (label `SyntheticLines.sample`); kraken tidak melakukan reorder visual pada aksara LTR.
    Render yang gagal diganti baris berikutnya (seperti `SyntheticLines.__getitem__`); galat render lain tetap dilempar.
    """

    seg_type = "bbox"
    im_mode = "L"

    def __init__(self, source, charset: str, cache: bool = False):
        self.source = source
        self.alphabet = Counter({c: 1 for c in charset})
        self.transforms = None
        self.codec = None
        self.cache = {} if cache else None  # hanya untuk sumber deterministik (overfit: 1 langkah per epoch, tanpa worker)

    def encode(self, codec=None) -> None:
        from kraken.lib.codec import PytorchCodec

        self.codec = codec or PytorchCodec("".join(self.alphabet))

    def no_encode(self) -> None:
        self.codec = None

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, idx: int) -> dict:
        from kraken.lib.functional_im_transforms import text_whitespace_normalize

        from src.render import EmptyRender, RenderClipped

        if self.cache is not None and idx in self.cache:
            x, text = self.cache[idx]
            return {"image": x, "target": text if self.codec is None else self.codec.encode(text)}
        n = len(self)
        for k in range(100):
            try:
                img, text = self.source.sample((idx + k) % n)
            except (RenderClipped, EmptyRender):
                continue
            try:
                x = self.transforms(img)
            except Exception:  # pembuangan sampel yang gagal dipraproses meniru GroundTruthDataset kraken
                continue
            text = text_whitespace_normalize(text)
            if self.cache is not None:
                self.cache[idx] = (x, text)
            return {"image": x, "target": text if self.codec is None else self.codec.encode(text)}
        raise RuntimeError(f"100 baris berturut-turut gagal dirender mulai indeks {idx}")


def data_module(data_config, train_gt, val_gt):
    """Data module kraken asli, hanya sumber datanya yang diganti (induknya membaca berkas di __init__)."""
    import lightning as L
    from kraken.train.vgsl import VGSLRecognitionDataModule
    from torch.utils.data import Subset

    class SynthData(VGSLRecognitionDataModule):
        def __init__(self, data_config):  # noqa: D107
            L.LightningDataModule.__init__(self)
            self.save_hyperparameters({"data_config": data_config})
            self.train_set = Subset(train_gt, range(len(train_gt)))
            self.val_set = Subset(val_gt, range(len(val_gt)))

    return SynthData(data_config)


def recipe_args(recipe: str, name: str, seed: int):
    from src.train import parse_args

    if recipe == "overfit":
        return parse_args(["--run", name, "--overfit", str(OVERFIT_LINES), "--seed", str(seed)])
    return parse_args({"base": BASE, "full": FULL}[recipe] + ["--run", name, "--seed", str(seed)])


def train(name: str, recipe: str, arch: str, seed: int, steps: int, eval_every: int, init: Path | None = None,
          target: float | None = None, workers: int = WORKERS, cache: bool = False) -> None:
    """Satu tahap pelatihan lewat pelatih kraken (`KrakenTrainer`, `VGSLRecognitionModel`)."""
    import lightning as L
    import torch
    from kraken.configs import VGSLRecognitionTrainingConfig, VGSLRecognitionTrainingDataConfig
    from kraken.models.convert import convert_models
    from kraken.train import KrakenTrainer
    from kraken.train.vgsl import VGSLRecognitionModel
    from lightning.pytorch.callbacks import ModelCheckpoint

    from src.tokenizer import Tokenizer
    from src.train import TOKENIZER_PATH, build_datasets

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run_dir = CKPT / name
    if run_dir.exists():
        if finished(name):
            say(f"{name}: sudah selesai, dilewati")
            return
        shutil.rmtree(run_dir)  # run yang terputus diulang dari awal
    run_dir.mkdir(parents=True, exist_ok=True)
    L.seed_everything(seed, workers=True)
    args = recipe_args(recipe, name, seed)
    tok = Tokenizer.load(TOKENIZER_PATH)
    train_ds, val_ds = build_datasets(args, tok)
    train_gt = SynthGT(train_ds, tok.charset, cache=cache)
    val_gt = SynthGT(val_ds, tok.charset, cache=cache)

    log_path = run_dir / "log.jsonl"
    start = time.time()

    def write(**record) -> None:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**record, "t": round(time.time() - start, 1)}) + "\n")

    write(event="start", recipe=recipe, arch=arch, seed=seed, steps=steps, spec=spec_for(arch), init=str(init) if init else None,
          fonts=[Path(p).name for p in train_ds.font_paths], lines=len(train_ds))

    class RunLog(L.Callback):
        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            if trainer.global_step % 100 == 0:
                loss = trainer.callback_metrics.get("train_loss_step")
                write(event="loss", step=trainer.global_step, loss=None if loss is None else float(loss) / BATCH)

        def on_validation_end(self, trainer, module):
            if trainer.sanity_checking:
                return
            val_cer = 1.0 - float(trainer.callback_metrics["val_accuracy"])
            write(event="val", step=trainer.global_step, val_cer=val_cer)
            say(f"{name}: langkah {trainer.global_step}, val CER {100 * val_cer:.2f}%")
            if target is not None and val_cer < target:
                trainer.should_stop = True

    checkpoint = ModelCheckpoint(dirpath=run_dir, filename="best", monitor="val_metric", mode="max", save_top_k=1, save_last=True,
                                 auto_insert_metric_name=False)
    trainer = KrakenTrainer(accelerator="gpu", devices=1, precision="32-true", max_steps=steps, max_epochs=-1, min_epochs=0,
                            val_check_interval=eval_every, check_val_every_n_epoch=None, enable_progress_bar=False,
                            enable_summary=False, enable_model_summary=False, num_sanity_val_steps=0,
                            gradient_clip_val=VGSLRecognitionTrainingConfig().gradient_clip_val, deterministic=False,
                            callbacks=[checkpoint, RunLog()])
    config = VGSLRecognitionTrainingConfig(batch_size=BATCH, spec=spec_for(arch), quit="fixed", checkpoint_path=str(run_dir))
    data_config = VGSLRecognitionTrainingDataConfig(format_type="path", training_data=[], num_workers=workers)
    data = data_module(data_config, train_gt, val_gt)
    if init is None:
        with trainer.init_module(empty_init=True):
            model = VGSLRecognitionModel(config)
    else:
        model = VGSLRecognitionModel.load_from_weights(str(init), config)
    trainer.fit(model, data)

    for src, dst in ((checkpoint.best_model_path, "best.safetensors"), (checkpoint.last_model_path, "last.safetensors")):
        convert_models([src], run_dir / dst, weights_format="safetensors")
    for ckpt in run_dir.glob("*.ckpt"):
        ckpt.unlink()
    write(event="end", step=trainer.global_step)
    say(f"{name}: selesai di langkah {trainer.global_step}")


def run_names(arch: str) -> list[str]:
    return [f"{PREFIX[arch]}_full_s{s}" for s in SEEDS]


def stage(name: str, **kwargs) -> None:
    """Satu tahap di proses sendiri: memori GPU bersih tiap tahap (terukur: satu proses untuk semua tahap menumpuk 20 -> 28,6 GiB)."""
    kwargs = {k: str(v) if isinstance(v, Path) else v for k, v in kwargs.items()}
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "_stage", json.dumps({"name": name, **kwargs})], check=True)


def run(arch: str) -> None:
    """Tahap dasar (bila belum konvergen: diperpanjang sekali, run `_ext`), lalu 3 seed dari bobot dasar terbaik."""
    base = f"{PREFIX[arch]}_base"
    stage(base, recipe="base", arch=arch, seed=0, steps=BASE_STEPS, eval_every=BASE_EVAL, target=TARGET_CER)
    init = CKPT / base / "best.safetensors"
    best = base_record(base)["best_val"]
    if best >= CONVERGED_CER:
        say(f"{base}: belum konvergen (val terbaik {100 * best:.2f}%), diperpanjang sekali sampai {EXTENDED_STEPS} langkah total")
        ext = f"{base}_ext"
        stage(ext, recipe="base", arch=arch, seed=0, steps=EXTENDED_STEPS - BASE_STEPS, eval_every=BASE_EVAL, init=init, target=TARGET_CER)
        if base_record(ext)["best_val"] < best:
            init = CKPT / ext / "best.safetensors"
    for seed, name in zip(SEEDS, run_names(arch)):
        stage(name, recipe="full", arch=arch, seed=seed, steps=FULL_STEPS, eval_every=FULL_EVAL, init=init)


def load_kraken_reader(path, device: str = "cpu"):
    """Jalur inferensi kraken: satu BBoxLine seluas citra (padding, normalisasi garis tengah, dekoder greedy bawaan).

    `normalize_polarity` sama dengan CRNN, supaya potongan berlatar gelap tidak jadi kelemahan yang hanya menimpa kraken.
    """
    from kraken.configs import RecognitionInferenceConfig
    from kraken.containers import BBoxLine, Segmentation
    from kraken.models import load_models

    from src.infer import normalize_polarity
    from src.tokenizer import nfc

    net = next(m for m in load_models(str(path)) if "recognition" in m.model_type)
    net.prepare_for_inference(RecognitionInferenceConfig(accelerator="gpu" if device == "cuda" else "cpu", device=1,
                                                         batch_size=1, num_line_workers=0))

    def read(img) -> str:
        img = normalize_polarity(img)
        seg = Segmentation(type="bbox", imagename="line", text_direction="horizontal-lr", script_detection=False,
                           lines=[BBoxLine(id="0", bbox=(0, 0, img.width, img.height))])
        return nfc(list(net.predict(img, seg))[0].prediction)

    return read


def overfit(arch: str) -> None:
    """Sanity sebelum training penuh: hafal 32 sampel, lulus bila CER inferensi SATU BARIS < 1%."""
    from src.decode import cer as text_cer
    from src.tokenizer import Tokenizer
    from src.train import TOKENIZER_PATH, build_datasets

    name = f"{PREFIX[arch]}_overfit"
    train(name, "overfit", arch, 0, OVERFIT_STEPS, 50, target=OVERFIT_TARGET, workers=0, cache=True)
    tok = Tokenizer.load(TOKENIZER_PATH)
    train_ds, _ = build_datasets(recipe_args("overfit", name, 0), tok)
    read = load_kraken_reader(CKPT / name / "best.safetensors", "cuda")
    samples = [train_ds.sample(i) for i in range(len(train_ds))]
    refs = [text for _, text in samples]
    hyps = [read(img) for img, _ in samples]
    value = text_cer(refs, hyps)
    exact = sum(r == h for r, h in zip(refs, hyps))
    with (CKPT / name / "log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "single_line", "cer": value, "exact": exact, "lines": len(refs)}) + "\n")
    say(f"{name}: CER inferensi satu baris {100 * value:.2f}% ({exact}/{len(refs)} persis) -> {'LULUS' if value < OVERFIT_TARGET else 'GAGAL'}")


def synthetic(runs: list[str], lines: int = 200) -> None:
    """CER satu baris pada val sintetis bersih: citra sama dengan `scripts/synth_single_line.py`, ditulis ke laporan yang sama."""
    import src.train as T
    from src.decode import cer as text_cer
    from src.tokenizer import TOKENIZER_PATH, Tokenizer
    from synth_single_line import OUT as SYNTH, references

    tok = Tokenizer.load(TOKENIZER_PATH)
    _, val = T.build_datasets(T.parse_args(["--val-lines", str(lines)]), tok)
    indices = [i for i in range(len(val)) if val[i] is not None]
    refs = references([val[i] for i in indices], tok)
    images = [val.sample(i)[0] for i in indices]
    report = json.loads(SYNTH.read_text(encoding="utf-8")) if SYNTH.exists() else {}
    for run_name in runs:
        read = load_kraken_reader(CKPT / run_name / "last.safetensors", "cuda")
        hyps = [read(img) for img in images]
        report[run_name] = {"lines": len(refs), "cer": text_cer(refs, hyps), "exact": sum(r == h for r, h in zip(refs, hyps)),
                            "runaway": sum(len(h) > 1.5 * len(r) for r, h in zip(refs, hyps))}
        say(f"{run_name}: sintetis bersih {report[run_name]}")
    SYNTH.write_text(json.dumps(report, indent=1), encoding="utf-8")


def read_all(arch: str) -> None:
    """Sekali per model: 745 baris NusaAksara, semua potongan Kajawen, dan val sintetis bersih."""
    import eval_kajawen as ek
    import kajawen_checks as kc

    runs = run_names(arch)
    for name in runs:
        predict_run(name)
    ek.predict(runs, "cuda")
    for name in runs:
        n = ek.read_missing(name, kc.all_crops(), kc.RELEASE / "data", ek.readings(name))
        say(f"{name}: {n} potongan Kajawen tak berlabel dibaca")
    synthetic(runs)


def effect(a: dict, b: dict, resamples: int) -> dict:
    out = paired(a, b, SEEDS, resamples)
    out["ci95_hier"] = hier_ci(a, b, SEEDS, resamples)
    return out


def analyze(resamples: int = 10_000) -> dict:
    """Kraken - CRNN `rep_full`: titik akhir utama (cetak NusaAksara) dan sekunder, aturan di CLAUDE.md."""
    import kajawen_checks as kc

    pick = lambda runs, k: {s: [r for r in runs[s] if KINDS[k](r)] for s in SEEDS}  # noqa: E731
    full = {s: load_pred(f"rep_full_s{s}") for s in SEEDS}
    kj_full = {s: kajawen_rows(f"rep_full_s{s}") for s in SEEDS}
    refs = kc.page_texts()
    page_full = {s: kc.page_rows(f"rep_full_s{s}", refs) for s in SEEDS}
    synth_path = OUT / "synthetic_single_line.json"
    synth = json.loads(synth_path.read_text(encoding="utf-8")) if synth_path.exists() else {}
    summary = {"seeds": list(SEEDS), "reference": {"cer_printed": [cer([r for r in full[s] if KINDS["cetak"](r)]) for s in SEEDS],
                                                   "cer_kajawen": [cer(kj_full[s]) for s in SEEDS],
                                                   "cer_page": [cer(page_full[s]) for s in SEEDS],
                                                   "synthetic": [synth.get(f"rep_full_s{s}", {}).get("cer") for s in SEEDS]},
               "arms": {}}
    lines = ["| lengan | cetak s1/s2/s3 | NED cetak | tulisan tangan | semua | Kajawen tanpa spasi | halaman Kajawen | sintetis bersih |",
             "|---|---|---|---|---|---|---|---|"]
    fmt = lambda xs: " / ".join("--" if x is None else f"{100 * x:.2f}" for x in xs)  # noqa: E731
    rows_full = pick(full, "cetak")
    lines.append(f"| rep_full | {fmt(summary['reference']['cer_printed'])} | {fmt([ned(rows_full[s]) for s in SEEDS])} | "
                 f"{fmt([cer([r for r in full[s] if KINDS['tulisan tangan'](r)]) for s in SEEDS])} | "
                 f"{fmt([cer(full[s]) for s in SEEDS])} | {fmt(summary['reference']['cer_kajawen'])} | "
                 f"{fmt(summary['reference']['cer_page'])} | {fmt(summary['reference']['synthetic'])} |")
    effects = ["", "| selisih | per seed (poin) | rata-rata | SK 95% halaman | berbeda nyata |", "|---|---|---|---|---|"]
    for arch, prefix in PREFIX.items():
        names = {s: f"{prefix}_full_s{s}" for s in SEEDS}
        if not all((OUT / "pred" / f"{n}.jsonl").exists() for n in names.values()):
            continue
        arm = {s: load_pred(names[s]) for s in SEEDS}
        kj = {s: kajawen_rows(names[s]) for s in SEEDS}
        page = {s: kc.page_rows(names[s], refs) for s in SEEDS}
        printed = effect(pick(arm, "cetak"), pick(full, "cetak"), resamples)
        kajawen = effect(kj, kj_full, resamples)
        pages = {"issues": kc.paired_clusters(page, page_full, "issue", resamples),
                 "pages": kc.paired_clusters(page, page_full, "page", resamples)}
        summary["arms"][arch] = {
            "base": base_record(f"{prefix}_base"),
            "cer": {k: [cer([r for r in arm[s] if f(r)]) for s in SEEDS] for k, f in KINDS.items()},
            "ned_printed": [ned(pick(arm, "cetak")[s]) for s in SEEDS],
            "cer_kajawen": [cer(kj[s]) for s in SEEDS], "cer_page": [cer(page[s]) for s in SEEDS],
            "synthetic": [synth.get(names[s], {}).get("cer") for s in SEEDS],
            "minus_rep_full": {"printed": printed, "kajawen": kajawen, "page": pages},
        }
        a = summary["arms"][arch]
        lines.append(f"| {prefix} | {fmt(a['cer']['cetak'])} | {fmt(a['ned_printed'])} | {fmt(a['cer']['tulisan tangan'])} | "
                     f"{fmt(a['cer']['semua'])} | {fmt(a['cer_kajawen'])} | {fmt(a['cer_page'])} | {fmt(a['synthetic'])} |")
        hier = f" (hierarkis [{100 * printed['ci95_hier'][0]:+.2f}, {100 * printed['ci95_hier'][1]:+.2f}])"
        effects += [fmt_effect(f"{prefix} - rep_full (cetak){hier}", printed),
                    fmt_effect(f"{prefix} - rep_full (Kajawen)", kajawen),
                    f"| {prefix} - rep_full (halaman Kajawen) | {fmt_seed(pages['issues'])} | {100 * pages['issues']['mean_diff']:+.2f} | "
                    f"[{100 * pages['issues']['ci95'][0]:+.2f}, {100 * pages['issues']['ci95'][1]:+.2f}] (terbitan) | "
                    f"{'ya' if pages['issues']['established'] else 'tidak'} |"]
    lines += effects
    for arch in summary["arms"]:
        rec = summary["arms"][arch]["base"]
        lines.append(f"\n{PREFIX[arch]}_base: langkah terakhir {rec['last_step']}, val terbaik {100 * rec['best_val']:.2f}%")
    (OUT / "summary_kraken.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "summary_kraken.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return summary


def fmt_seed(entry: dict) -> str:
    return " / ".join(f"{100 * x:+.2f}" for x in entry["diff_per_seed"])


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["_stage"]:  # dipanggil `stage`
        train(**json.loads(argv[1]))
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["overfit", "run", "read", "analyze"])
    ap.add_argument("arch", nargs="?", default="default", choices=sorted(PREFIX))
    a = ap.parse_args(argv)
    {"overfit": lambda: overfit(a.arch), "run": lambda: run(a.arch), "read": lambda: read_all(a.arch), "analyze": analyze}[a.command]()


if __name__ == "__main__":
    main()
