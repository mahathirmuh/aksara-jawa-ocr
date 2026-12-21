"""Fase 12: training recogniser attention encoder-decoder (`src/seq2seq.py`) dengan data sintetis yang SAMA dengan CRNN.

Argumen data, optimasi, dan checkpoint dibaca parser `src.train` (resep, dataset, urutan batch, font, augmentasi
identik); tambahan: --enc-layers, --dec-layers, --label-smoothing, --max-len.

  python -m src.train_seq2seq --run attn_overfit32 --overfit 32 --epochs 1000 --eval-every 25        # sanity 4a
  python -m src.train_seq2seq --run attn_base --train-lines 50000 --steps 3000 --target-cer 0.005 --eval-every 250
"""

import argparse
import json
import random
import time

import torch
from torch import nn
from torch.utils.data import Dataset

from src import train as T
from src.decode import cer
from src.seq2seq import PAD, build_attn, model_config, strip, targets
from src.tokenizer import TOKENIZER_PATH, Tokenizer, nfc


class LogicalTargets(Dataset):
    """Bungkus dataset CTC: citra dan saringan T >= 1,5 L sama persis, target dikembalikan ke urutan LOGIS."""

    def __init__(self, base, tok: Tokenizer):
        self.base, self.tok = base, tok
        self.lines = base.lines

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        if item is None:
            return None
        x, y = item
        logical = self.tok.encode(self.tok.to_logical(self.tok.decode(y.tolist())))
        return x, torch.tensor(logical, dtype=torch.long)


@torch.no_grad()
def evaluate(model, loader, tok: Tokenizer, device, max_len: int) -> tuple[float, list[tuple[str, str]]]:
    model.eval()
    refs, hyps = [], []
    for batch in loader:
        if batch is None:
            continue
        X, Y, in_lens, tgt_lens = batch
        out = model.greedy(X.to(device), in_lens, max_len)
        hyps += [nfc(tok.decode(strip(ids, model.eos, model.n_chars))) for ids in out.tolist()]
        refs += [nfc(tok.decode(y.tolist())) for y in torch.split(Y, tgt_lens.tolist())]
    model.train()
    return cer(refs, hyps), list(zip(refs, hyps))


def main(argv=None) -> None:
    own_p = argparse.ArgumentParser(add_help=False)
    own_p.add_argument("--enc-layers", type=int, default=2)
    own_p.add_argument("--dec-layers", type=int, default=2)
    own_p.add_argument("--label-smoothing", type=float, default=0.1)
    own_p.add_argument("--max-len", type=int, default=200)
    own, rest = own_p.parse_known_args(argv)
    args = T.parse_args(rest)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = T.pick_device(args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    run_dir = T.CHECKPOINT_DIR / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.jsonl"

    tok = Tokenizer.load(TOKENIZER_PATH)
    train_ds, val_ds = T.build_datasets(args, tok)
    train_ds, val_ds = LogicalTargets(train_ds, tok), LogicalTargets(val_ds, tok)
    train_loader = T.make_loader(train_ds, args.batch_size, True, args.workers, args.seed)
    val_loader = T.make_loader(val_ds, args.batch_size, False, args.workers, args.seed)

    channels = tuple(int(c) for c in args.channels.split(","))
    config = model_config(len(tok.charset), channels, args.hidden, own.enc_layers, own.dec_layers, args.heads, args.ff)
    model = build_attn(config).to(device)
    steps_per_epoch = len(train_loader)
    total_steps = args.steps or max(1, round(args.epochs * steps_per_epoch))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=own.label_smoothing)

    step, best_cer = 0, float("inf")
    if args.resume and (run_dir / "last.pt").exists():
        ckpt = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        step, best_cer = ckpt["step"], ckpt["best_cer"]
        print(f"lanjut dari langkah {step}, best CER {best_cer:.4f}")
    elif args.init:
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["model"])
        print(f"bobot awal dari {args.init}")

    def log(record: dict) -> None:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def payload() -> dict:
        return {"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                "step": step, "best_cer": best_cer, "args": vars(args) | vars(own), "model_config": config,
                "tokenizer": {"charset": [f"U+{ord(c):04X}" for c in tok.charset],
                              "reorder": {k: list(v) for k, v in tok.reorder.items()}}}

    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} params={n_params / 1e6:.2f}M train={len(train_ds):,} val={len(val_ds):,} "
          f"steps/epoch={steps_per_epoch} total_steps={total_steps}")
    start = T.start_record(args, step, n_params, device)
    start["args"] |= vars(own)
    start["arch"] = "attn"
    log(start)

    eval_every = args.eval_every or steps_per_epoch
    started = time.time()
    window_start, window_samples = time.time(), 0
    model.train()
    done = step >= total_steps
    while not done:
        for batch in train_loader:
            if batch is None:
                continue
            X, Y, in_lens, tgt_lens = batch
            opt.zero_grad(set_to_none=True)
            loss = 0.0
            for cx, cy, c_in, c_tgt in T.split_batch(X, Y, in_lens, tgt_lens, args.max_batch_columns):
                tgt_in, tgt_out = targets([y.tolist() for y in torch.split(cy, c_tgt.tolist())], model.bos, model.eos)
                logits = model(cx.to(device, non_blocking=True), c_in, tgt_in.to(device))
                part = loss_fn(logits.reshape(-1, model.vocab), tgt_out.to(device).reshape(-1)) * (cx.shape[0] / X.shape[0])
                part.backward()
                loss += float(part.detach())
            grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), args.clip))
            opt.step()
            sched.step()
            step += 1
            window_samples += X.shape[0]
            if step % args.log_every == 0:
                rate = window_samples / (time.time() - window_start)
                window_start, window_samples = time.time(), 0
                log({"step": step, "loss": loss, "grad_norm": grad_norm, "lr": sched.get_last_lr()[0],
                     "samples_per_s": round(rate, 2)})
                print(f"step {step}/{total_steps} loss {loss:.4f} grad {grad_norm:.2f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{rate:.1f} sampel/s")
            finished = step >= total_steps or 0 < args.stop_step <= step
            if step % eval_every == 0 or finished:
                val_cer, pairs = evaluate(model, val_loader, tok, device, own.max_len)
                improved = val_cer < best_cer
                best_cer = min(best_cer, val_cer)
                T.save_atomic(payload(), run_dir / "last.pt")
                if improved:
                    T.save_atomic(payload(), run_dir / "best.pt")
                log({"step": step, "epoch": round(step / steps_per_epoch, 3), "val_cer": val_cer, "val_lines": len(pairs),
                     "best_cer": best_cer, "hours": (time.time() - started) / 3600,
                     "errors": [(r, h) for r, h in pairs if r != h][:5]})
                print(f"== step {step}: val CER {val_cer:.4%} (best {best_cer:.4%}, {len(pairs)} baris)")
                target = 0.01 if args.overfit else args.target_cer
                if target and val_cer < target:
                    print(f"target tercapai: val CER < {target:.2%}")
                    done = True
            if finished:
                done = True
            if done:
                break
    log({"event": "end", "step": step, "best_cer": best_cer, "hours": (time.time() - started) / 3600})


if __name__ == "__main__":
    main()
