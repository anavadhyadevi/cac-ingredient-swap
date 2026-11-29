"""Train the baseline or the improved model.

Baseline:   python -m src.train --name baseline --use_diet 0 --lam 0
Improved:   python -m src.train --name improved --use_diet 1 --lam 1.0
Ablation:   python -m src.train --name diet_token_only --use_diet 1 --lam 0
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import load_processed, make_batch
from .diet_rules import DIETS
from .model import build_model


def constraint_penalty(logits, diet, forbidden):
    """L_con = -log(1 - P(forbidden)), averaged over rows that have a diet."""
    m = diet > 0
    if not m.any():
        return logits.new_zeros(())
    p = logits[m].softmax(-1)
    mass = (p * forbidden[diet[m]].float()).sum(-1).clamp(max=1 - 1e-6)
    return -torch.log1p(-mass).mean()


@torch.no_grad()
def validate(model, rows, forbidden, device, bs=2048):
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(123)
    tot = n = hits = 0
    for i in range(0, len(rows), bs):
        ids, target, diet = make_batch(rows[i:i + bs], forbidden, 0.0, False, gen)
        logits = model(ids, diet)
        tot += F.cross_entropy(logits, target, reduction="sum").item()
        hits += (logits.argmax(-1) == target).sum().item()
        n += len(target)
    model.train()
    return tot / n, hits / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--name", required=True)
    ap.add_argument("--use_diet", type=int, default=1)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--p_diet", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="checkpoints")
    ap.add_argument("--log_dir", default="logs")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = "cuda" if a.device == "auto" and torch.cuda.is_available() else (
        "cpu" if a.device == "auto" else a.device)
    torch.manual_seed(a.seed)

    vocab, arrays, forb_np = load_processed(a.data)
    train = torch.from_numpy(arrays["train"]).long().to(device)
    val = torch.from_numpy(arrays["val"]).long().to(device)
    forbidden = torch.from_numpy(forb_np).to(device)

    cfg = dict(vocab_size=len(vocab), n_diets=len(DIETS), d_model=a.d_model,
               n_heads=a.heads, n_layers=a.layers, dropout=a.dropout)
    model = build_model(cfg).to(device)
    print(f"{a.name}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M "
          f"parameters on {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train) / a.batch)
    total = a.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup)
        * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))

    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    Path(a.log_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(a.log_dir) / f"{a.name}.jsonl"
    log_path.write_text("")

    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        perm = torch.randperm(len(train), device=device)
        s_loss = s_ce = s_pen = 0.0
        for i in range(0, len(train), a.batch):
            rows = train[perm[i:i + a.batch]]
            ids, target, diet = make_batch(rows, forbidden, a.p_diet, bool(a.use_diet))
            logits = model(ids, diet)
            ce = F.cross_entropy(logits, target)
            pen = constraint_penalty(logits, diet, forbidden) if a.lam > 0 else ce.new_zeros(())
            loss = ce + a.lam * pen
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            s_loss += loss.item(); s_ce += ce.item(); s_pen += pen.item()
        v_ce, v_top1 = validate(model, val, forbidden, device)
        rec = dict(epoch=epoch, train_loss=s_loss / steps_per_epoch,
                   train_ce=s_ce / steps_per_epoch, train_pen=s_pen / steps_per_epoch,
                   val_ce=v_ce, val_ppl=math.exp(v_ce), val_top1=v_top1,
                   seconds=time.time() - t0)
        print(json.dumps({k: round(v, 4) for k, v in rec.items()}))
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    torch.save({"state": model.state_dict(), "config": cfg,
                "use_diet": bool(a.use_diet), "args": vars(a)},
               Path(a.out_dir) / f"{a.name}.pt")


if __name__ == "__main__":
    main()
