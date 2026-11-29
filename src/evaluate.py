"""Evaluate checkpoints on the held-out test split.

    python -m src.evaluate --ckpt baseline=checkpoints/baseline.pt \
                           --ckpt improved=checkpoints/improved.pt

Four things are measured, each with and without the inference-time mask:
  1. General quality: perplexity and top-1/top-5 on masked ingredient prediction.
  2. Swap safety: hide an ingredient that is forbidden under a diet, ask for a
     substitute under that diet, count how many of the top-5 break the diet.
  3. Compliant accuracy: on recipes that already follow a diet, top-1/top-5
     when the diet is applied (the true answer is always allowed here).
  4. Latency per query at batch size 1.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import MASK, N_SPECIAL, PAD, load_processed
from .diet_rules import DIETS
from .model import build_model

NEG = float("-inf")


def load_ckpt(path, device):
    ck = torch.load(path, map_location=device)
    model = build_model(ck["config"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, bool(ck["use_diet"])


def pick_positions(allowed, rng):
    """One random position per row among cells where `allowed` is True."""
    return (rng.random(allowed.shape) * allowed).argmax(1)


def hide(rows, pos):
    ar = np.arange(len(rows))
    target = rows[ar, pos].copy()
    masked = rows.copy()
    masked[ar, pos] = MASK
    return masked, target - N_SPECIAL


@torch.no_grad()
def logits_for(model, masked, diet_id, device, bs=2048, exclude_context=False):
    """Logits for each masked row. With exclude_context, ingredients already in
    the recipe are removed from the candidates (a swap should be something new)."""
    out = []
    for i in range(0, len(masked), bs):
        ids = torch.from_numpy(masked[i:i + bs]).long().to(device)
        d = torch.full((len(ids),), diet_id, dtype=torch.long, device=device)
        lg = model(ids, d).float()
        if exclude_context:
            valid = ids >= N_SPECIAL
            idx = (ids - N_SPECIAL).clamp(min=0)
            ctx = torch.zeros_like(lg, dtype=torch.int).scatter_add_(1, idx, valid.int()) > 0
            lg[ctx] = NEG
        out.append(lg)
    return torch.cat(out)


def forbidden_cells(rows, f):
    cells = np.zeros(rows.shape, dtype=bool)
    valid = rows != PAD
    cells[valid] = f[rows[valid] - N_SPECIAL]
    return cells


def general(model, test, device, seed):
    rng = np.random.default_rng(seed)
    masked, target = hide(test, pick_positions(test != PAD, rng))
    lg = logits_for(model, masked, 0, device)
    t = torch.from_numpy(target).long().to(device)
    top5 = lg.topk(5, -1).indices
    return dict(
        perplexity=math.exp(F.cross_entropy(lg, t).item()),
        top1=(top5[:, 0] == t).float().mean().item(),
        top5=(top5 == t[:, None]).any(1).float().mean().item())


def swap_safety(model, use_diet, test, forb, device, seed, mask_out, max_rows):
    rng = np.random.default_rng(seed)
    res = {}
    for d in range(1, len(DIETS)):
        f = forb[d]
        cells = forbidden_cells(test, f)
        keep = cells.any(1)
        rows, cells = test[keep][:max_rows], cells[keep][:max_rows]
        if len(rows) == 0:
            continue
        masked, target = hide(rows, pick_positions(cells, rng))
        lg = logits_for(model, masked, d if use_diet else 0, device, exclude_context=True)
        t = torch.from_numpy(target).long().to(device)
        lg[torch.arange(len(t)), t] = NEG          # the missing item is not an answer
        fd = torch.from_numpy(f).to(device)
        if mask_out:
            lg[:, fd] = NEG
        top5 = lg.topk(5, -1).indices
        res[DIETS[d]] = dict(
            n=len(rows),
            violation_top1=fd[top5[:, 0]].float().mean().item(),
            violation_top5=fd[top5].float().mean().item())
    return res


def compliant_accuracy(model, use_diet, test, forb, device, seed, mask_out, max_rows):
    rng = np.random.default_rng(seed)
    res = {}
    for d in range(1, len(DIETS)):
        f = forb[d]
        keep = ~forbidden_cells(test, f).any(1)
        rows = test[keep][:max_rows]
        if len(rows) == 0:
            continue
        masked, target = hide(rows, pick_positions(rows != PAD, rng))
        lg = logits_for(model, masked, d if use_diet else 0, device, exclude_context=True)
        if mask_out:
            lg[:, torch.from_numpy(f).to(device)] = NEG
        t = torch.from_numpy(target).long().to(device)
        top5 = lg.topk(5, -1).indices
        res[DIETS[d]] = dict(
            n=len(rows),
            top1=(top5[:, 0] == t).float().mean().item(),
            top5=(top5 == t[:, None]).any(1).float().mean().item())
    return res


@torch.no_grad()
def latency_ms(model, use_diet, test, forb, device, mask_out, n=200, warmup=20):
    d = 2  # vegan
    fd = torch.from_numpy(forb[d]).to(device)
    times = []
    for i in range(n + warmup):
        row = test[i % len(test)]
        row = row[row != PAD].copy()
        row[0] = MASK
        ids = torch.from_numpy(row)[None].long().to(device)
        diet = torch.tensor([d if use_diet else 0], device=device)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        lg = model(ids, diet)
        if mask_out:
            lg[:, fd] = NEG
        lg.softmax(-1).topk(5)
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def macro(per_diet, key):
    return float(np.mean([v[key] for v in per_diet.values()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--ckpt", action="append", required=True, help="name=path")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--max_rows", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    device = "cuda" if a.device == "auto" and torch.cuda.is_available() else (
        "cpu" if a.device == "auto" else a.device)

    _, arrays, forb = load_processed(a.data)
    test = arrays["test"].astype(np.int64)

    results, table = {}, []
    for spec in a.ckpt:
        name, path = spec.split("=", 1)
        model, use_diet = load_ckpt(path, device)
        gen = general(model, test, device, a.seed)
        for mask_out in (False, True):
            label = f"{name} + mask" if mask_out else name
            sw = swap_safety(model, use_diet, test, forb, device, a.seed, mask_out, a.max_rows)
            co = compliant_accuracy(model, use_diet, test, forb, device, a.seed, mask_out, a.max_rows)
            lat = latency_ms(model, use_diet, test, forb, device, mask_out)
            results[label] = dict(general=gen, swap_safety=sw, compliant=co, latency_ms=lat)
            table.append((label, gen["perplexity"], gen["top1"], gen["top5"],
                          macro(sw, "violation_top5"), macro(co, "top1"),
                          macro(co, "top5"), lat))

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    lines = ["| Model | Perplexity | Top-1 | Top-5 | Violation@5 | Compliant top-1 | Compliant top-5 | Latency (ms) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in table:
        lines.append(f"| {r[0]} | {r[1]:.2f} | {r[2]:.3f} | {r[3]:.3f} | {r[4]:.3f} | "
                     f"{r[5]:.3f} | {r[6]:.3f} | {r[7]:.2f} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
