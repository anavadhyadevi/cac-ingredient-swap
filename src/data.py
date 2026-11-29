"""Build the processed RecipeNLG subset and make masked training batches.

    python -m src.data --source hf:nguyenkhoa/recipe1M_v2 --out data/processed
    python -m src.data --source data/raw/full_dataset.csv --out data/processed
"""
import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .diet_rules import forbidden_matrix

PAD, MASK, N_SPECIAL = 0, 1, 2   # ingredient ids start at 2
MAX_LEN = 24

_JUNK = re.compile(r"[^a-z\s'-]")


def clean(name):
    name = _JUNK.sub(" ", str(name).lower())
    return re.sub(r"\s+", " ", name).strip()


_UNITS = set("""c cup cups t tsp tsps teaspoon teaspoons tbsp tbsps tbs tablespoon tablespoons
oz ounce ounces lb lbs pound pounds pkg pkgs package packages pk can cans jar jars stick sticks
pinch dash g kg ml l qt pt gal small medium large x of""".split())
_DROP = set("""fresh freshly firmly packed chopped finely coarsely diced minced sliced melted softened
shredded grated crushed ground peeled cooked uncooked frozen thawed drained rinsed optional
broken divided beaten boiling hot cold warm room temperature plus more to taste extra""".split())


def ingredient_name(line):
    """'1/2 c. broken nuts (pecans)' -> 'nuts'. A rough quantity/unit/adjective stripper."""
    t = re.sub(r"\([^)]*\)", " ", str(line).lower())
    t = re.split(r",|;| - ", t)[0]
    t = re.split(r"\bor\b", t)[0]
    toks = re.sub(r"[^a-z\s'-]", " ", t).split()
    toks = [w for w in toks if w not in _DROP]
    keep = [w for w in toks if w not in _UNITS]
    if len(keep) > 1 and keep[0] in ("clove", "cloves"):
        keep = keep[1:]
    return " ".join(keep or toks)


def _from_recipe_text(value):
    """Pull the ingredient bullets out of text like 'Title\\n\\nIngredients:\\n- 1 c. sugar\\n- ...'."""
    m = re.search(r"Ingredients:\s*\n(.*?)(?:\n\s*\n|\nDirections:|$)", value, re.S | re.I)
    if not m:
        return None
    lines = [x.strip()[1:].strip() for x in m.group(1).splitlines() if x.strip().startswith("-")]
    return [ingredient_name(x) for x in lines] if lines else None


def parse_items(value):
    """Turn one cell into a list of ingredient names.

    Handles a real list, a string that looks like a Python/JSON list, or a
    plain comma-separated string.
    """
    if isinstance(value, (list, tuple)):
        return list(value)
    if not isinstance(value, str):
        return []
    if "ngredients:" in value:
        got = _from_recipe_text(value)
        if got:
            return got
    try:
        out = ast.literal_eval(value)
        if isinstance(out, (list, tuple)):
            return list(out)
    except Exception:
        pass
    try:
        out = json.loads(value)
        if isinstance(out, list):
            return out
    except Exception:
        pass
    return [x for x in value.split(",") if x.strip()]


def read_column(source, col, nrows=None):
    """source is a CSV path, or 'hf:<user>/<dataset>' to pull from Hugging Face."""
    if source.startswith("hf:"):
        from datasets import load_dataset
        # Stream so only the rows needed are downloaded (some recipe datasets hold millions).
        ds = load_dataset(source[3:], split="train", streaming=True)
        ds = ds.shuffle(seed=0, buffer_size=10_000)
        return [row[col] for _, row in zip(range(nrows or 200_000), ds)]
    return pd.read_csv(source, usecols=[col], nrows=nrows)[col].tolist()


def load_recipes(source, col, n_recipes, seed, nrows=None):
    """Read the ingredient-name column and normalise it."""
    values = read_column(source, col, nrows)
    if n_recipes and len(values) > n_recipes:
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(values), n_recipes, replace=False)
        values = [values[i] for i in keep]
    recipes = []
    for v in values:
        items = parse_items(v)
        if not items:
            continue
        seen, row = set(), []
        for x in items:
            c = clean(x)
            if c and c not in seen:
                seen.add(c)
                row.append(c)
        recipes.append(row)
    return recipes


def build(recipes, vocab_size, min_count, seed):
    counts = Counter(i for r in recipes for i in r)
    vocab = [w for w, c in counts.most_common(vocab_size) if c >= min_count]
    idx = {w: i + N_SPECIAL for i, w in enumerate(vocab)}
    rng = np.random.default_rng(seed)
    rows = []
    for r in recipes:
        ids = [idx[i] for i in r if i in idx]
        if len(ids) < 4:
            continue
        if len(ids) > MAX_LEN:
            ids = [int(x) for x in rng.choice(ids, MAX_LEN, replace=False)]
        rows.append(ids + [PAD] * (MAX_LEN - len(ids)))
    arr = np.array(rows, dtype=np.int32)
    arr = arr[rng.permutation(len(arr))]
    n_hold = max(1, int(0.05 * len(arr)))
    val, test, train = arr[:n_hold], arr[n_hold:2 * n_hold], arr[2 * n_hold:]
    return vocab, train, val, test


def load_processed(data_dir):
    d = Path(data_dir)
    vocab = json.loads((d / "vocab.json").read_text())
    arrays = {k: np.load(d / f"{k}.npy") for k in ("train", "val", "test")}
    return vocab, arrays, forbidden_matrix(vocab)


def make_batch(rows, forbidden, p_diet, use_diet, gen=None):
    """Hide one random ingredient per recipe.

    rows:      LongTensor [B, L] of ingredient ids (PAD on the right)
    forbidden: BoolTensor [n_diets, V]
    Returns (masked ids, target index in 0..V-1, diet id).
    A diet is only assigned when the hidden ingredient is allowed under it,
    so the cross-entropy target and the constraint never contradict.
    """
    dev = rows.device
    B = rows.size(0)
    ar = torch.arange(B, device=dev)
    n = (rows != PAD).sum(1)
    pos = (torch.rand(B, device=dev, generator=gen) * n).long()
    target = rows[ar, pos]
    masked = rows.clone()
    masked[ar, pos] = MASK
    diet = torch.zeros(B, dtype=torch.long, device=dev)
    if use_diet:
        cand = torch.randint(1, forbidden.size(0), (B,), device=dev, generator=gen)
        take = torch.rand(B, device=dev, generator=gen) < p_diet
        ok = ~forbidden[cand, target - N_SPECIAL]
        diet = torch.where(take & ok, cand, diet)
    return masked, target - N_SPECIAL, diet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", "--csv", dest="source", required=True,
                    help="CSV path, or hf:<user>/<dataset>")
    ap.add_argument("--col", default="NER", help="column holding ingredient names")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--n_recipes", type=int, default=200_000)
    ap.add_argument("--vocab_size", type=int, default=2000)
    ap.add_argument("--min_count", type=int, default=20)
    ap.add_argument("--nrows", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    nrows = a.nrows or (int(a.n_recipes * 1.1) if a.source.startswith("hf:") else None)
    recipes = load_recipes(a.source, a.col, a.n_recipes, a.seed, nrows)
    if not recipes:
        raise SystemExit("No ingredient lists could be parsed. Run "
                         "`python tools/peek_dataset.py --source ...` and check the column name.")
    vocab, train, val, test = build(recipes, a.vocab_size, a.min_count, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(json.dumps(vocab))
    for name, arr in (("train", train), ("val", val), ("test", test)):
        np.save(out / f"{name}.npy", arr)
    print(f"recipes read: {len(recipes)} | vocab: {len(vocab)} | "
          f"train/val/test: {len(train)}/{len(val)}/{len(test)}")


if __name__ == "__main__":
    main()
