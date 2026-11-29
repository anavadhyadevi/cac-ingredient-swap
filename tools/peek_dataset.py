"""Look at a dataset before preparing it: columns, row count, a few sample cells.

    python tools/peek_dataset.py --source hf:corbt/all-recipes
    python tools/peek_dataset.py --source data/raw/full_dataset.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.data import parse_items

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True)
ap.add_argument("--col", default="NER")
a = ap.parse_args()

if a.source.startswith("hf:"):
    from datasets import load_dataset
    ds = load_dataset(a.source[3:], split="train", streaming=True)
    rows = [r for _, r in zip(range(5), ds)]
    print("columns:", list(rows[0].keys()))
    cells = [r[a.col] for r in rows]
else:
    df = pd.read_csv(a.source, nrows=5)
    print("columns:", list(df.columns))
    cells = df[a.col].tolist()

for c in cells:
    print("\nraw   :", repr(c)[:200])
    print("parsed:", parse_items(c)[:12])
