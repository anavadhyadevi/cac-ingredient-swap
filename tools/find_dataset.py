"""Search the Hugging Face Hub for recipe datasets that actually load, and show their columns.

Usage (in Colab):  python tools/find_dataset.py
Then pick one that has a column holding a list of ingredient names, and run:
    python tools/peek_dataset.py --source hf:<id> --col <column>
"""
import argparse
from huggingface_hub import HfApi
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--query", nargs="+", default=["recipe", "recipenlg", "recipe1m", "ingredients"])
ap.add_argument("--limit", type=int, default=15)
a = ap.parse_args()

api = HfApi()
seen = []
for q in a.query:
    for d in api.list_datasets(search=q, sort="downloads", limit=a.limit):
        if d.id not in seen:
            seen.append(d.id)

print(f"{len(seen)} candidates. Trying to read one row from each...\n")
for ds_id in seen:
    try:
        it = load_dataset(ds_id, split="train", streaming=True)
        row = next(iter(it))
        cols = {k: (type(v).__name__, str(v)[:70]) for k, v in row.items()}
        print("OK  ", ds_id)
        for k, (t, v) in cols.items():
            print(f"       {k:<18}{t:<8}{v}")
    except Exception as e:
        print("skip", ds_id, "->", type(e).__name__)
