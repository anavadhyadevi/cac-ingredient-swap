"""Print what the diet rules flag, so you can spot-check them by eye.

    python -m src.inspect_rules --data data/processed --top 60
"""
import argparse

from .data import load_processed
from .diet_rules import DIETS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--top", type=int, default=60)
    a = ap.parse_args()
    vocab, _, forb = load_processed(a.data)
    for d in range(1, len(DIETS)):
        flagged = [vocab[j] for j in range(len(vocab)) if forb[d, j]]
        print(f"\n== {DIETS[d]}: {len(flagged)} of {len(vocab)} ingredients flagged")
        print(", ".join(flagged[:a.top]))
        free = [vocab[j] for j in range(min(len(vocab), 300)) if not forb[d, j]]
        print(f"-- first non-flagged among the 300 most common (check for misses):")
        print(", ".join(free[:a.top]))


if __name__ == "__main__":
    main()
