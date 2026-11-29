"""Make a small fake RecipeNLG-style CSV so the pipeline can be smoke-tested.

    python tools/make_toy_data.py data/raw/toy.csv
"""
import random
import sys
from pathlib import Path

import pandas as pd

TEMPLATES = {
    "cake": [("flour", .95), ("sugar", .95), ("butter", .8), ("eggs", .8), ("milk", .5),
             ("vanilla", .6), ("baking powder", .7), ("salt", .4), ("chocolate chips", .2),
             ("walnuts", .2)],
    "curry": [("onion", .95), ("garlic", .9), ("ginger", .7), ("chicken", .5), ("tomatoes", .7),
              ("cumin", .7), ("turmeric", .6), ("salt", .8), ("cream", .2),
              ("coconut milk", .3), ("rice", .3)],
    "salad": [("lettuce", .8), ("tomatoes", .8), ("cucumber", .6), ("olive oil", .8),
              ("lemon juice", .5), ("feta", .3), ("salt", .5), ("black pepper", .5),
              ("onion", .4)],
    "pasta": [("spaghetti", .9), ("garlic", .8), ("olive oil", .7), ("parmesan", .5),
              ("basil", .4), ("tomatoes", .6), ("salt", .6), ("bacon", .2)],
    "stirfry": [("soy sauce", .9), ("garlic", .8), ("ginger", .6), ("broccoli", .6),
                ("carrots", .6), ("rice", .5), ("sesame oil", .5), ("tofu", .3),
                ("shrimp", .2), ("peanuts", .2)],
    "pancakes": [("flour", .95), ("milk", .9), ("eggs", .9), ("sugar", .7), ("butter", .6),
                 ("baking powder", .8), ("salt", .5), ("maple syrup", .3), ("honey", .2)],
}
NOISE = ["water", "oil", "pepper", "lemon", "parsley", "cinnamon", "oats", "almond milk",
         "peanut butter", "cheddar cheese", "yogurt", "mushrooms"]


def main(out, n=30000, seed=0):
    rng = random.Random(seed)
    rows = []
    while len(rows) < n:
        tmpl = TEMPLATES[rng.choice(list(TEMPLATES))]
        items = [w for w, p in tmpl if rng.random() < p]
        items += rng.sample(NOISE, rng.randint(0, 2))
        if len(set(items)) >= 4:
            rng.shuffle(items)
            rows.append(repr(list(dict.fromkeys(items))))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"NER": rows}).to_csv(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/toy.csv")
