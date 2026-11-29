"""Run fixed example requests through the baseline and the improved model, side by side.

    python tools/example_swaps.py                 # uses checkpoints/ and data/processed/
    python tools/example_swaps.py --data data/processed --improved checkpoints/improved.pt

It reuses the same ranking code as the Gradio app, so what is printed here is what the
demo would show.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# app.py reads its options from sys.argv, so pass ours through unchanged.
from app import suggest  # noqa: E402

CASES = [
    ("flour, sugar, eggs, baking powder, vanilla, salt", "butter", "vegan"),
    ("flour, sugar, butter, vanilla, baking powder, salt", "eggs", "vegan"),
    ("flour, eggs, sugar, baking powder, salt", "milk", "dairy_free"),
    ("eggs, sugar, butter, vanilla, baking powder, salt", "flour", "gluten_free"),
    ("brown sugar, butter, cinnamon, eggs, flour, baking soda", "walnuts", "nut_free"),
    ("onion, garlic, tomatoes, carrots, celery, salt", "chicken broth", "vegetarian"),
]


def show(title, rows):
    print(f"  {title}")
    if not rows:
        print("    (no suggestions)")
    for swap, prob, check in rows:
        flag = "" if check == "ok" else "   <-- breaks diet"
        print(f"    {swap:<28}{prob:>7}{flag}")


for recipe, missing, diet in CASES:
    print("=" * 72)
    print(f"Recipe : {recipe}")
    print(f"Missing: {missing}    Diet: {diet}")
    improved, baseline, msg = suggest(recipe, missing, diet, 5)
    if msg:
        print(f"  Note: {msg}")
    show("Improved model (diet token + mask)", improved)
    show("Baseline model (no diet awareness)", baseline)
print("=" * 72)
