"""Pixel Pantry: a small game-style Gradio demo for diet-safe ingredient swaps.

    python app.py --improved checkpoints/improved.pt --baseline checkpoints/baseline.pt --share
"""
import argparse
from pathlib import Path

import gradio as gr
import torch

from src.data import MASK, MAX_LEN, N_SPECIAL, clean, load_processed
from src.diet_rules import DIET_ID, DIETS
from src.evaluate import load_ckpt
from src import pixel_ui as ui

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/processed")
ap.add_argument("--improved", default="checkpoints/improved.pt")
ap.add_argument("--baseline", default="checkpoints/baseline.pt")
ap.add_argument("--share", action="store_true")
ap.add_argument("--beta", type=float, default=10.0,
                help="weight of the look-alike score (0 = only what fits the recipe)")
args = ap.parse_args()

device = "cpu"
vocab, _, forb = load_processed(args.data)
idx = {w: i for i, w in enumerate(vocab)}
improved, imp_diet = load_ckpt(args.improved, device)
baseline = load_ckpt(args.baseline, device)[0] if Path(args.baseline).exists() else None

NOTE = ("Cooking-fun demo, not allergy or medical advice. Diet rules are keyword "
        "based and can be wrong, so always check labels.")


def _unit(w):
    return torch.nn.functional.normalize(w, dim=-1)


@torch.no_grad()
def lookalike(model, j):
    """Cosine similarity of every ingredient to ingredient j, from the model's own vectors.

    Ingredients that are used in the same kinds of recipes (butter and margarine, milk and
    almond milk) end up with similar vectors, so this score is high for real stand-ins.
    The input and output vectors are averaged because each alone is a little noisy.
    """
    a = _unit(model.tok.weight[N_SPECIAL:N_SPECIAL + len(vocab)])
    b = _unit(model.out.weight)
    return 0.5 * (a @ a[j] + b @ b[j])


@torch.no_grad()
def rank(model, use_diet, ids, diet, drop, apply_mask, k, miss=None):
    x = torch.tensor([ids + [MASK]])
    d = torch.tensor([DIET_ID[diet] if use_diet else 0])
    lg = model(x, d)[0].log_softmax(-1)              # how well each ingredient fits the recipe
    if miss in idx and args.beta > 0:
        lg = lg + args.beta * lookalike(model, idx[miss])   # plus how much it behaves like the missing one
    for j in drop:
        lg[j] = float("-inf")
    if apply_mask and diet != "none":
        lg[torch.from_numpy(forb[DIET_ID[diet]])] = float("-inf")
    p = lg.softmax(-1)
    top = p.topk(k)
    rows = []
    for prob, j in zip(top.values.tolist(), top.indices.tolist()):
        bad = bool(forb[DIET_ID[diet], j]) if diet != "none" else False
        rows.append([vocab[j], f"{100 * prob:.1f}%", "breaks diet" if bad else "ok"])
    return rows


def suggest(recipe, missing, diet, k):
    miss = clean(missing)
    others = [clean(x) for x in recipe.split(",") if clean(x) and clean(x) != miss]
    known = [idx[i] + N_SPECIAL for i in others if i in idx][:MAX_LEN - 1]
    unknown = [i for i in others if i not in idx]
    if len(known) < 2:
        return [], [], "Add at least two ingredients the model knows."
    drop = [i - N_SPECIAL for i in known] + ([idx[miss]] if miss in idx else [])
    k = int(k)
    good = rank(improved, imp_diet, known, diet, drop, True, k, miss)
    bad = rank(baseline, False, known, diet, drop, False, k, miss) if baseline else []
    msg = f"Ignored (not in vocabulary): {', '.join(unknown)}" if unknown else ""
    return good, bad, msg


# ------------------------------------------------------------------ the game screen
DIET_CHOICES = [("🥕 Vegetarian", "vegetarian"), ("🌱 Vegan", "vegan"), ("🥛 Dairy-free", "dairy_free"),
                ("🌾 Gluten-free", "gluten_free"), ("🥜 Nut-free", "nut_free"), ("🍽️ No diet", "none")]
PRESETS = {
    "🥞 Pancakes": ["flour", "eggs", "milk", "sugar", "baking powder", "salt", "butter", "vanilla"],
    "🍪 Cookies": ["flour", "butter", "brown sugar", "sugar", "eggs", "vanilla", "baking soda", "chocolate chips", "salt"],
    "🍝 Spaghetti night": ["spaghetti", "olive oil", "garlic", "tomatoes", "onion", "parmesan cheese", "basil", "salt"],
    "🍌 Banana bread": ["bananas", "flour", "sugar", "eggs", "butter", "baking soda", "vanilla", "walnuts"],
    "🍲 Veggie soup": ["carrots", "celery", "onion", "potatoes", "garlic", "chicken broth", "salt", "thyme"],
    "🧀 Mac and cheese": ["macaroni", "butter", "milk", "flour", "cheddar cheese", "salt", "pepper"],
}
START_RECIPE, START_DIET, START_MISSING = "🥞 Pancakes", "vegan", "butter"


def resolve(name):
    for cand in (name, name + "s", name.rstrip("s"), name.replace("s ", " ")):
        if cand in idx:
            return cand
    return None


def load_ing(recipe, custom):
    """Return (display name, known ingredients, unknown ingredients)."""
    if custom and custom.strip():
        raw = list(dict.fromkeys(clean(x) for x in custom.split(",") if clean(x)))
        return "Your recipe", [x for x in raw if x in idx], [x for x in raw if x not in idx]
    known = [r for r in (resolve(x) for x in PRESETS.get(recipe, [])) if r]
    return recipe.split(" ", 1)[-1], list(dict.fromkeys(known)), []


def pick_missing(known, wanted):
    if wanted in known:
        return wanted
    return START_MISSING if START_MISSING in known else (known[0] if known else None)


NO_RESULTS = ui.empty("Press COOK! and the two chefs will each try to save your recipe.")
NO_PLATE = ui.empty("Pick a swap above to see the finished dish.")


def setup(recipe, custom, diet, missing):
    name, known, unknown = load_ing(recipe, custom)
    miss = pick_missing(known, missing)
    return (gr.Radio(choices=known, value=miss), ui.scene(name, known, miss, diet, unknown),
            NO_RESULTS, gr.Radio(choices=[], value=None), NO_PLATE)


def refresh(recipe, custom, diet, missing):
    name, known, unknown = load_ing(recipe, custom)
    miss = pick_missing(known, missing)
    return (ui.scene(name, known, miss, diet, unknown), NO_RESULTS, gr.Radio(choices=[], value=None), NO_PLATE)


def cook(recipe, custom, diet, missing):
    name, known, _ = load_ing(recipe, custom)
    miss = pick_missing(known, missing)
    others = [x for x in known if x != miss]
    good, bad, msg = suggest(", ".join(others), miss or "", diet, 5)
    if not good:
        return (ui.empty(msg or "The chefs need at least two ingredients they know."),
                gr.Radio(choices=[], value=None), NO_PLATE)
    seen, choices = set(), []
    for row in good + bad:
        if row[0] not in seen:
            seen.add(row[0])
            choices.append((row[0] + (" ⚠" if row[2] != "ok" else ""), row[0]))
    return ui.results(good, bad, diet), gr.Radio(choices=choices, value=None), NO_PLATE


def plate(recipe, custom, diet, missing, swap):
    if not swap:
        return NO_PLATE
    name, known, _ = load_ing(recipe, custom)
    miss = pick_missing(known, missing)
    bad = diet != "none" and swap in idx and bool(forb[DIET_ID[diet], idx[swap]])
    return ui.plate(name, known, miss, swap, bad, diet)


_name, _known, _ = load_ing(START_RECIPE, "")
_miss = pick_missing(_known, START_MISSING)

with gr.Blocks(title="Pixel Pantry") as demo:
    gr.HTML(ui.hero())
    gr.HTML(ui.step(1, "WHO IS EATING?"))
    diet_in = gr.Radio(DIET_CHOICES, value=START_DIET, show_label=False, container=False, elem_classes="pxradio")
    gr.HTML(ui.step(2, "PICK A RECIPE"))
    recipe_in = gr.Radio(list(PRESETS), value=START_RECIPE, show_label=False, container=False, elem_classes="pxradio")
    custom_in = gr.Textbox(label="...or type your own ingredients, separated by commas",
                           placeholder="flour, sugar, eggs, butter, vanilla", elem_classes="pxtext")
    scene_out = gr.HTML(ui.scene(_name, _known, _miss, START_DIET))
    gr.HTML(ui.step(3, "WHAT RAN OUT?"))
    missing_in = gr.Radio(_known, value=_miss, show_label=False, container=False, elem_classes="pxradio")
    cook_btn = gr.Button("COOK!", elem_classes="cook")
    results_out = gr.HTML(NO_RESULTS)
    gr.HTML(ui.step(4, "PICK A SWAP"))
    gr.HTML('<div class="hint">A warning sign means that swap breaks the diet.</div>')
    swap_in = gr.Radio([], show_label=False, container=False, elem_classes="pxradio")
    plate_out = gr.HTML(NO_PLATE)
    gr.HTML(ui.footer())

    state = [recipe_in, custom_in, diet_in, missing_in]
    recipe_in.change(setup, state, [missing_in, scene_out, results_out, swap_in, plate_out])
    custom_in.submit(setup, state, [missing_in, scene_out, results_out, swap_in, plate_out])
    custom_in.blur(setup, state, [missing_in, scene_out, results_out, swap_in, plate_out])
    diet_in.change(refresh, state, [scene_out, results_out, swap_in, plate_out])
    missing_in.change(refresh, state, [scene_out, results_out, swap_in, plate_out])
    cook_btn.click(cook, state, [results_out, swap_in, plate_out])
    swap_in.change(plate, state + [swap_in], plate_out)

if __name__ == "__main__":
    demo.launch(share=args.share)
