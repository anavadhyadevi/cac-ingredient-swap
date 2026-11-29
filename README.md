# Out of butter? Diet-safe ingredient swaps with a constraint-aware Transformer

CAC project: study one generative architecture (Transformer), pick one limitation, fix it, and deploy it in a real use-case.

A small Transformer predicts a missing ingredient from the rest of a recipe. The weakness is that it ranks by what is common, so a vegan cook asking for a butter swap can still be offered milk. This project adds diet conditioning, a training penalty on forbidden ingredients, and constrained decoding, then measures the difference against an identical baseline.

Details and maths: [docs/phase2_proposal.md](docs/phase2_proposal.md)

## Layout

```
src/diet_rules.py     keyword rules for vegetarian, vegan, dairy-free, gluten-free, nut-free
src/data.py           recipe loading and cleaning, vocabulary, masked batches
src/model.py          Transformer encoder with a diet token
src/train.py          baseline and improved training (constraint penalty)
src/evaluate.py       perplexity, top-k, violation rate, latency
src/inspect_rules.py  prints what each diet rule flags, for spot-checking
app.py                Pixel Pantry, the Gradio game demo
tools/make_toy_data.py  fake data for a quick smoke test
tools/peek_dataset.py   shows how a dataset's ingredient column is parsed
tools/example_swaps.py  fixed example requests, baseline and improved side by side
notebooks/              Phase 3 and Phase 4 notebooks and PDFs
docs/                   Phase 2 proposal
run_all.sh            the whole pipeline on real data
```

## Run it (Colab or local)

1. `pip install -r requirements.txt`
2. `python tools/peek_dataset.py --source hf:corbt/all-recipes` and check that the printed "parsed" lines are clean ingredient names.
3. `bash run_all.sh` (downloads the data, trains baseline, ablation and improved models, evaluates).
4. `python app.py`

Data: the `corbt/all-recipes` recipe set on Hugging Face (`input` column; ingredient lines are stripped of quantities and units by `ingredient_name`). To use RecipeNLG instead, download `full_dataset.csv` from https://recipenlg.cs.put.poznan.pl/ and pass `--source data/raw/full_dataset.csv`. Any CSV or Hugging Face dataset with a column of ingredient names works via `--source` and `--col`.

A quick check that everything works on fake data (a minute or two on CPU):

```
python tools/make_toy_data.py data/raw/toy.csv
python -m src.data --source data/raw/toy.csv --out data/processed --min_count 5
python -m src.train --name baseline --use_diet 0 --lam 0 --d_model 64 --layers 2 --epochs 4 --device cpu
python -m src.train --name improved --use_diet 1 --lam 1.0 --d_model 64 --layers 2 --epochs 4 --device cpu
python -m src.evaluate --ckpt baseline=checkpoints/baseline.pt --ckpt improved=checkpoints/improved.pt --device cpu
```

## Results

Test set of 4,471 recipes, one run per setting (`results/results.md` has the raw tables).

| Model | Perplexity | Top-5 | Violation@5 | Compliant top-5 |
|---|---:|---:|---:|---:|
| baseline | 144.41 | 0.334 | 0.115 | 0.305 |
| diet token only (lambda 0) | 145.10 | 0.335 | 0.032 | 0.316 |
| lambda 0.1 | 145.23 | 0.335 | 0.025 | 0.315 |
| improved (lambda 1) | 146.27 | 0.332 | 0.003 | 0.312 |
| lambda 10 | 152.03 | 0.327 | 0.000 | 0.302 |

With the inference mask on, every model scores a violation rate of exactly 0. The improved model keeps the rate at 0.3% even without the mask, for a 1.3% rise in perplexity. The penalty did not improve the accuracy of allowed suggestions beyond what the diet token already gave. Differences of a few thousandths are within noise (one seed per setting).

## Demo

```
python app.py --share                # Gradio interface, public link with --share
python tools/example_swaps.py        # six fixed examples printed in the terminal
```

Pixel Pantry is a small kitchen game. Pick a diet, a recipe and the ingredient that ran out, then two chefs (the baseline and the improved model) each offer five swaps drawn as pixel food cards. Swaps that break the diet get a NOPE stamp. Sprites live in `assets/sprites` and are made from Noto Color Emoji by `tools/make_sprites.py` (only needed to regenerate them). It needs `data/processed/vocab.json` and the checkpoints from the same training run, because a checkpoint does not store its vocabulary.

## Limits

Diet rules are keyword lists and will contain mistakes. Hidden-ingredient prediction is a proxy for substitution. This is a cooking aid, not allergy or medical advice.
