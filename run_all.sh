#!/usr/bin/env bash
# Full pipeline. Downloads the recipes from Hugging Face on the first run.
set -euo pipefail

# Optional first step: check the column name and what a sample looks like.
python tools/peek_dataset.py --source hf:corbt/all-recipes --col input

python -m src.data --source hf:corbt/all-recipes --col input --out data/processed \
    --n_recipes 200000 --vocab_size 2000 --min_count 20
python -m src.inspect_rules --data data/processed

python -m src.train --name baseline        --use_diet 0 --lam 0
python -m src.train --name diet_token_only --use_diet 1 --lam 0
python -m src.train --name improved        --use_diet 1 --lam 1.0

python -m src.evaluate \
    --ckpt baseline=checkpoints/baseline.pt \
    --ckpt diet_token_only=checkpoints/diet_token_only.pt \
    --ckpt improved=checkpoints/improved.pt

echo "Now run: python app.py"
