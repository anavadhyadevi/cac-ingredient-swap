# Phase 2: Bottleneck Selection and Proposed Modification

**Project:** Diet-safe ingredient substitution with a constraint-aware Transformer
**Architecture chosen:** Transformer (encoder)
**Limitation chosen:** the model ranks by what is common, with no guarantee that its output follows a hard rule

## 1. Use case

Almost everyone who cooks has been halfway through a recipe and found an ingredient missing. The problem is harder for people who avoid dairy, gluten, nuts or animal products, because the swap has to fit the dish and respect the diet. Static substitution tables ignore the rest of the recipe. A general language model reads the recipe but gives no promise that its suggestion is allowed. A model that does both is a small, concrete tool for home cooks, meal-planning apps and recipe sites.

## 2. Baseline architecture

A small Transformer encoder (4 layers, 256 dimensions, 4 heads) reads the ingredients of a recipe with one ingredient hidden, and predicts the hidden one from a vocabulary of the 2,000 most common ingredients:

$$p_\theta(w \mid c), \qquad w \in V,\ |V| = 2000$$

where $c$ is the set of remaining ingredients. Ingredient lists are unordered, so the model has no positional encoding. To find a substitute for a missing ingredient $m$, we hide $m$ and take the highest-ranked $w \neq m$. The idea is that an ingredient the model finds likely in that slot plays a similar role in the dish.

Data: about 200,000 recipes from a Recipe1M-derived dataset on Hugging Face (`nguyenkhoa/recipe1M_v2`), using its `NER` field of clean ingredient names, re-split 90/5/5 into train, validation and test. RecipeNLG, which is built on the same source, works too.

## 3. The limitation

The model is trained to maximise likelihood, so it ranks by how often an ingredient appears in similar recipes. It has no notion of what is allowed. In a cake recipe where butter is missing and the cook is vegan, milk and eggs are still the most likely fillers, so the model suggests them.

Let $F_d$ be the set of ingredients forbidden under diet $d$ and $A_d = V \setminus F_d$ the allowed set. We measure the problem as the violation rate among the top $k$ suggestions:

$$\mathrm{Viol@}k(d) = \frac{1}{k}\,\mathbb{E}\,\big|\{\,w \in \mathrm{top}_k : w \in F_d\,\}\big|$$

This is a general weakness of Transformer language models: the output distribution carries no hard constraints.

## 4. Proposed modification

**4.1 Diet conditioning.** A learned diet token $d$ is prepended to the input, so the model estimates $p_\theta(w \mid c, d)$. The baseline has the same architecture but is trained with $d$ fixed to "none", so it learns to ignore the token and the comparison is fair.

**4.2 Constraint penalty during training.** For each training example that has a diet, we add the probability mass the model puts on forbidden ingredients:

$$\mathcal{L} = \mathcal{L}_{CE} + \lambda\,\mathcal{L}_{con}, \qquad \mathcal{L}_{con} = -\log\Big(1 - \sum_{w \in F_d} p_\theta(w \mid c, d)\Big)$$

$\mathcal{L}_{con}$ is the negative log-probability that the model's answer lies in the allowed set $A_d$. It is zero when no mass sits on forbidden ingredients and grows sharply as that mass approaches one. A diet is only assigned to an example when the true hidden ingredient is allowed under it, so the cross-entropy target and the penalty never pull against each other.

**4.3 Constrained decoding at inference.** We remove forbidden ingredients and renormalise:

$$\tilde p(w \mid c, d) = \frac{p_\theta(w \mid c, d)\,\mathbb{1}[w \in A_d]}{\sum_{w' \in A_d} p_\theta(w' \mid c, d)}$$

This is the model's own conditional distribution given that the answer is allowed, and it guarantees $\mathrm{Viol@}k = 0$ by construction.

**Why both parts.** The mask alone removes violations but only picks the best allowed word from a ranking made without any diet knowledge. The training penalty teaches the model which allowed ingredients actually suit a diet-compliant dish (oil in place of butter, for example), so the ranking that survives the mask is better. The ablation below tests this claim.

## 5. Hypotheses

- **H1.** Without the inference mask, the improved model has a clearly lower Viol@5 than the baseline.
- **H2.** With the mask applied to both, the improved model has higher top-1 and top-5 accuracy than the baseline on recipes that already follow the diet.
- **H3.** General quality (perplexity, top-1, top-5 with no diet) stays close to the baseline, and latency per query rises only slightly.

Any of these may fail. If one does, the report will say so and analyse why.

## 6. Experiments

| Model | Diet token | Training penalty | Inference mask |
|---|---|---|---|
| Baseline | no | no | no |
| Baseline + mask | no | no | yes |
| Diet token only (ablation) | yes | no | no / yes |
| Improved | yes | yes | no |
| Improved + mask | yes | yes | yes |

Metrics, all on the held-out test split with fixed seeds:

1. Perplexity and top-1/top-5 accuracy on masked ingredient prediction (general quality).
2. Viol@1 and Viol@5 for swap requests: hide an ingredient forbidden under a diet and ask for a substitute under that diet. Diets: vegetarian, vegan, dairy-free, gluten-free, nut-free.
3. Top-1/top-5 accuracy on recipes that already follow the diet, with the diet applied.
4. Inference latency per query at batch size 1.

In metrics 2 and 3 (and in the demo), ingredients already in the recipe are removed from the candidates, since a swap should be something new.

An extra ablation varies $\lambda \in \{0, 0.1, 1, 10\}$.

## 7. Real-world deployment (Phase 4)

A Gradio app: the user types the other ingredients, the missing one and a diet, and sees the top suggestions from the improved model next to the baseline's, with a "breaks diet" flag on each. The page states plainly that it is a cooking aid and not allergy or medical advice.

## 8. Limitations

- Diet rules are keyword lists. They will miss some items and flag others wrongly, so the lists are printed and spot-checked by hand.
- Predicting a hidden ingredient is a proxy for substitution. It finds what fits the recipe, not what tastes or behaves the same.
- Popular ingredients are favoured because they dominate the data.
- The ingredient vocabulary covers 2,000 items, so rarer ones are ignored.

## 9. Timeline

| Date | Work |
|---|---|
| 22 Nov | Proposal, code, toy-data test |
| 23 Nov | Download RecipeNLG, prepare data, check diet rules, train baseline |
| 24–25 Nov | Train improved model and ablations |
| 26 Nov | Run evaluation, build tables and plots |
| 27 Nov | Gradio demo |
| 28 Nov | Phase 1 report, README, push to GitHub |
| 29 Nov | Buffer and submission |
