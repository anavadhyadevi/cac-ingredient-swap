import torch
import torch.nn as nn

from .data import MASK, N_SPECIAL, PAD


class SwapTransformer(nn.Module):
    """Transformer encoder that predicts the hidden ingredient of a recipe.

    Ingredients are an unordered set, so there is no positional encoding.
    A diet token is prepended to the sequence. The baseline is trained with
    the diet token always set to 0 ('none'), so it learns to ignore it and the
    two models have exactly the same architecture and size.
    """

    def __init__(self, vocab_size, n_diets, d_model=256, n_heads=4,
                 n_layers=4, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.tok = nn.Embedding(vocab_size + N_SPECIAL, d_model, padding_idx=PAD)
        self.diet = nn.Embedding(n_diets, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, ids, diet):
        B = ids.size(0)
        x = torch.cat([self.diet(diet).unsqueeze(1), self.tok(ids)], dim=1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=ids.device),
                         ids == PAD], dim=1)
        h = self.norm(self.enc(x, src_key_padding_mask=pad))
        mask_pos = (ids == MASK).int().argmax(1) + 1
        return self.out(h[torch.arange(B, device=ids.device), mask_pos])


def build_model(cfg):
    return SwapTransformer(cfg["vocab_size"], cfg["n_diets"], cfg["d_model"],
                           cfg["n_heads"], cfg["n_layers"], cfg["dropout"])
