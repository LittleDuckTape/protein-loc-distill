"""
Student model, matching training (src/embed.py + src/distill.py in the repo).

  1. ESM-2-8M is FROZEN: loaded unchanged from Hugging Face, never fine-tuned.
  2. Embedding = mean of the per-residue vectors, EXCLUDING the CLS and EOS tokens,
     computed on the FIRST max_len residues (1,000).
  3. A small head (LayerNorm -> Linear -> ReLU -> Dropout -> Linear) maps the
     320-d embedding to 10 logits; sigmoid gives independent per-label probabilities.

The backbone is loaded once and shared by all five student variants, which
differ only in their head weights and thresholds.
"""
import torch
import torch.nn as nn

_BACKBONES = {}


def make_head(d_in: int, d_out: int, hidden: int) -> nn.Sequential:
    # identical to distill.head() in training; layer indices must match head.pt
    return nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.ReLU(),
                         nn.Dropout(0.2), nn.Linear(hidden, d_out))


class Backbone:
    """Frozen ESM-2 that turns one sequence into one mean-pooled embedding."""

    def __init__(self, name: str):
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def embed(self, seq: str) -> torch.Tensor:
        enc = self.tokenizer([seq], return_tensors="pt", add_special_tokens=True)
        h = self.model(**enc).last_hidden_state[0]   # (L + 2, d) incl. CLS and EOS
        return h[1:-1].float().mean(0)               # drop CLS and EOS, then average


def get_backbone(name: str) -> Backbone:
    if name not in _BACKBONES:
        _BACKBONES[name] = Backbone(name)
    return _BACKBONES[name]