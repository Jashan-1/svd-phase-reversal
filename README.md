# svd-phase-reversal

Reproducible forward-pass audit of attention SVD rank-collapse phase reversal across 1B–3B LLMs, full-depth causal profiles, held-out corpora, and Fisher/calibration-weighted SVD.

Extends [arXiv:2609.06341](https://arxiv.org/abs/2609.06341). That paper reports that SVD-truncating attention projections slows representation rank collapse at random initialization but speeds it up on pretrained models (GPT-2 124M/355M, Pythia-160M). It attributes about 76–83% of the effect to which subspace the truncation keeps rather than to the drop in operator norm. This repo tests whether that holds:

1. at 1B–3B scale (Pythia 160M → 2.8B; Qwen2.5 1.5B/3B as an out-of-family GQA check),
2. at every layer, not a single-layer snapshot,
3. on a deterministic multi-domain held-out corpus,
4. for naive SVD vs. Fisher-weighted and calibration-whitened SVD,
5. with a direct subspace control (same rank, random/bottom-k directions, norm-matched) instead of the paper's residual "subspace share".

No training: forward passes, SVD, and calibration statistics only.

## Status

| Module | State |
|---|---|
| `src/metrics.py` | Done, unit-tested on CPU |
| `src/svd_ops.py`, `src/corpus.py`, `src/audit_runner.py`, `src/plots.py`, `configs/` | Not started |

No results yet.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install torch pytest
.venv/bin/python -m pytest -q tests
```

## Definitions pinned where arXiv:2609.06341 is unspecified

| Quantity | Our definition |
|---|---|
| erank | Roy–Vetterli, `exp(H(p))`, `p_i = σ_i / Σσ` on hidden states `(n_tokens, d_model)`; bounded by `n_tokens`, so sequence length is controlled |
| Threshold rank | `#{σ_i ≥ ε σ_1}`, `ε` configurable (default 0.05) |
| Stable rank | `‖X‖_F² / ‖X‖_2²`; reported separately from the other ranks |
| Centering | Explicit `center` flag, logged with the hook point |
| Collapse rate | `erank(l) / erank(l−1)` and its geometric mean. **Unverified:** the paper never defines its rate |
| `beta_vo` | `‖W_V W_O‖_2` per layer (the paper's definition) |
| `beta_qk` | Per-head `‖W_Q^h W_K^hᵀ‖_2 / √d_h`, max and mean over heads, GQA-aware. **Approximation:** Dong et al. use different norms |
| Attention entropy | Nats, or normalized per query row by log of its visible (causal) key count |
| Causal shares | Norm share `(A−C)/(A−B)`; residual subspace share `1 − norm share` (as in the paper); direct subspace share `(A−S)/(A−B)` from the control |

Weight arguments use `x @ W` layout `(d_in, d_out)`. Pass `nn.Linear` weights as `.weight.T`.

## Layout

- `src/` — library code
- `tests/` — CPU tests; must pass before any GPU run
- `configs/` — sweep manifests (pilot first, then full matrix)
- `outputs/` — run outputs; raw tensors stay local, only compact CSV/JSON summaries and figures are committed
