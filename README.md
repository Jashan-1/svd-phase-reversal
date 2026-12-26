# svd-phase-reversal

**Does calibration-aware SVD avoid representation homogenization? A norm- and subspace-controlled audit across scale and training time.**

[arXiv:2609.06341](https://arxiv.org/abs/2609.06341) reports that SVD-truncating attention projections slows representation rank collapse at random initialization but speeds it up on pretrained models (GPT-2 124M/355M, Pythia-160M). Its pretrained decomposition covers one layer of one model at one ratio, with no confidence interval, and its "subspace share" is a residual after a norm control. We treat the result as a hypothesis to test, not an established finding.

## Research questions, in priority order

1. **Calibration.** At matched rank and at matched perplexity, does activation-whitened (SVD-LLM style) or Fisher-weighted (FWSVD) SVD remove the homogenization seen with naive SVD, shift its threshold, or leave it unchanged?
2. **Training time.** At which Pythia checkpoint does the effect of SVD on effective rank change sign?
3. **Does geometry matter?** Do the geometry metrics predict perplexity/KL damage beyond weight-spectrum statistics?
4. **Replication.** Does the pretrained rank reduction hold at 1B–3B, at every layer, across model families?

Retention ratios: α = k / min(out, in) ∈ {0.125, 0.25, 0.5, 0.75, 1.0}. For square matrices, α ≥ 0.5 saves no parameters, so those points are geometry probes, not compression.

Controls: norm-matched V/O rescaling, random and bottom-k rank-k subspaces at matched norm, and a Q/K logit-norm control on pretrained weights. Together these form an interventional decomposition of the naive-SVD effect.

The method is forward-only except Fisher estimation, which needs backward passes on calibration data. No model is trained.

## Status

| Module | State |
|---|---|
| `src/metrics.py` | Geometry metrics and per-document NLL / KL(ref ‖ model), unit-tested on CPU; zero-shot tasks not started |
| `src/svd_ops.py` | GPT-2 and Pythia Q/K/V/O split and re-fuse, naive / whitened / Fisher-weighted SVD, subspace and norm controls, calibration collectors; CPU-tested on tiny random models |
| `src/corpus.py` | Pinned C4 calibration and WikiText-103 test loaders, fixed-length token windows, overlap check, manifests; multi-domain evaluation set not chosen yet |
| `src/audit_runner.py` | Resumable sweep, one append-only JSONL row per configuration with per-document function and geometry (three token masks), attention entropy and weight norms; resume and controls tested on a tiny model |
| `src/analysis.py`, `configs/` | Not started |

No results yet.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install torch transformers pyarrow pytest
.venv/bin/python -m pytest -q tests
```

## Metric definitions

Each metric is its own function and its own output column.

| Quantity | Definition |
|---|---|
| Effective rank (`erank`) | RankMe-style: `exp(H(p))`, `p_i = σ_i / Σσ` from singular values of hidden states `(n_tokens, d_model)`. Bounded by `min(n_tokens, d)`, so token count is fixed per measurement |
| Covariance effective rank (`erank_cov`) | `exp(H(q))`, `q_i = λ_i / Σλ` from eigenvalues of the token covariance (always centred; `λ_i ∝ σ_i²`) |
| Threshold rank | `#{σ_i ≥ ε σ_1}`, `ε` logged (default 0.05) |
| Stable rank | `‖X‖_F² / ‖X‖_2²` |
| Mean pairwise cosine | Mean off-diagonal token cosine |
| Centering | Explicit `center` flag for the singular-value metrics, logged with the hook point |
| Collapse rate | `erank(l) / erank(l−1)` and its geometric mean. **Unverified:** the anchor paper never defines its rate |
| `beta_vo` | `‖W_O W_V‖_2` per layer |
| `beta_qk` | Per-head `‖W_Q^hᵀ W_K^h‖_2 / √d_h`, max and mean over heads, GQA-aware. **Approximation:** Dong et al. use different norms |
| Attention entropy | Nats, or normalized per query row by log of its visible key count under the causal mask |
| Interventional shares | Norm share `(A−C)/(A−B)`; residual subspace share `1 − norm share` (the anchor's quantity); direct subspace share `(A−S)/(A−B)` from the subspace control |

Weights follow `y = W x`, shape `(out, in)`, as `nn.Linear` stores them. Pass GPT-2 `Conv1D` weights as `.weight.T`.

## Layout

- `src/`: library code
- `tests/`: CPU tests on dummy tensors; must pass before any GPU run
- `configs/`: sweep manifests (`gpt2.yaml`, `pilot.yaml`, `full.yaml`)
- `outputs/`: gitignored run outputs; compact summaries and figures are committed explicitly
- `AI_USE.md`: AI tools used in this project and what for
