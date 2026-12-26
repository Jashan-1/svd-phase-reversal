"""
SVD compression of attention projections (W_q, W_k, W_v, W_o) and the interventional controls.

Convention (as in CLAUDE.md and src/metrics.py): y = W x, every weight is (out, in).

All three methods are W' = [W R]_k R^{-1} with R lower-triangular, which minimises ||(W - W') R||_F
(Eckart-Young on W R):
- naive:    R = I.
- whitened: R = L, L L^T = S + eps I, S = E[x x^T] over calibration inputs (SVD-LLM style).
- fisher:   R = diag(sqrt(I_j)), I_j = sum_i F_ij, F = empirical Fisher (mean over calibration
  sequences of squared gradients). FWSVD (Hsu et al., ICLR 2022, arXiv:2207.00112, eqs. 3, 5-6)
  writes Z = X W with W (in, out) and weights the ROWS of W, i.e. input dimensions; in our (out, in)
  layout that is COLUMNS. UNVERIFIED: whether the authors' released code weights the same axis.

Supported architectures: GPT-2 (Conv1D, fused c_attn = [q | k | v]) and GPT-NeoX/Pythia (Linear,
fused query_key_value interleaved per head as [h0: q k v][h1: q k v]...). Others raise.
"""

from __future__ import annotations
from typing import Dict, Iterable, List, Optional, Tuple

import torch

from src.metrics import qk_head_norms

# shortcut: float64 everywhere for conditioning of the whitened path; profile in Phase 2 and drop
# naive SVD to float32 if SVD time dominates. Never fp16/bf16 (CLAUDE.md).
SVD_DTYPE = torch.float64


# ---------------------------------------------------------------- matrix-level methods

def rank_for_alpha(shape: Tuple[int, int], alpha: float) -> int:
    """k = round(alpha * min(out, in)), clipped to [1, min(out, in)]."""
    m = min(shape)
    return max(1, min(m, round(alpha * m)))


def truncate(W: torch.Tensor, k: int, select: str = "top",
             generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Keep k singular triplets of W: 'top' (naive SVD), 'bottom' or 'random' (subspace controls)."""
    U, S, Vh = torch.linalg.svd(W.to(SVD_DTYPE), full_matrices=False)
    n = S.numel()
    if select == "top":
        idx = torch.arange(k)
    elif select == "bottom":
        idx = torch.arange(n - k, n)
    elif select == "random":
        idx = torch.randperm(n, generator=generator)[:k]
    else:
        raise ValueError(f"select must be top, bottom or random, got {select!r}")
    idx = idx.to(S.device)
    return ((U[:, idx] * S[idx]) @ Vh[idx]).to(W.dtype)


def weighted_truncate(W: torch.Tensor, k: int, R: torch.Tensor) -> torch.Tensor:
    """W' = [W R]_k R^{-1} for lower-triangular invertible R."""
    R64 = R.to(SVD_DTYPE)
    Mk = truncate(W.to(SVD_DTYPE) @ R64, k)
    return torch.linalg.solve_triangular(R64, Mk, upper=False, left=False).to(W.dtype)


def whitening_factor(S: torch.Tensor, eps_rel: float = 1e-6) -> Tuple[torch.Tensor, float]:
    """L with L L^T = S + eps I, eps = eps_rel * mean(diag S). Returns (L, eps) so eps can be logged."""
    S64 = S.to(SVD_DTYPE)
    eps = eps_rel * S64.diagonal().mean().item()
    eye = torch.eye(S64.shape[0], dtype=SVD_DTYPE, device=S64.device)
    return torch.linalg.cholesky(S64 + eps * eye), eps


def fisher_factor(importance: torch.Tensor, eps_rel: float = 1e-6) -> torch.Tensor:
    """diag(sqrt(I_j)) from per-input-column Fisher importance I_j (see module docstring)."""
    imp = importance.to(SVD_DTYPE)
    imp = imp.clamp_min(eps_rel * imp.mean())  # a dead input column would make R singular
    return torch.diag(imp.sqrt())


# ---------------------------------------------------------------- controls

def spectral_norm(W: torch.Tensor) -> float:
    return float(torch.linalg.matrix_norm(W.to(SVD_DTYPE), ord=2).item())


def rescale_spectral(W: torch.Tensor, target: float) -> torch.Tensor:
    """Scale W so ||W||_2 == target. Used to put random/bottom-k controls at the naive truncation's
    operator norm (our choice of 'matched norm'; Frobenius matching would be the alternative)."""
    s = spectral_norm(W)
    if s == 0.0:
        raise ValueError("Cannot rescale a zero matrix (rank-deficient W with select='bottom'?)")
    return (W.to(SVD_DTYPE) * (target / s)).to(W.dtype)


def match_vo_norm(W_v: torch.Tensor, W_o: torch.Tensor, target: float) -> torch.Tensor:
    """Return W_o rescaled so ||W_O W_V||_2 == target. All of the scale goes on W_o: the V->O path is
    linear, so this equals any V/O split that also rescales b_v, and no bias is touched."""
    return (W_o.to(SVD_DTYPE) * (target / spectral_norm(W_o @ W_v))).to(W_o.dtype)


def match_qk_logit_norm(W_q: torch.Tensor, b_q: Optional[torch.Tensor], W_k: torch.Tensor,
                        targets: torch.Tensor, n_heads: int, n_kv_heads: Optional[int] = None
                        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Per head h, scale W_q^h and b_q^h by c_h so qk_head_norms == targets. Scaling q (weight and
    bias) scales head h's logits exactly by c_h, rotary included; W_k is shared under GQA, so untouched."""
    c = (targets.to(SVD_DTYPE) / qk_head_norms(W_q, W_k, n_heads, n_kv_heads).to(SVD_DTYPE))
    d_h = W_q.shape[0] // n_heads
    scale = c.repeat_interleave(d_h).to(W_q.device)
    W_new = (W_q.to(SVD_DTYPE) * scale[:, None]).to(W_q.dtype)
    b_new = None if b_q is None else (b_q.to(SVD_DTYPE) * scale).to(b_q.dtype)
    return W_new, b_new


# ---------------------------------------------------------------- Q/K/V/O split and re-fuse

def _blocks(model) -> Tuple[List[Tuple[torch.nn.Module, torch.nn.Module]], str]:
    """[(fused_qkv, out_proj)] per block, and the layout name."""
    t = model.config.model_type
    if t == "gpt2":
        return [(b.attn.c_attn, b.attn.c_proj) for b in model.transformer.h], "gpt2"
    if t == "gpt_neox":
        return [(l.attention.query_key_value, l.attention.dense) for l in model.gpt_neox.layers], "neox"
    raise NotImplementedError(f"No Q/K/V/O layout for model_type={t!r}")


def split_qkv(T: torch.Tensor, layout: str, n_heads: int) -> Tuple[torch.Tensor, ...]:
    """Fused (3*d, ...) tensor in y = W x layout (weight, bias, or per-row stats) -> (q, k, v)."""
    if layout == "gpt2":
        return T.chunk(3, dim=0)
    h = T.reshape(n_heads, 3, -1, *T.shape[1:])  # neox rows: head, then [q k v], then head dim
    return tuple(h[:, j].reshape(-1, *T.shape[1:]) for j in range(3))


def fuse_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layout: str, n_heads: int) -> torch.Tensor:
    if layout == "gpt2":
        return torch.cat([q, k, v])
    parts = [x.reshape(n_heads, 1, -1, *x.shape[1:]) for x in (q, k, v)]
    return torch.cat(parts, dim=1).reshape(-1, *q.shape[1:])


def _as_out_in(mod: torch.nn.Module, layout: str) -> torch.Tensor:
    return mod.weight.T if layout == "gpt2" else mod.weight  # Conv1D stores (in, out)


def get_qkvo(model, layer: int) -> Dict[str, torch.Tensor]:
    """Copies of q, k, v, o weights (out, in) and q/k/v biases (bq, bk, bv) of one block."""
    blocks, layout = _blocks(model)
    qkv, o = blocks[layer]
    H = model.config.num_attention_heads
    with torch.no_grad():
        q, k, v = split_qkv(_as_out_in(qkv, layout), layout, H)
        bq, bk, bv = split_qkv(qkv.bias, layout, H)
        out = {"q": q, "k": k, "v": v, "o": _as_out_in(o, layout), "bq": bq, "bk": bk, "bv": bv}
        return {name: t.detach().clone() for name, t in out.items()}


def set_qkvo(model, layer: int, ws: Dict[str, torch.Tensor]) -> None:
    """Write q, k, v, o weights (out, in) and q/k/v biases back into one block, in place."""
    blocks, layout = _blocks(model)
    qkv, o = blocks[layer]
    H = model.config.num_attention_heads
    with torch.no_grad():
        W = fuse_qkv(ws["q"], ws["k"], ws["v"], layout, H)
        qkv.weight.copy_(W.T if layout == "gpt2" else W)
        qkv.bias.copy_(fuse_qkv(ws["bq"], ws["bk"], ws["bv"], layout, H))
        o.weight.copy_(ws["o"].T if layout == "gpt2" else ws["o"])


# ---------------------------------------------------------------- calibration statistics

def _require_eval(model) -> None:
    if model.training:
        raise ValueError("Call model.eval() first: dropout would corrupt calibration statistics")


@torch.no_grad()
def collect_input_second_moments(model, sequences: Iterable[torch.Tensor]) -> List[Dict[str, torch.Tensor]]:
    """Per block, S = E[x x^T] over all tokens of each projection's input (q, k, v share one S).
    sequences: (1, T) input_ids tensors, unpadded, so no padding tokens enter S."""
    _require_eval(model)
    blocks, _ = _blocks(model)
    acc: Dict[Tuple[int, str], list] = {}

    def make_hook(key):
        def hook(_mod, args):
            x = args[0].reshape(-1, args[0].shape[-1]).to(SVD_DTYPE)
            a = acc.setdefault(key, [0.0, 0])
            a[0] = a[0] + x.T @ x
            a[1] += x.shape[0]
        return hook

    hooks = [mod.register_forward_pre_hook(make_hook((i, key)))
             for i, (qkv, o) in enumerate(blocks) for key, mod in (("qkv", qkv), ("o", o))]
    try:
        for ids in sequences:
            model(ids)
    finally:
        for h in hooks:
            h.remove()
    out = []
    for i in range(len(blocks)):
        S_qkv = acc[(i, "qkv")][0] / acc[(i, "qkv")][1]
        out.append({"q": S_qkv, "k": S_qkv, "v": S_qkv, "o": acc[(i, "o")][0] / acc[(i, "o")][1]})
    return out


def collect_fisher_importance(model, sequences: Iterable[torch.Tensor]) -> List[Dict[str, torch.Tensor]]:
    """Per block and matrix, FWSVD importance I_j = sum_i F_ij (one value per input column), with
    F = mean over sequences of the squared gradient of that sequence's LM loss: one backward pass
    per calibration sequence. Only attention weights get gradients; other parameters are frozen
    for the duration and restored afterwards."""
    _require_eval(model)
    blocks, layout = _blocks(model)
    H = model.config.num_attention_heads
    targets = [p for qkv, o in blocks for p in (qkv.weight, o.weight)]
    target_ids = {id(p) for p in targets}
    flags = {p: p.requires_grad for p in model.parameters()}
    acc = [{} for _ in blocks]
    n = 0
    try:
        for p in model.parameters():
            p.requires_grad_(id(p) in target_ids)
        for ids in sequences:
            model.zero_grad(set_to_none=True)
            model(ids, labels=ids).loss.backward()
            for i, (qkv, o) in enumerate(blocks):
                g_qkv = _as_out_in_grad(qkv, layout).to(SVD_DTYPE) ** 2
                parts = dict(zip("qkv", split_qkv(g_qkv, layout, H)))
                parts["o"] = _as_out_in_grad(o, layout).to(SVD_DTYPE) ** 2
                for name, g2 in parts.items():
                    acc[i][name] = acc[i].get(name, 0.0) + g2.sum(dim=0)  # reduce rows now: O(in) memory
            n += 1
    finally:
        model.zero_grad(set_to_none=True)
        for p, flag in flags.items():
            p.requires_grad_(flag)
    if n == 0:
        raise ValueError("No calibration sequences given")
    return [{name: s / n for name, s in a.items()} for a in acc]


def _as_out_in_grad(mod: torch.nn.Module, layout: str) -> torch.Tensor:
    return mod.weight.grad.T if layout == "gpt2" else mod.weight.grad


# ---------------------------------------------------------------- whole-model compression

def compress_attention_(model, alpha: float, method: str = "naive",
                        stats: Optional[List[Dict[str, torch.Tensor]]] = None,
                        eps_rel: float = 1e-6, layers: Optional[Iterable[int]] = None
                        ) -> List[Dict[str, float]]:
    """In place: compress W_q, W_k, W_v, W_o of each block in `layers` (default: all) to rank
    k = rank_for_alpha(shape, alpha).
    method: 'naive' (stats unused), 'whitened' (stats from collect_input_second_moments) or
    'fisher' (stats from collect_fisher_importance). Biases are untouched.
    Returns one log row per (layer, matrix) with k and, for whitened, the absolute eps used."""
    if method not in ("naive", "whitened", "fisher"):
        raise ValueError(f"Unknown method {method!r}")
    if method != "naive" and stats is None:
        raise ValueError(f"method={method!r} needs calibration stats")
    blocks, _ = _blocks(model)
    log = []
    for i in (range(len(blocks)) if layers is None else layers):
        ws = get_qkvo(model, i)
        for name in "qkvo":
            W = ws[name]
            k = rank_for_alpha(tuple(W.shape), alpha)
            row = {"layer": i, "matrix": name, "k": k}
            if method == "naive":
                ws[name] = truncate(W, k)
            elif method == "whitened":
                L, row["eps"] = whitening_factor(stats[i][name].to(W.device), eps_rel)
                ws[name] = weighted_truncate(W, k, L)
            else:
                ws[name] = weighted_truncate(W, k, fisher_factor(stats[i][name].to(W.device), eps_rel))
            log.append(row)
        set_qkvo(model, i, ws)
    return log
