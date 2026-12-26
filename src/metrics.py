"""
Metrics for the SVD Rank-Collapse Phase Reversal Audit (extending arXiv:2609.06341).

Explicitly pinned choices where arXiv:2609.06341 is unspecified:
- collapse_rate / decay_rate (item 1): ratio erank(l) / erank(l-1) per layer, plus geometric mean.
  UNVERIFIED: the paper never defines its "collapse rate"; ours is not guaranteed to match its numbers.
- threshold_rank eps (item 2): configurable float (default 0.05; sweep {0.01, 0.05, 0.1}).
- beta_vo vs beta_qk (item 3): logged separately. beta_vo = ||W_O W_V||_2 over the whole layer
  (the paper's ||W_V W_O||_2, written for y = W x); beta_qk = per-head ||W_Q^h^T W_K^h||_2 / sqrt(d_h).
  APPROXIMATION: Dong et al. bound with l1/l-inf style norms; spectral norm here is our choice, not theirs.
- hidden-state prep (item 6): explicit center={True, False} flag; log hook point name.
- attention entropy units (item 8): explicit normalize={False (nats), True (/ log #visible keys)}.
- effective rank: erank (singular values, RankMe-style) and erank_cov (covariance eigenvalues) are
  separate columns; never substitute one for the other.

Weight layout convention: y = W x, every weight argument has shape (d_out, d_in), as nn.Linear stores
it. GPT-2's Conv1D stores (d_in, d_out): pass `conv1d.weight.T`. Square d x d matrices give no shape
error if you get this wrong, so the runner must convert explicitly.
"""

from __future__ import annotations
import math
from typing import Dict, List, Optional
import torch


def prep_hidden_states(X: torch.Tensor, center: bool = False) -> torch.Tensor:
    """
    Prepare hidden states X of shape (n_tokens, d_model) in float32 for SVD.
    Set center=True to mean-center across tokens (important for GPT-2 outlier dims).
    """
    if X.ndim != 2:
        raise ValueError(f"Expected 2D tensor (n_tokens, d_model), got shape {tuple(X.shape)}")
    X_f32 = X.detach().to(dtype=torch.float32)
    if center:
        X_f32 = X_f32 - X_f32.mean(dim=0, keepdim=True)
    return X_f32


def erank(X: torch.Tensor, center: bool = False, eps: float = 1e-12) -> float:
    """Roy-Vetterli effective rank: exp(H(p)), where p_i = sigma_i / sum(sigma). Bounded by min(n, d)."""
    s = torch.linalg.svdvals(prep_hidden_states(X, center=center))
    p = s / s.sum().clamp_min(eps)
    return float(torch.exp(-torch.special.xlogy(p, p).sum()).item())


def erank_cov(X: torch.Tensor, eps: float = 1e-12) -> float:
    """
    Covariance effective rank: exp(H(q)), q_i = lambda_i / sum(lambda), lambda = eigenvalues of the token
    covariance. Always centred (covariance is defined that way); lambda_i ∝ sigma_i^2 of centred X, so
    outlier directions weigh more than in erank.
    """
    s = torch.linalg.svdvals(prep_hidden_states(X, center=True))
    q = s.pow(2) / s.pow(2).sum().clamp_min(eps)
    return float(torch.exp(-torch.special.xlogy(q, q).sum()).item())


def threshold_rank(
    X: torch.Tensor, eps_rel: float = 0.05, center: bool = False
) -> int:
    """Dong-style threshold rank: #{sigma_i >= eps_rel * sigma_1}."""
    s = torch.linalg.svdvals(prep_hidden_states(X, center=center))
    if s.numel() == 0 or s[0].item() == 0.0:
        return 0
    return int((s >= eps_rel * s[0]).sum().item())


def stable_rank(X: torch.Tensor, center: bool = False, eps: float = 1e-12) -> float:
    """Stable rank: ||X||_F^2 / ||X||_2^2."""
    s = torch.linalg.svdvals(prep_hidden_states(X, center=center))
    return float((s.pow(2).sum() / (s[0] ** 2).clamp_min(eps)).item())


def mean_pairwise_cosine(X: torch.Tensor, center: bool = False, eps: float = 1e-12) -> float:
    """Mean pairwise cosine similarity across distinct tokens (off-diagonal upper triangle)."""
    X_f32 = prep_hidden_states(X, center=center)
    n = X_f32.shape[0]
    if n < 2:
        return float("nan")
    X_norm = X_f32 / X_f32.norm(dim=1, keepdim=True).clamp_min(eps)
    sim = X_norm @ X_norm.T
    i, j = torch.triu_indices(n, n, offset=1, device=X_f32.device)
    return float(sim[i, j].mean().item())


def attention_entropy(
    attn_probs: torch.Tensor, normalize: bool = False, causal: bool = True
) -> float:
    """
    Mean attention entropy over heads and query positions.
    attn_probs: (..., n_q, n_k) softmax probabilities.
    normalize=False -> nats; normalize=True -> each row divided by log(#keys it can see), which under a
    causal mask is (n_k - n_q + i + 1) for query i. Rows that see one key (entropy 0/0) are dropped
    from the normalized mean.
    """
    p = attn_probs.detach().to(dtype=torch.float32)
    h = -torch.special.xlogy(p, p).sum(dim=-1)  # (..., n_q); exact 0 for masked p == 0
    if not normalize:
        return float(h.mean().item())
    n_q, n_k = p.shape[-2], p.shape[-1]
    if causal:
        visible = torch.arange(n_k - n_q + 1, n_k + 1, dtype=torch.float32, device=p.device)
    else:
        visible = torch.full((n_q,), float(n_k), device=p.device)
    keep = visible > 1
    if not keep.any():
        return float("nan")
    return float((h[..., keep] / torch.log(visible[keep])).mean().item())


def compute_layer_metrics(
    X: torch.Tensor,
    center: bool = False,
    eps_rel: float = 0.05,
    hook_name: Optional[str] = None,
) -> Dict[str, float]:
    """Compute all 4 rank/diversity metrics for one layer's hidden states."""
    return {
        "n_tokens": int(X.shape[0]),
        "d_model": int(X.shape[1]),
        "centered": bool(center),
        "eps_rel": float(eps_rel),
        "hook_name": hook_name or "unspecified",
        "erank": erank(X, center=center),
        "erank_cov": erank_cov(X),
        "threshold_rank": threshold_rank(X, eps_rel=eps_rel, center=center),
        "stable_rank": stable_rank(X, center=center),
        "mean_pairwise_cosine": mean_pairwise_cosine(X, center=center),
    }


def token_nll(logits: torch.Tensor, ids: torch.Tensor) -> float:
    """Mean next-token NLL (nats) of one sequence: logits (T, V) predict ids[1:] (T,).
    Perplexity = exp(token-weighted mean NLL); aggregate across documents in analysis, not here."""
    logp = torch.log_softmax(logits[:-1].to(torch.float32), dim=-1)
    return float(-logp.gather(-1, ids[1:, None]).mean().item())


def kl_from_reference(logits: torch.Tensor, ref_logits: torch.Tensor) -> float:
    """Mean over positions of KL(P_ref || P_model) in nats; both (T, V) from the same input."""
    logp = torch.log_softmax(logits.to(torch.float32), dim=-1)
    logq = torch.log_softmax(ref_logits.to(torch.float32), dim=-1)
    return float((logq.exp() * (logq - logp)).sum(-1).mean().item())


def layer_collapse_rates(eranks: List[float], eps: float = 1e-12) -> List[float]:
    """
    Per-transition ratio erank(l) / erank(l-1).
    Values < 1 indicate rank contraction; > 1 indicate rank expansion.
    """
    return [eranks[i] / max(eranks[i - 1], eps) for i in range(1, len(eranks))]


def mean_collapse_rate(eranks: List[float], eps: float = 1e-12) -> float:
    """Geometric mean of layer_collapse_rates = (erank_L / erank_0) ** (1 / L)."""
    if len(eranks) < 2:
        return float("nan")
    return (max(eranks[-1], eps) / max(eranks[0], eps)) ** (1.0 / (len(eranks) - 1))


def operator_norms_vo_qk(
    W_v: torch.Tensor,
    W_o: torch.Tensor,
    W_q: Optional[torch.Tensor] = None,
    W_k: Optional[torch.Tensor] = None,
    n_heads: Optional[int] = None,
    n_kv_heads: Optional[int] = None,
) -> Dict[str, float]:
    """
    All weights in y = W x layout (see module docstring).
    W_v: (n_kv*d_h, d), W_o: (d, n_heads*d_h), W_q: (n_heads*d_h, d), W_k: (n_kv*d_h, d).
    beta_vo = ||W_O W_V||_2 over the whole layer (needs n_kv == n_heads; GQA would need
    W_V expanded per head first). beta_qk = per-head ||W_Q^h^T W_K^{g(h)}||_2 / sqrt(d_h), with
    GQA group g(h) = h // (n_heads / n_kv); reported as max and mean over heads.
    """
    wv = W_v.detach().to(dtype=torch.float32)
    wo = W_o.detach().to(dtype=torch.float32)
    out = {"beta_vo": float(torch.linalg.matrix_norm(wo @ wv, ord=2).item())}
    if W_q is not None and W_k is not None:
        if n_heads is None:
            raise ValueError("n_heads is required for per-head beta_qk")
        norms = qk_head_norms(W_q, W_k, n_heads, n_kv_heads)
        out["beta_qk_max"] = float(norms.max().item())
        out["beta_qk_mean"] = float(norms.mean().item())
    return out


def qk_head_norms(
    W_q: torch.Tensor, W_k: torch.Tensor, n_heads: int, n_kv_heads: Optional[int] = None
) -> torch.Tensor:
    """Per-head ||W_Q^h^T W_K^{g(h)}||_2 / sqrt(d_h), shape (n_heads,), y = W x layout, GQA-aware."""
    n_kv = n_kv_heads or n_heads
    wq = W_q.detach().to(dtype=torch.float32)
    wk = W_k.detach().to(dtype=torch.float32)
    d_h = wq.shape[0] // n_heads
    if wq.shape[0] != n_heads * d_h or wk.shape[0] != n_kv * d_h or n_heads % n_kv:
        raise ValueError(f"Head shapes inconsistent: W_q {tuple(wq.shape)}, W_k {tuple(wk.shape)}, "
                         f"n_heads={n_heads}, n_kv_heads={n_kv}")
    group = n_heads // n_kv
    return torch.stack([
        torch.linalg.matrix_norm(
            wq[h * d_h:(h + 1) * d_h].T @ wk[(h // group) * d_h:(h // group + 1) * d_h], ord=2)
        for h in range(n_heads)
    ]) / math.sqrt(d_h)


def interventional_shares(
    metric_a_base: float,
    metric_b_svd: float,
    metric_c_norm: float,
    metric_subspace_direct: Optional[float] = None,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """
    Norm share = (A - C) / (A - B).
    Residual subspace share = 1 - norm_share (matches arXiv:2609.06341).
    Direct subspace share = (A - S_direct) / (A - B) when a bottom-k/random control is run.
    Always returns the same keys (NaN when undefined) so CSV columns stay stable.
    """
    nan = float("nan")
    denom = metric_a_base - metric_b_svd
    ok = abs(denom) >= eps
    norm_s = (metric_a_base - metric_c_norm) / denom if ok else nan
    res = {"norm_share": norm_s, "subspace_residual": 1.0 - norm_s}
    if metric_subspace_direct is not None:
        res["subspace_direct_share"] = (metric_a_base - metric_subspace_direct) / denom if ok else nan
    return res


def assert_distinct_models(model_a: torch.nn.Module, model_b: torch.nn.Module) -> None:
    """Guard against accidental in-place mutation / object aliasing between conditions."""
    assert id(model_a) != id(model_b), "Aliasing error: models share the same object ID."
    for (na, pa), (nb, pb) in zip(model_a.named_parameters(), model_b.named_parameters(), strict=True):
        assert na == nb, f"Parameter mismatch: {na} vs {nb}"
        assert pa.data_ptr() != pb.data_ptr(), f"Storage aliasing on parameter {na}"
