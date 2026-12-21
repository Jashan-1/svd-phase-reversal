import copy
import math

import pytest
import torch

from src import metrics as m


def test_erank_known_spectra():
    assert m.erank(torch.eye(8)) == pytest.approx(8.0, rel=1e-5)
    rank1 = torch.outer(torch.randn(10), torch.randn(6))
    assert m.erank(rank1) == pytest.approx(1.0, abs=1e-3)


def test_threshold_and_stable_rank():
    X = torch.diag(torch.tensor([10.0, 1.0, 0.1, 0.0]))
    assert m.threshold_rank(X, eps_rel=0.05) == 2
    assert m.threshold_rank(torch.zeros(4, 4)) == 0
    assert m.stable_rank(X) == pytest.approx((100 + 1 + 0.01) / 100)


def test_centering_removes_shared_offset():
    X = torch.randn(32, 16) * 0.01 + 100.0  # GPT-2-style dominant shared direction
    assert m.erank(X) < 1.5
    assert m.erank(X, center=True) > 8
    assert m.mean_pairwise_cosine(X) == pytest.approx(1.0, abs=1e-4)


def test_attention_entropy_causal_normalization():
    n = 6
    mask = torch.tril(torch.ones(n, n))
    uniform_causal = mask / mask.sum(-1, keepdim=True)  # max entropy per visible-key count
    assert m.attention_entropy(uniform_causal, normalize=True, causal=True) == pytest.approx(1.0)
    nats = sum(math.log(i) for i in range(1, n + 1)) / n
    assert m.attention_entropy(uniform_causal) == pytest.approx(nats)


def test_collapse_rates():
    e = [16.0, 8.0, 4.0]
    assert m.layer_collapse_rates(e) == [0.5, 0.5]
    assert m.mean_collapse_rate(e) == pytest.approx(0.5)


def test_operator_norms_per_head_and_gqa():
    torch.manual_seed(0)
    d, H, d_h = 16, 4, 4
    W_q, W_k, W_v, W_o = (torch.randn(d, H * d_h) for _ in range(4))
    out = m.operator_norms_vo_qk(W_v, W_o.T, W_q, W_k, n_heads=H)
    ref = [torch.linalg.matrix_norm(W_q[:, h*d_h:(h+1)*d_h] @ W_k[:, h*d_h:(h+1)*d_h].T, ord=2) / 2
           for h in range(H)]
    assert out["beta_qk_max"] == pytest.approx(max(ref).item(), rel=1e-5)
    assert out["beta_vo"] == pytest.approx(torch.linalg.matrix_norm(W_v @ W_o.T, ord=2).item(), rel=1e-5)
    # GQA: 4 query heads share 2 kv heads
    gqa = m.operator_norms_vo_qk(W_v, W_o.T, W_q, W_k[:, :2 * d_h], n_heads=H, n_kv_heads=2)
    assert gqa["beta_qk_max"] > 0
    with pytest.raises(ValueError):
        m.operator_norms_vo_qk(W_v, W_o.T, W_q, W_k[:, :3], n_heads=H)


def test_causal_shares_matches_paper_arithmetic():
    # arXiv:2609.06341 random-init numbers: A=0.958, B=0.891, C=0.942 -> ~24% norm share
    s = m.causal_shares(0.958, 0.891, 0.942, metric_subspace_direct=0.90)
    assert s["norm_share"] == pytest.approx(0.239, abs=1e-3)
    assert s["subspace_residual"] == pytest.approx(0.761, abs=1e-3)
    degenerate = m.causal_shares(1.0, 1.0, 0.9, metric_subspace_direct=0.9)
    assert set(degenerate) == set(s) and all(math.isnan(v) for v in degenerate.values())


def test_assert_distinct_models():
    a = torch.nn.Linear(4, 4)
    m.assert_distinct_models(a, copy.deepcopy(a))
    with pytest.raises(AssertionError):
        m.assert_distinct_models(a, a)
    with pytest.raises(ValueError):  # zip(strict=True) on mismatched parameter lists
        m.assert_distinct_models(a, torch.nn.Linear(4, 4, bias=False))
