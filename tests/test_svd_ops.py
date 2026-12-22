import pytest
import torch

transformers = pytest.importorskip("transformers")

from src import svd_ops as so
from src.metrics import qk_head_norms

D, H, LAYERS, VOCAB = 32, 4, 2, 64


def tiny(arch):
    torch.manual_seed(0)
    if arch == "gpt2":
        cfg = transformers.GPT2Config(n_layer=LAYERS, n_embd=D, n_head=H, vocab_size=VOCAB, n_positions=64)
        model = transformers.GPT2LMHeadModel(cfg)
    else:
        cfg = transformers.GPTNeoXConfig(hidden_size=D, num_attention_heads=H, num_hidden_layers=LAYERS,
                                         intermediate_size=2 * D, vocab_size=VOCAB, max_position_embeddings=64)
        model = transformers.GPTNeoXForCausalLM(cfg)
    with torch.no_grad():  # random init has zero biases, which would hide bias-split bugs
        for qkv, _ in so._blocks(model)[0]:
            qkv.bias.normal_()
    return model.eval()


def seqs(n=4, T=12):
    g = torch.Generator().manual_seed(1)
    return [torch.randint(0, VOCAB, (1, T), generator=g) for _ in range(n)]


def logits(model, ids):
    with torch.no_grad():
        return model(ids).logits


ARCHS = ["gpt2", "neox"]


@pytest.mark.parametrize("arch", ARCHS)
def test_split_refuse_leaves_logits_unchanged(arch):
    model, ids = tiny(arch), seqs(1)[0]
    before = logits(model, ids)
    for i in range(LAYERS):
        so.set_qkvo(model, i, so.get_qkvo(model, i))
    assert torch.equal(logits(model, ids), before)


@pytest.mark.parametrize("arch", ARCHS)
def test_split_identifies_v_correctly(arch):
    """Zeroing V (weight and bias) must make the out-projection emit exactly its bias. A wrong split
    (e.g. thirds on interleaved Pythia) zeroes parts of q/k instead and fails this."""
    model, ids = tiny(arch), seqs(1)[0]
    ws = so.get_qkvo(model, 0)
    ws["v"].zero_(); ws["bv"].zero_()
    so.set_qkvo(model, 0, ws)
    o_mod = so._blocks(model)[0][0][1]
    seen = {}
    h = o_mod.register_forward_hook(lambda m, a, out: seen.setdefault("out", out))
    logits(model, ids)
    h.remove()
    assert torch.allclose(seen["out"], o_mod.bias.expand_as(seen["out"]), atol=1e-6)


def test_thirds_split_on_neox_is_caught():
    model = tiny("neox")
    qkv = so._blocks(model)[0][0][0]
    with torch.no_grad():
        qkv.weight[2 * D:].zero_(); qkv.bias[2 * D:].zero_()  # the wrong "last third = v" assumption
    o_mod = so._blocks(model)[0][0][1]
    seen = {}
    h = o_mod.register_forward_hook(lambda m, a, out: seen.setdefault("out", out))
    logits(model, seqs(1)[0])
    h.remove()
    assert not torch.allclose(seen["out"], o_mod.bias.expand_as(seen["out"]), atol=1e-6)


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("method", ["naive", "whitened", "fisher"])
def test_alpha_one_leaves_logits_unchanged(arch, method):
    model, cal, ids = tiny(arch), seqs(4), seqs(1)[0]
    stats = {"naive": lambda: None,
             "whitened": lambda: so.collect_input_second_moments(model, cal),
             "fisher": lambda: so.collect_fisher_importance(model, cal)}[method]()
    before = logits(model, ids)
    log = so.compress_attention_(model, 1.0, method, stats)
    assert all(r["k"] == D for r in log)
    assert torch.allclose(logits(model, ids), before, atol=1e-4)


def test_compression_changes_logits_and_respects_rank():
    model, ids = tiny("neox"), seqs(1)[0]
    before = logits(model, ids)
    so.compress_attention_(model, 0.25, "naive")
    assert not torch.allclose(logits(model, ids), before, atol=1e-3)
    assert torch.linalg.matrix_rank(so.get_qkvo(model, 0)["q"]).item() == 8


def test_whitened_beats_naive_on_calibration_error_and_equals_naive_when_S_is_I():
    g = torch.Generator().manual_seed(2)
    W = torch.randn(24, 16, generator=g, dtype=torch.float64)
    X = torch.randn(16, 200, generator=g, dtype=torch.float64) * torch.linspace(0.1, 5, 16, dtype=torch.float64)[:, None]
    S = X @ X.T / X.shape[1]
    k = 4
    L, eps = so.whitening_factor(S, eps_rel=1e-10)
    err = lambda Wp: torch.linalg.matrix_norm((W - Wp) @ X).item()
    assert err(so.weighted_truncate(W, k, L)) <= err(so.truncate(W, k)) * (1 + 1e-6)
    L_I, _ = so.whitening_factor(torch.eye(16, dtype=torch.float64))
    assert torch.allclose(so.weighted_truncate(W, k, L_I), so.truncate(W, k), atol=1e-10)


def test_fisher_with_uniform_importance_equals_naive_and_weights_columns():
    g = torch.Generator().manual_seed(3)
    W = torch.randn(24, 16, generator=g, dtype=torch.float64)
    R = so.fisher_factor(torch.full((16,), 3.0, dtype=torch.float64))
    assert torch.allclose(so.weighted_truncate(W, 4, R), so.truncate(W, 4), atol=1e-10)
    imp = torch.ones(16, dtype=torch.float64); imp[0] = 1e6  # input column 0 matters most
    Wf = so.weighted_truncate(W, 4, so.fisher_factor(imp))
    assert (W - Wf)[:, 0].norm() < (W - so.truncate(W, 4))[:, 0].norm()


def test_subspace_controls_rank_and_norm():
    g = torch.Generator().manual_seed(4)
    W = torch.randn(20, 20, generator=g, dtype=torch.float64)
    k, top = 5, so.truncate(W, 5)
    for select in ("bottom", "random"):
        Wc = so.rescale_spectral(so.truncate(W, k, select, generator=g), so.spectral_norm(top))
        assert torch.linalg.matrix_rank(Wc).item() == k
        assert so.spectral_norm(Wc) == pytest.approx(so.spectral_norm(top), rel=1e-10)
    s = torch.linalg.svdvals(W)
    assert so.spectral_norm(so.truncate(W, k, "bottom")) == pytest.approx(s[-k].item(), rel=1e-10)


def test_norm_matched_controls_hit_targets():
    g = torch.Generator().manual_seed(5)
    W_v, W_o = torch.randn(16, 12, generator=g), torch.randn(12, 16, generator=g)
    W_o2 = so.match_vo_norm(W_v, W_o, 3.5)
    assert so.spectral_norm(W_o2 @ W_v) == pytest.approx(3.5, rel=1e-5)
    W_q, W_k, b_q = torch.randn(16, 12, generator=g), torch.randn(8, 12, generator=g), torch.randn(16, generator=g)
    targets = torch.tensor([0.5, 1.0, 2.0, 4.0])
    W_q2, b_q2 = so.match_qk_logit_norm(W_q, b_q, W_k, targets, n_heads=4, n_kv_heads=2)
    assert torch.allclose(qk_head_norms(W_q2, W_k, 4, 2), targets, rtol=1e-5)
    ratio = (W_q2 / W_q)[:, 0]  # per-head constant, and the bias gets the same scale
    assert torch.allclose(b_q2 / b_q, ratio, rtol=1e-5)


def test_collectors_require_eval_mode():
    model = tiny("gpt2").train()
    with pytest.raises(ValueError):
        so.collect_input_second_moments(model, seqs(1))
