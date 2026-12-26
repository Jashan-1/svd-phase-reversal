import copy
import json

import pytest
import torch

transformers = pytest.importorskip("transformers")

from src import audit_runner as ar
from src import svd_ops as so

SPEC = {"models": [{"id": "m", "revision": "r0"}], "T": [8, 16], "seeds": [0], "n_cal": [4, 8],
        "methods": ["naive", "whitened"], "alphas": [0.25, 1.0], "controls": [None, "vo_norm", "random"],
        "layers": None}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_expand_grid():
    cfgs = ar.expand_grid(SPEC)
    keys = [ar.config_key(c) for c in cfgs]
    assert len(keys) == len(set(keys))
    per_T = [c for c in cfgs if c["T"] == 8]
    assert sum(c["method"] == "baseline" for c in per_T) == 1
    assert not any(c["control"] == "random" and c["method"] != "naive" for c in cfgs)
    assert {c["n_cal"] for c in cfgs if c["method"] in ("baseline", "naive")} == {0}
    # baseline 1 + naive 2 alphas x 3 controls + whitened 2 alphas x 2 controls x 2 n_cal, per T
    assert len(per_T) == 1 + 6 + 8


def test_interrupted_run_resumes_without_duplicate_or_missing_rows(tmp_path):
    out, cfgs = tmp_path / "rows.jsonl", ar.expand_grid(SPEC)
    calls = []

    def run_one(cfg):
        calls.append(ar.config_key(cfg))
        if len(calls) == 5:
            raise KeyboardInterrupt  # killed mid-sweep
        return {"value": len(calls)}

    with pytest.raises(KeyboardInterrupt):
        ar.run_sweep(cfgs, run_one, out)
    assert len(rows(out)) == 4
    with open(out, "a") as f:
        f.write('{"key": "half-written')  # crash during a write
    ar.run_sweep(cfgs, run_one, out)
    keys = [r["key"] for r in rows(out)]
    assert sorted(keys) == sorted(ar.config_key(c) for c in cfgs)
    assert len(calls) == len(cfgs) + 1  # only the interrupted config ran twice
    assert ar.run_sweep(cfgs, run_one, out) == 0
    assert {"git_commit", "wall_clock_s", "peak_vram_bytes", "alpha", "n_cal"} <= set(rows(out)[0])


def test_skipped_config_writes_no_row(tmp_path):
    out = tmp_path / "rows.jsonl"
    assert ar.run_sweep(ar.expand_grid(SPEC)[:3], lambda cfg: None, out) == 0
    assert not out.exists() or out.read_text() == ""


# ---------------------------------------------------------------- tiny-model evaluation

def tiny_gpt2():
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(n_layer=2, n_embd=32, n_head=4, vocab_size=64, n_positions=64)
    model = transformers.GPT2LMHeadModel(cfg)
    model.set_attn_implementation("eager")
    return model.eval()


def windows(n=3, T=16):
    g = torch.Generator().manual_seed(1)
    return [(f"doc{i}", torch.randint(0, 64, (1, T), generator=g)) for i in range(n)]


def cfg(**kw):
    base = {"model_id": "tiny", "revision": "x", "T": 16, "seed": 0, "n_cal": 0, "method": "naive",
            "alpha": 0.25, "control": None, "layers": None}
    return {**base, **kw}


def test_evaluate_baseline_and_full_rank_have_zero_kl():
    ref, w = tiny_gpt2(), windows()
    before = [p.clone() for p in ref.parameters()]
    for c in (cfg(method="baseline", alpha=None), cfg(alpha=1.0)):
        res = ar.evaluate_config(ref, c, w)
        assert [d["kl"] for d in res["docs"]] == pytest.approx([0.0] * 3, abs=1e-6)
    assert all(torch.equal(a, b) for a, b in zip(before, ref.parameters()))  # ref untouched


def test_evaluate_row_shape_and_compression():
    ref, w = tiny_gpt2(), windows()
    res = ar.evaluate_config(ref, cfg(), w)
    doc = res["docs"][0]
    assert doc["kl"] > 0 and doc["nll"] > 0
    assert set(doc["geometry"]) == set(ar.MASKS)
    assert len(doc["geometry"]["all"]["erank"]) == 2 and len(doc["attn_entropy"]) == 2
    assert doc["geometry"]["all"]["n_tokens"] == [16, 16]
    assert doc["geometry"]["no_first"]["n_tokens"] == [15, 15]
    assert {r["k"] for r in res["compression_log"]} == {8}


def test_layer_subset_only_compresses_that_layer():
    ref = tiny_gpt2()
    model = copy.deepcopy(ref)
    ar.apply_config_(model, ref, cfg(layers=[1]))
    assert all(torch.equal(so.get_qkvo(model, 0)[n], so.get_qkvo(ref, 0)[n]) for n in "qkvo")
    assert torch.linalg.matrix_rank(so.get_qkvo(model, 1)["v"]) == 8


@pytest.mark.parametrize("control", ["vo_norm", "qk_norm", "random", "bottom"])
def test_controls(control):
    ref = tiny_gpt2()
    comp, model = copy.deepcopy(ref), copy.deepcopy(ref)
    so.compress_attention_(comp, 0.25)
    ar.apply_config_(model, ref, cfg(control=control))
    for i in range(2):
        c, m, r = so.get_qkvo(comp, i), so.get_qkvo(model, i), so.get_qkvo(ref, i)
        if control == "vo_norm":
            assert so.spectral_norm(m["o"] @ m["v"]) == pytest.approx(so.spectral_norm(c["o"] @ c["v"]), rel=1e-5)
            assert torch.equal(m["v"], r["v"]) and torch.equal(m["q"], r["q"])
        elif control == "qk_norm":
            got, want = ar.qk_head_norms(m["q"], m["k"], 4), ar.qk_head_norms(c["q"], c["k"], 4)
            assert torch.allclose(got, want, rtol=1e-5) and torch.equal(m["o"], r["o"])
        else:
            for n in "qkvo":
                assert torch.linalg.matrix_rank(m[n]) == 8
                assert so.spectral_norm(m[n]) == pytest.approx(so.spectral_norm(r[n]), rel=1e-5)


def test_measure_requires_eager_attention():
    ref = tiny_gpt2()
    model = copy.deepcopy(ref)
    model.set_attn_implementation("sdpa")
    with pytest.raises(ValueError, match="eager"):
        ar.measure(model, ref, windows(1))
