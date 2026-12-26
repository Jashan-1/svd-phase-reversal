"""
Resumable sweep: one append-only JSONL row per completed configuration.

A configuration is (model_id, revision, T, seed, n_cal, method, alpha, control, layers); its JSON
string is the row's `key`. On restart, rows whose key is already in the file are skipped, and a
trailing partial line left by a crash is cut off first, so a run never duplicates or loses a row.

Each row holds per-document values (bootstrap over documents happens in src/analysis.py):
- function: mean next-token NLL and KL(P_ref || P_model) per document, vs the uncompressed model
- geometry per block output (residual stream after block l, captured by a forward hook, so before
  the final LayerNorm) under three token masks: all tokens, without the first token, and without
  the first and massive-activation tokens. Massive = max_j |h_tj| > massive_factor * median |h| of
  that document and layer: our threshold, not taken from a paper; logged as massive_factor.
  n_tokens is recorded per mask because dropping tokens changes the min(tokens, d) bound.
- attention entropy per layer (nats and normalised); needs attn_implementation="eager"
- per-layer weight norms beta_vo, beta_qk_max, beta_qk_mean of the evaluated model

Configurations:
- method "baseline": uncompressed. "naive" | "whitened" | "fisher": src.svd_ops methods.
- control None: the method itself. "vo_norm": original weights, W_o rescaled so ||W_O W_V||_2
  equals the method's compressed value. "qk_norm": original weights, W_q/b_q rescaled per head to
  the method's compressed Q/K logit norms. "random" | "bottom": rank-k random / bottom singular
  triplets at the original spectral norm (= the naive truncation's); naive only.
- n_cal is 0 for configurations that use no calibration statistics, so they are not run twice.
- seed draws the calibration subsample and the random control; the evaluation set is fixed.

Usage: python -m src.audit_runner --config configs/gpt2.yaml --out outputs/gpt2.jsonl
"""

from __future__ import annotations
import argparse
import copy
import hashlib
import itertools
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import torch

from src import svd_ops as so
from src.corpus import Doc, assert_disjoint, load_c4_calibration, load_wikitext103_test, token_windows
from src.metrics import (attention_entropy, compute_layer_metrics, kl_from_reference,
                         operator_norms_vo_qk, qk_head_norms, token_nll)

IDENTITY = ("model_id", "revision", "T", "seed", "n_cal", "method", "alpha", "control", "layers")
METHODS = ("baseline", "naive", "whitened", "fisher")
CALIBRATED = ("whitened", "fisher")
CONTROLS = (None, "vo_norm", "qk_norm", "random", "bottom")
MASKS = ("all", "no_first", "no_first_massive")
GEOMETRY = ("erank", "erank_cov", "threshold_rank", "stable_rank", "mean_pairwise_cosine")


# ---------------------------------------------------------------- resumable JSONL sweep

def config_key(cfg: Dict) -> str:
    return json.dumps({k: cfg.get(k) for k in IDENTITY}, sort_keys=True)


def expand_grid(spec: Dict) -> List[Dict]:
    """models x T x seeds x n_cal x (baseline + methods x alphas x controls), invalid combos dropped,
    configurations that ignore calibration collapsed to n_cal = 0."""
    layers = spec.get("layers")
    runs = [("baseline", None, None)] + [
        (m, a, c) for m in spec["methods"] for a in spec["alphas"] for c in spec.get("controls", [None])
        if not (c in ("random", "bottom") and m != "naive")]
    out, seen = [], set()
    for model, T, seed, n_cal in itertools.product(spec["models"], spec["T"], spec["seeds"], spec["n_cal"]):
        for method, alpha, control in runs:
            if method not in METHODS or control not in CONTROLS:
                raise ValueError(f"Unknown method/control {method!r}/{control!r}")
            cfg = {"model_id": model["id"], "revision": model["revision"], "T": T, "seed": seed,
                   "n_cal": n_cal if method in CALIBRATED else 0, "method": method, "alpha": alpha,
                   "control": control, "layers": layers}
            if config_key(cfg) not in seen:
                seen.add(config_key(cfg))
                out.append(cfg)
    return out


def _repair_tail(path: Path) -> None:
    """Cut a trailing partial line (crash mid-write); it is an incomplete row, so nothing is lost."""
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if not data.endswith(b"\n"):
        with open(path, "r+b") as f:
            f.truncate(data.rfind(b"\n") + 1)


def completed_keys(path: Path) -> set:
    _repair_tail(path)
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {json.loads(line)["key"] for line in f if line.strip()}


def append_row(path: Path, row: Dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def provenance() -> Dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    import transformers
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": None if status is None else bool(status),
            "torch": torch.__version__, "transformers": transformers.__version__}


def run_sweep(configs: Iterable[Dict], run_one: Callable[[Dict], Optional[Dict]], out_path) -> int:
    """Run every configuration not already in out_path; append each row as soon as it completes.
    run_one returns the result fields, or None to skip (no row written). Returns rows written.
    wall_clock_s includes any loading run_one does on first use (model, corpus, calibration stats)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done, prov, n = completed_keys(out_path), provenance(), 0
    for cfg in configs:
        key = config_key(cfg)
        if key in done:
            continue
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        result = run_one(cfg)
        if result is None:
            continue
        row = {"key": key, **cfg, **prov, **result, "wall_clock_s": time.perf_counter() - t0,
               "peak_vram_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None}
        append_row(out_path, row)
        done.add(key)
        n += 1
    return n


# ---------------------------------------------------------------- one configuration

def _block_modules(model) -> List[torch.nn.Module]:
    t = model.config.model_type
    if t == "gpt2":
        return list(model.transformer.h)
    if t == "gpt_neox":
        return list(model.gpt_neox.layers)
    raise NotImplementedError(f"No block list for model_type={t!r}")


def calibration_stats(ref, method: str, cal_seqs: List[torch.Tensor]):
    if method == "whitened":
        return so.collect_input_second_moments(ref, cal_seqs)
    if method == "fisher":
        return so.collect_fisher_importance(ref, cal_seqs)
    return None


def apply_config_(model, ref, cfg: Dict, stats=None, eps_rel: float = 1e-6) -> List[Dict]:
    """In place on `model` (a fresh copy of `ref`). Returns the compression log (k, eps per matrix)."""
    method, alpha, control = cfg["method"], cfg["alpha"], cfg["control"]
    layers = cfg["layers"] if cfg["layers"] is not None else range(len(_block_modules(model)))
    H = model.config.num_attention_heads
    if method == "baseline":
        return []
    if control in ("random", "bottom"):
        if method != "naive":
            raise ValueError("random/bottom controls are defined for naive SVD only")
        gen, log = torch.Generator().manual_seed(cfg["seed"]), []
        for i in layers:
            ws = so.get_qkvo(model, i)
            for name in "qkvo":
                k = so.rank_for_alpha(tuple(ws[name].shape), alpha)
                ws[name] = so.rescale_spectral(so.truncate(ws[name], k, control, gen), so.spectral_norm(ws[name]))
                log.append({"layer": i, "matrix": name, "k": k})
            so.set_qkvo(model, i, ws)
        return log
    log = so.compress_attention_(model, alpha, method, stats, eps_rel, layers=layers)
    if control is not None:  # norm controls: original weights, rescaled to the compressed norms
        for i in layers:
            c, ws = so.get_qkvo(model, i), so.get_qkvo(ref, i)
            if control == "vo_norm":
                ws["o"] = so.match_vo_norm(ws["v"], ws["o"], so.spectral_norm(c["o"] @ c["v"]))
            else:
                ws["q"], ws["bq"] = so.match_qk_logit_norm(ws["q"], ws["bq"], ws["k"],
                                                           qk_head_norms(c["q"], c["k"], H), H)
            so.set_qkvo(model, i, ws)
    return log


def token_masks(X: torch.Tensor, massive_factor: float) -> Dict[str, torch.Tensor]:
    a = X.abs()
    massive = a.amax(dim=1) > massive_factor * a.median()
    first = torch.zeros_like(massive)
    first[0] = True
    return {"all": torch.ones_like(massive), "no_first": ~first, "no_first_massive": ~(first | massive)}


@torch.no_grad()
def measure(model, ref, windows, massive_factor: float = 100.0, center: bool = False,
            eps_rel: float = 0.05) -> List[Dict]:
    """Per-document function and geometry of `model`; KL is against `ref` on the same window."""
    if model.config._attn_implementation != "eager":
        raise ValueError("Load with attn_implementation='eager': attention entropy needs the maps")
    blocks = _block_modules(model)
    captured: List[Optional[torch.Tensor]] = [None] * len(blocks)
    hooks = [b.register_forward_hook(
        lambda _m, _a, out, i=i: captured.__setitem__(i, out[0] if isinstance(out, tuple) else out))
        for i, b in enumerate(blocks)]
    docs = []
    try:
        for doc_id, ids in windows:
            ids = ids.to(next(model.parameters()).device)
            out = model(ids, output_attentions=True)
            ref_logits = ref(ids).logits
            geo = {m: {g: [] for g in GEOMETRY + ("n_tokens",)} for m in MASKS}
            for X in captured:
                for mask, keep in token_masks(X[0], massive_factor).items():
                    r = compute_layer_metrics(X[0][keep], center=center, eps_rel=eps_rel)
                    for g in GEOMETRY + ("n_tokens",):
                        geo[mask][g].append(r[g])
            # shortcut: holds every layer's (H, T, T) maps at once (~6 GB at Pythia-1.4B, T=2048);
            # move to per-layer hooks if that exceeds VRAM.
            docs.append({
                "doc_id": doc_id, "nll": token_nll(out.logits[0], ids[0]),
                "kl": kl_from_reference(out.logits[0], ref_logits[0]), "geometry": geo,
                "attn_entropy": [attention_entropy(a[0]) for a in out.attentions],
                "attn_entropy_norm": [attention_entropy(a[0], normalize=True) for a in out.attentions]})
    finally:
        for h in hooks:
            h.remove()
    return docs


def weight_norms(model) -> List[Dict[str, float]]:
    H = model.config.num_attention_heads
    return [operator_norms_vo_qk(w["v"], w["o"], w["q"], w["k"], H)
            for w in (so.get_qkvo(model, i) for i in range(len(_block_modules(model))))]


def evaluate_config(ref, cfg: Dict, windows, stats=None, massive_factor: float = 100.0,
                    center: bool = False, eps_rel: float = 0.05) -> Dict:
    """Copy ref, apply cfg, measure. ref is never modified."""
    model = copy.deepcopy(ref)
    log = apply_config_(model, ref, cfg, stats)
    return {"compression_log": log, "weight_norms": weight_norms(model),
            "massive_factor": massive_factor, "centered": center, "threshold_eps_rel": eps_rel,
            "hook": "block output (residual stream, pre final LayerNorm)",
            "docs": measure(model, ref, windows, massive_factor, center, eps_rel)}


# ---------------------------------------------------------------- I/O, caching, CLI

def _hash_docs(docs: Iterable[Doc]) -> str:
    return hashlib.sha256("\n".join(sorted(f"{d.doc_id}:{d.sha256}" for d in docs)).encode()).hexdigest()


def make_run_one(spec: Dict) -> Callable[[Dict], Optional[Dict]]:
    """Loads models, corpora and calibration statistics once each and caches them across configs.
    Phase 1 runs on CPU in float32 (models are never loaded in fp16/bf16 here)."""
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = spec.get("device", "cpu")
    eval_docs = load_wikitext103_test()
    cache: Dict = {}

    def cached(key, fn):
        if key not in cache:
            cache[key] = fn()
        return cache[key]

    def run_one(cfg: Dict) -> Optional[Dict]:
        mk = (cfg["model_id"], cfg["revision"])
        ref, tok = cached(mk, lambda: (
            AutoModelForCausalLM.from_pretrained(mk[0], revision=mk[1], dtype=torch.float32,
                                                 attn_implementation="eager").to(device).eval(),
            AutoTokenizer.from_pretrained(mk[0], revision=mk[1])))
        ctx = getattr(ref.config, "n_positions", None) or ref.config.max_position_embeddings
        if cfg["T"] > ctx:
            print(f"skip: T={cfg['T']} > context {ctx} for {mk[0]}")
            return None
        windows = cached(mk + ("eval", cfg["T"]),
                         lambda: token_windows(eval_docs, tok, cfg["T"])[:spec.get("max_eval_docs")])
        row = {"model_commit": cached(mk + ("sha",), lambda: HfApi().model_info(mk[0], revision=mk[1]).sha),
               "tokenizer": f"{type(tok).__name__}:{tok.name_or_path}", "dtype": str(ref.dtype),
               "device": device, "eval_hash": _hash_docs(d for d in eval_docs
                                                         if d.doc_id in {w[0] for w in windows}),
               "n_eval_docs": len(windows), "n_cal_tokens": 0, "cal_hash": None}
        stats = None
        if cfg["method"] in CALIBRATED:
            cal_docs = cached(("cal", cfg["n_cal"], cfg["seed"]),
                              lambda: load_c4_calibration(cfg["n_cal"], seed=cfg["seed"]))
            assert_disjoint(cal_docs, eval_docs)
            seqs = [torch.tensor([ids[:ctx]], device=device) for ids in
                    (tok(d.text, add_special_tokens=False)["input_ids"] for d in cal_docs) if len(ids) >= 2]
            stats = cached(mk + (cfg["method"], cfg["n_cal"], cfg["seed"]),
                           lambda: calibration_stats(ref, cfg["method"], seqs))
            row.update(n_cal_tokens=sum(s.shape[1] for s in seqs), cal_hash=_hash_docs(cal_docs))
        return {**row, **evaluate_config(ref, cfg, windows, stats, spec.get("massive_factor", 100.0))}

    return run_one


def main(argv=None) -> None:
    import yaml  # installed with transformers
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    spec = yaml.safe_load(Path(args.config).read_text())
    configs = expand_grid(spec)
    print(f"{len(configs)} configurations, {len(completed_keys(Path(args.out)))} rows already in {args.out}")
    print(f"wrote {run_sweep(configs, make_run_one(spec), args.out)} rows")


if __name__ == "__main__":
    main()
