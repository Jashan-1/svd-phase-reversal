# AI use log

Source for the paper's AI-use disclosure. One row per tool and use; add rows as work continues.

| Date | Tool (version) | Used for |
|---|---|---|
| 2026-12-22 | Claude Code, model Claude Opus 5.5 (`claude-opus-5-5`) | Reading and summarizing arXiv:2609.06341; reviewing and fixing `src/metrics.py`; writing `tests/test_metrics.py`; drafting `README.md`; checking that related-work arXiv IDs exist and match their descriptions (metadata and abstracts only) |
| 2026-12-22 | Claude Code, model Claude Opus 5.5 (`claude-opus-5-5`) | Writing `src/svd_ops.py` and `tests/test_svd_ops.py`; reading FWSVD (arXiv:2207.00112) for its weighting axis; checking the Q/K/V split against the `transformers` 5.27.1 source |
| 2026-12-23 | Claude Code, model Claude Opus 5.5 (`claude-opus-5-5`) | Writing `src/corpus.py` and `tests/test_corpus.py`; checking dataset availability and licences on the Hugging Face API |
| 2026-12-26 | Claude Code, model Claude Opus 5.5 (`claude-opus-5-5`) | Writing `src/audit_runner.py` and `tests/test_audit_runner.py`; adding NLL/KL functions to `src/metrics.py` and a layer subset to `svd_ops.compress_attention_` |
| 2026-12-22 | _Author to fill in_ | Starter draft of `src/metrics.py`, pasted in by the author |
