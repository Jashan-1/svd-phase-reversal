"""
Deterministic calibration and evaluation corpora.

Sources (availability and licence checked on the Hugging Face API on 2026-12-22; revisions pinned):
- Calibration: C4 `en` train shard 0 (allenai/c4, ODC-BY). Streamed: only the first `pool` documents
  are read, then `n` are sampled with a seeded RNG, so a run downloads a few MB, not the 300 MB shard.
- Evaluation: WikiText-103 raw test split (Salesforce/wikitext, CC-BY-SA-3.0 / GFDL), split into
  articles at top-level " = Title = " headings.
- Multi-domain evaluation set: NOT CHOSEN YET. CLAUDE.md requires one; its licence must be checked.

Every document has a stable id and a sha256 of its whitespace-normalised text; assert_disjoint()
fails the run if calibration and evaluation share either.
"""

from __future__ import annotations
import gzip
import hashlib
import json
import random
import re
import urllib.request
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import torch

SOURCES: Dict[str, Dict[str, str]] = {
    "c4": {"repo": "allenai/c4", "revision": "1588ec454efa1a09f29cd18ddd04fe05fc8653a2",
           "file": "en/c4-train.00000-of-01024.json.gz", "license": "odc-by"},
    "wikitext103": {"repo": "Salesforce/wikitext", "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
                    "file": "wikitext-103-raw-v1/test-00000-of-00001.parquet", "license": "cc-by-sa-3.0, gfdl"},
}


@dataclass(frozen=True)
class Doc:
    doc_id: str
    text: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(" ".join(self.text.split()).encode("utf-8")).hexdigest()


def load_c4_calibration(n: int, seed: int = 0, pool: int = 5000) -> List[Doc]:
    """n documents sampled (seeded) from the first `pool` documents of the pinned C4 train shard."""
    if not 0 < n <= pool:
        raise ValueError(f"Need 0 < n <= pool, got n={n}, pool={pool}")
    src = SOURCES["c4"]
    url = f"https://huggingface.co/datasets/{src['repo']}/resolve/{src['revision']}/{src['file']}"
    docs = []
    with urllib.request.urlopen(url, timeout=60) as resp, gzip.open(resp, "rt", encoding="utf-8") as f:
        for i, line in zip(range(pool), f):
            docs.append(Doc(f"c4:train00000:{i}", json.loads(line)["text"]))
    if len(docs) < pool:
        raise ValueError(f"Shard ended after {len(docs)} documents, expected at least {pool}")
    return random.Random(seed).sample(docs, n)


def load_wikitext103_test() -> List[Doc]:
    """WikiText-103 raw test split, one Doc per article."""
    import pyarrow.parquet as pq  # only this loader needs pyarrow
    from huggingface_hub import hf_hub_download

    src = SOURCES["wikitext103"]
    path = hf_hub_download(src["repo"], src["file"], repo_type="dataset", revision=src["revision"])
    return split_wikitext_articles(pq.read_table(path, columns=["text"]).column("text").to_pylist())


_TITLE = re.compile(r"^ = [^=].* = $")  # top-level heading; sections look like " = = Name = = "


def split_wikitext_articles(lines: Iterable[str]) -> List[Doc]:
    """A heading needs blank rows on both sides: equation fragments such as ' = 1 rad / s ... k = '
    match the pattern too but sit inside paragraphs."""
    lines = list(lines)
    articles: List[List[str]] = []
    for i, line in enumerate(lines):
        blank_around = 0 < i < len(lines) - 1 and not lines[i - 1].strip() and not lines[i + 1].strip()
        if blank_around and _TITLE.match(line.rstrip("\n")):
            articles.append([])
        if articles:  # text before the first heading belongs to no article
            articles[-1].append(line)
    return [Doc(f"wikitext103:test:{i:03d}", "".join(a)) for i, a in enumerate(articles)]


def token_windows(docs: Iterable[Doc], tokenizer, T: int, max_per_doc: int = 1
                  ) -> List[Tuple[str, torch.Tensor]]:
    """Non-overlapping T-token windows from the start of each document, as (doc_id, (1, T) ids).
    Documents shorter than T are dropped: effective rank is bounded by token count, so T is fixed.
    No special tokens are added; the runner decides about BOS and reports with/without the first token."""
    out = []
    for d in docs:
        ids = tokenizer(d.text, add_special_tokens=False)["input_ids"]
        for j in range(min(max_per_doc, len(ids) // T)):
            out.append((d.doc_id, torch.tensor([ids[j * T:(j + 1) * T]])))
    return out


def assert_disjoint(calibration: Iterable[Doc], evaluation: Iterable[Doc]) -> None:
    """Raise if any document id or normalised-text hash appears in both sets.
    shortcut: exact match after whitespace normalisation only, so near-duplicates pass; upgrade to
    n-gram overlap if calibration and evaluation ever come from the same kind of web text."""
    cal, ev = list(calibration), list(evaluation)
    ids = {d.doc_id for d in cal} & {d.doc_id for d in ev}
    texts = {d.sha256 for d in cal} & {d.sha256 for d in ev}
    if ids or texts:
        raise ValueError(f"Calibration/evaluation overlap: {len(ids)} shared ids, {len(texts)} shared texts")


def manifest(docs: Iterable[Doc]) -> List[Dict[str, object]]:
    """One record per document (id, hash, length) for the run's output directory."""
    return [{"doc_id": d.doc_id, "sha256": d.sha256, "n_chars": len(d.text)} for d in docs]
