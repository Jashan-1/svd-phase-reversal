import pytest

from src import corpus as c


def fake_tokenizer(text, add_special_tokens=False):
    assert add_special_tokens is False
    return {"input_ids": list(range(len(text.split())))}


def test_split_wikitext_articles_keeps_sections_inside_articles():
    lines = ["", " = Alpha = \n", "", " a b c \n", " = 1 rad / s and k = \n", " d e \n",  # equation, not a title
             "", " = = Early life = = \n", "", " d e \n", "", " = Beta = \n", "", " f g \n"]
    docs = c.split_wikitext_articles(lines)
    assert [d.doc_id for d in docs] == ["wikitext103:test:000", "wikitext103:test:001"]
    assert "Early life" in docs[0].text and "Beta" not in docs[0].text
    assert docs[1].text.startswith(" = Beta = ")


def test_overlap_raises_on_shared_text_even_with_different_ids_and_whitespace():
    cal = [c.Doc("c4:train00000:1", "the same  text\n")]
    ev = [c.Doc("wikitext103:test:000", " the same text ")]
    with pytest.raises(ValueError, match="1 shared texts"):
        c.assert_disjoint(cal, ev)
    with pytest.raises(ValueError, match="1 shared ids"):
        c.assert_disjoint(cal, [c.Doc("c4:train00000:1", "different")])
    c.assert_disjoint(cal, [c.Doc("wikitext103:test:001", "other text")])


def test_token_windows_fixed_length_drops_short_docs_and_tags_ids():
    docs = [c.Doc("a", " ".join(["w"] * 25)), c.Doc("short", "w w w"), c.Doc("b", " ".join(["w"] * 10))]
    win = c.token_windows(docs, fake_tokenizer, T=10, max_per_doc=2)
    assert [d for d, _ in win] == ["a", "a", "b"]
    assert all(t.shape == (1, 10) for _, t in win)
    assert win[1][1][0, 0].item() == 10  # second window starts where the first ended


def test_manifest_and_c4_argument_validation():
    rows = c.manifest([c.Doc("x", "hello  world")])
    assert rows[0]["sha256"] == c.Doc("y", "hello world").sha256 and rows[0]["n_chars"] == 12
    with pytest.raises(ValueError):
        c.load_c4_calibration(10, pool=5)  # rejected before any download
