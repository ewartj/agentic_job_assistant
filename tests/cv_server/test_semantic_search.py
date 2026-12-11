"""Embedding and hybrid search, with a fake encoder standing in for the model: words that
mean the same thing share a dimension, so "paraphrase" is something the test controls."""
import pytest

from cv_server.search import EmbeddingIndex, Reranked, Search, fuse

# Each meaning is one dimension; any word listed under it points along it.
MEANINGS = [
    {"stakeholder", "stakeholders", "clinicians", "finance", "agreed"},  # working with others
    {"terraform", "infrastructure", "iac"},
    {"mentoring", "mentored", "coached", "juniors"},
    {"r"},
]


def fake_encode(texts: list[str]) -> list[list[float]]:
    vectors = []
    for text in texts:
        words = text.lower().replace(",", " ").replace("(", " ").replace(")", " ").split()
        vectors.append([float(sum(w in meaning for w in words)) for meaning in MEANINGS] + [0.01])
    return vectors


ENTRIES = [
    {"id": "cv-001", "text": "Agreed the roadmap with clinicians and finance", "tags": []},
    {"id": "cv-002", "text": "Wrote Terraform modules", "tags": ["Terraform"]},
    {"id": "cv-003", "text": "Coached two juniors", "tags": ["mentoring"]},
    {"id": "cv-004", "text": "Built Shiny dashboards in R", "tags": ["R"]},
]


def ids(ranked) -> list[str]:
    return [entry["id"] for _, entry in ranked]


def test_embedding_search_finds_a_paraphrase_keyword_search_misses():
    assert ids(Search(ENTRIES, "keyword").rank("stakeholder management")) == []
    assert ids(Search(ENTRIES, "embedding", fake_encode).rank("stakeholder management"))[0] == "cv-001"


def test_nothing_close_enough_is_no_evidence_not_the_nearest_entry():
    """Embeddings always have a nearest entry: the similarity floor is what says 'a gap'."""
    assert Search(ENTRIES, "embedding", fake_encode).rank("kubernetes") == []


def test_hybrid_keeps_exact_matches_and_adds_paraphrases():
    hybrid = Search(ENTRIES, "hybrid", fake_encode)
    assert ids(hybrid.rank("Terraform"))[0] == "cv-002"
    assert ids(hybrid.rank("stakeholder management"))[0] == "cv-001"


def test_entries_are_embedded_once_however_many_searches():
    calls = []

    def counting(texts):
        calls.append(len(texts))
        return fake_encode(texts)

    index = EmbeddingIndex(ENTRIES, counting)
    for query in ("terraform", "mentoring", "r"):
        index.rank(query)
    assert calls == [len(ENTRIES), 1, 1, 1]  # the entries once, then one query each


def test_prefixes_go_on_queries_and_entries_as_the_model_expects():
    seen = []

    def recording(texts):
        seen.extend(texts)
        return fake_encode(texts)

    EmbeddingIndex(ENTRIES[:1], recording, query_prefix="query: ", doc_prefix="passage: ").rank("finance")
    assert seen == ["passage: Agreed the roadmap with clinicians and finance", "query: finance"]


def test_a_reranker_reorders_the_shortlist():
    """The cross-encoder's scores decide the order, but only among what the first search found."""
    def prefers_coaching(query, texts):
        return [1.0 if "Coached" in t else 0.0 for t in texts]

    hybrid = Search(ENTRIES, "hybrid", fake_encode)
    reranked = Reranked(hybrid, prefers_coaching)
    assert ids(reranked.rank("terraform mentoring"))[0] == "cv-003"
    assert set(ids(reranked.rank("terraform mentoring"))) == set(ids(hybrid.rank("terraform mentoring")))


def test_a_reranker_only_sees_the_first_depth_results_and_keeps_a_gap_a_gap():
    seen = []

    def counting(query, texts):
        seen.append(len(texts))
        return [0.0] * len(texts)

    reranked = Reranked(Search(ENTRIES, "hybrid", fake_encode), counting, depth=1)
    assert len(reranked.rank("terraform mentoring")) == 1
    assert reranked.rank("kubernetes") == [] and seen == [1]  # nothing found: not even scored


def test_an_empty_query_finds_nothing():
    assert Search(ENTRIES, "hybrid", fake_encode).rank("   ") == []


def test_fusion_ranks_what_both_agree_on_highest():
    a, b, c = ({"id": i} for i in ("a", "b", "c"))
    fused = fuse([(9.0, a), (5.0, b)], [(0.9, b), (0.8, c)])  # b is in both
    assert ids(fused) == ["b", "a", "c"]


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="unknown search mode"):
        Search(ENTRIES, "vibes")


def test_the_real_model_finds_a_paraphrase(monkeypatch):
    """Only where the embeddings extra is installed and the model already downloaded:
    tests never fetch anything (CI doesn't install the extra, so it's skipped there)."""
    pytest.importorskip("sentence_transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from cv_server.search import sentence_transformer
    encode = sentence_transformer()
    try:
        encode(["warm-up"])
    except OSError:
        pytest.skip("the model isn't downloaded here")
    search = Search(ENTRIES, "embedding", encode)
    assert [entry["id"] for _, entry in search.rank("stakeholder management")][:1] == ["cv-001"]
