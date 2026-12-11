"""Finding CV evidence for a requirement: by keyword, by meaning (embeddings), or both.

    keyword    The original search: query words found in an entry's tags or text,
               rare words weighted more (idf), adjacent words found together as a bonus.
               Exact, but blind to paraphrase: "stakeholder management" doesn't find
               "agreed the roadmap with clinicians and finance".
    embedding  Each entry and the query become vectors (a local sentence-transformers
               model) and the closest entries win. Finds paraphrases, but can blur exact
               terms ("R", "OMOP"), and always has a nearest entry - so a floor on the
               similarity decides when there's no evidence at all.
    hybrid     Both rankings merged by reciprocal rank fusion: an entry ranked high by
               either search ranks high, and one ranked high by both ranks highest.

Any of them can be reranked by a cross-encoder (Reranked): a BERT model that reads the
query and each of the top entries together. cv-search-eval --rerank tries it; it isn't
in the server, as it gained only a few points (within noise) for a second model to load.

Which one the server uses is CV_SERVER_SEARCH (keyword by default); cv-search-eval
compares all three against the answer keys.
"""
import math
import re
from collections.abc import Callable, Sequence
from itertools import pairwise
from statistics import mean
from typing import Any, Literal

Entry = dict[str, Any]
Ranked = list[tuple[float, Entry]]  # (score, entry), best first
Mode = Literal["keyword", "embedding", "hybrid"]
MODES: tuple[Mode, ...] = ("keyword", "embedding", "hybrid")

# Turns texts into vectors, one per text (e.g. a sentence-transformers model's encode).
Encoder = Callable[[list[str]], Sequence[Sequence[float]]]
# Scores how well each text answers the query, higher is better (e.g. a cross-encoder's predict).
Scorer = Callable[[str, list[str]], Sequence[float]]

DEFAULT_MODEL = "all-MiniLM-L6-v2"  # small (about 90 MB) and runs on the CPU
# Below this, an entry isn't evidence (cosine similarity, -1 to 1). Chosen with cv-search-eval
# (Nov 2026, all-MiniLM-L6-v2): 0.3 cut real evidence, 0.1 let in noise.
MIN_SIMILARITY = 0.2
RRF_K = 60  # reciprocal rank fusion's usual constant: damps the difference between ranks 1 and 2
RERANK_DEPTH = 30  # how many of the first search's results a reranker re-sorts

STOPWORDS = {"a", "an", "and", "the", "of", "in", "on", "for", "to", "with", "or", "experience", "using"}


# --- Keyword --------------------------------------------------------------------

def terms(query: str) -> list[str]:
    words = re.findall(r"[a-z0-9][a-z0-9+#.\-]*", query.lower())
    return [w for w in words if w not in STOPWORDS]


def _pattern(words: list[str]) -> str:
    """Regex for one term, or a phrase of adjacent terms. Short final words (e.g. "r", "ci")
    must match a whole word; longer ones match a word prefix so "test" finds "testing"."""
    body = r"\s+".join(re.escape(w) for w in words)
    return rf"\b{body}\b" if len(words[-1]) <= 2 else rf"\b{body}"


def _fields(entry: Entry) -> tuple[str, str]:
    return " | ".join(entry.get("tags", [])).lower(), entry["text"].lower()


class KeywordIndex:
    def __init__(self, entries: list[Entry]):
        self.entries = entries
        self._idf: dict[str, float] = {}

    def idf(self, term: str) -> float:
        """Inverse document frequency (the BM25 form): rare terms like "parquet" weigh more
        than common ones like "code". Always positive, even for a term in every entry."""
        if term not in self._idf:
            pattern = _pattern([term])
            df = sum(any(re.search(pattern, f) for f in _fields(entry)) for entry in self.entries)
            self._idf[term] = math.log(1 + (len(self.entries) - df + 0.5) / (df + 0.5))
        return self._idf[term]

    def score(self, entry: Entry, query_terms: list[str]) -> float:
        """Tag hits count double, text hits once, each weighted by idf. Adjacent query terms
        found together as a phrase (e.g. "code review") score again, as a bonus."""
        tags, text = _fields(entry)
        total = 0.0
        phrases = [[t] for t in query_terms] + [[a, b] for a, b in pairwise(query_terms)]
        for words in phrases:
            pattern = _pattern(words)
            weight = mean(self.idf(w) for w in words)
            if re.search(pattern, tags):
                total += 2 * weight
            elif re.search(pattern, text):
                total += weight
        return total

    def rank(self, query: str) -> Ranked:
        """Entries with any match, best first. None means no keyword matched."""
        query_terms = terms(query)
        scored = [(self.score(entry, query_terms), entry) for entry in self.entries]
        return sorted((pair for pair in scored if pair[0] > 0), key=lambda pair: -pair[0])


# --- Embedding ------------------------------------------------------------------

def _embedding_text(entry: Entry) -> str:
    """What an entry means: its claim, plus its tags (often the skill's own name)."""
    tags = ", ".join(entry.get("tags", []))
    return f"{entry['text']} ({tags})" if tags else entry["text"]


def _unit(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class EmbeddingIndex:
    """The entries' vectors, made once (on the first search), compared with each query's.

    Some models expect a prefix on queries, entries or both, and do worse without it:
    bge wants "Represent this sentence for searching relevant passages: " on queries,
    e5 wants "query: " and "passage: ". MiniLM and mpnet want none.
    """

    def __init__(self, entries: list[Entry], encode: Encoder, min_similarity: float = MIN_SIMILARITY,
                 query_prefix: str = "", doc_prefix: str = ""):
        self.entries = entries
        self.encode = encode
        self.min_similarity = min_similarity
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self._vectors: list[list[float]] | None = None

    def rank(self, query: str) -> Ranked:
        """Entries at least min_similarity to the query, closest first."""
        if not query.strip():
            return []
        if self._vectors is None:
            texts = [self.doc_prefix + _embedding_text(e) for e in self.entries]
            self._vectors = [_unit(v) for v in self.encode(texts)]
        (q,) = (_unit(v) for v in self.encode([self.query_prefix + query]))
        # Both are unit length, so the dot product is the cosine similarity.
        scored = [(sum(a * b for a, b in zip(q, v, strict=True)), entry)
                  for v, entry in zip(self._vectors, self.entries, strict=True)]
        return sorted((pair for pair in scored if pair[0] >= self.min_similarity), key=lambda pair: -pair[0])


def sentence_transformer(model: str = DEFAULT_MODEL) -> Encoder:
    """A local sentence-transformers model as an Encoder. Loaded on first use - it takes a
    few seconds, and downloads the model (once) the first time it's ever used."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError("embedding search needs sentence-transformers: uv sync --extra embeddings") from error
    loaded: list[Any] = []

    def encode(texts: list[str]) -> list[list[float]]:
        if not loaded:
            loaded.append(SentenceTransformer(model))
        return loaded[0].encode(texts).tolist()

    return encode


def cross_encoder(model: str) -> Scorer:
    """A local sentence-transformers cross-encoder as a Scorer, loaded on first use."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as error:
        raise RuntimeError("reranking needs sentence-transformers: uv sync --extra embeddings") from error
    loaded: list[Any] = []

    def score(query: str, texts: list[str]) -> list[float]:
        if not loaded:
            loaded.append(CrossEncoder(model))
        return [float(s) for s in loaded[0].predict([(query, text) for text in texts])]

    return score


# --- Hybrid ---------------------------------------------------------------------

def fuse(*rankings: Ranked, k: int = RRF_K) -> Ranked:
    """Reciprocal rank fusion: each entry scores sum(1 / (k + rank)) over the rankings it's in.
    Only ranks count, so keyword scores (unbounded) and similarities (0 to 1) needn't be scaled."""
    scores: dict[str, float] = {}
    entries: dict[str, Entry] = {}
    for ranking in rankings:
        for rank, (_, entry) in enumerate(ranking, start=1):
            scores[entry["id"]] = scores.get(entry["id"], 0.0) + 1 / (k + rank)
            entries[entry["id"]] = entry
    return sorted(((score, entries[id_]) for id_, score in scores.items()), key=lambda pair: -pair[0])


# --- One search, whichever kind ---------------------------------------------------

class Search:
    """Searches the entries one way. encode stands in for the model (tests pass a fake one);
    without it, embedding and hybrid search load `model` with sentence-transformers."""

    def __init__(self, entries: list[Entry], mode: str = "keyword", encode: Encoder | None = None,
                 model: str = DEFAULT_MODEL, min_similarity: float = MIN_SIMILARITY,
                 query_prefix: str = "", doc_prefix: str = ""):
        if mode not in MODES:
            raise ValueError(f"unknown search mode {mode!r}: use one of {', '.join(MODES)}")
        self.mode = mode
        self.keyword = KeywordIndex(entries)
        self.embedding = None if mode == "keyword" else \
            EmbeddingIndex(entries, encode or sentence_transformer(model), min_similarity, query_prefix, doc_prefix)

    def rank(self, query: str) -> Ranked:
        if self.embedding is None:
            return self.keyword.rank(query)
        if self.mode == "embedding":
            return self.embedding.rank(query)
        return fuse(self.keyword.rank(query), self.embedding.rank(query))


class Reranked:
    """Another search's first `depth` results, re-sorted by a cross-encoder's scores.

    A cross-encoder reads the query and an entry together, so it judges the pair more
    closely than comparing two separately made vectors - but it's too slow to run over
    every entry, hence the first search to shortlist. It keeps the shortlist's floor:
    what that search found nothing for stays empty.
    """

    def __init__(self, search: Search, score: Scorer, depth: int = RERANK_DEPTH):
        self.search = search
        self.score = score
        self.depth = depth

    def rank(self, query: str) -> Ranked:
        shortlist = self.search.rank(query)[: self.depth]
        if not shortlist:
            return []
        scores = self.score(query, [_embedding_text(entry) for _, entry in shortlist])
        return sorted(((s, entry) for s, (_, entry) in zip(scores, shortlist, strict=True)),
                      key=lambda pair: -pair[0])
