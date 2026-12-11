"""cv-search-eval: how well each kind of search finds the evidence in your answer keys.

    uv run cv-search-eval                    # keyword only (no extra install needed)
    uv sync --extra embeddings               # once, for the others
    uv run cv-search-eval --modes keyword embedding hybrid
    uv run cv-search-eval --modes hybrid --details     # each requirement, and what it missed
    uv run cv-search-eval --modes hybrid --rerank cross-encoder/ms-marco-MiniLM-L-6-v2
    uv run cv-search-eval --modes hybrid --model intfloat/e5-base-v2 --min-similarity 0.7 \
        --query-prefix "query: " --doc-prefix "passage: "

Each requirement in data/evals/<posting>.yaml is searched for by its own wording, as the
matcher would, and the results are checked against the ids the answer key lists:

    recall@5, @10   share of the `expected` ids found in the first 5 (or 10) results
    precision@5     share of the first 5 results that are `expected` or `acceptable`
    gaps empty      share of genuine gaps (no `expected` ids) that found nothing at all

No model is called, so it's free and quick - run it after changing the search.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Protocol

import yaml

from cv_server.search import (
    DEFAULT_MODEL,
    MIN_SIMILARITY,
    MODES,
    RERANK_DEPTH,
    Ranked,
    Reranked,
    Search,
    cross_encoder,
    sentence_transformer,
)


class Ranker(Protocol):
    def rank(self, query: str) -> Ranked: ...


@dataclass
class Case:
    key: str  # the answer key's file name
    requirement: str
    expected: set[str]
    acceptable: set[str]


@dataclass
class Score:
    case: Case
    found: list[str]  # ids, best first

    def recall(self, k: int) -> float | None:
        return len(self.expected_in(k)) / len(self.case.expected) if self.case.expected else None

    def expected_in(self, k: int) -> set[str]:
        return self.case.expected & set(self.found[:k])

    def precision(self, k: int) -> float | None:
        top = self.found[:k]
        return len((self.case.expected | self.case.acceptable) & set(top)) / len(top) if top else None


def load_cases(evals_dir: Path) -> list[Case]:
    """Every requirement in every answer key (files with `requirements:`)."""
    cases = []
    for path in sorted(evals_dir.glob("*.yaml")):
        key = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for r in key.get("requirements") or []:
            cases.append(Case(path.stem, r["requirement"],
                              set(r.get("expected") or []), set(r.get("acceptable") or [])))
    return cases


def score(search: Ranker, cases: list[Case]) -> list[Score]:
    return [Score(case, [entry["id"] for _, entry in search.rank(case.requirement)]) for case in cases]


def summary(scores: list[Score]) -> dict[str, float | None]:
    def average(values: list[float | None]) -> float | None:
        known = [v for v in values if v is not None]
        return mean(known) if known else None

    gaps = [s for s in scores if not s.case.expected]
    return {
        "recall@5": average([s.recall(5) for s in scores]),
        "recall@10": average([s.recall(10) for s in scores]),
        "precision@5": average([s.precision(5) for s in scores]),
        "gaps empty": mean(not s.found for s in gaps) if gaps else None,
    }


def _percent(value: float | None) -> str:
    return "   -" if value is None else f"{value:4.0%}"


def main(argv: list[str] | None = None) -> None:
    from cv_server.server import CV, DATA_DIR  # loads the CV from CV_SERVER_DATA_DIR (data/ by default)

    parser = argparse.ArgumentParser(description="Compare keyword, embedding and hybrid search on the answer keys.")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["keyword"])
    parser.add_argument("--model", default=DEFAULT_MODEL, help="sentence-transformers model for embeddings")
    parser.add_argument("--min-similarity", type=float, default=MIN_SIMILARITY,
                        help="below this an entry isn't evidence (embedding and hybrid)")
    parser.add_argument("--query-prefix", default="", help="put before each query (bge, e5 expect one)")
    parser.add_argument("--doc-prefix", default="", help="put before each CV entry (e5 expects 'passage: ')")
    parser.add_argument("--rerank", metavar="MODEL", help="re-sort each search's results with this cross-encoder")
    parser.add_argument("--rerank-depth", type=int, default=RERANK_DEPTH, help="how many results it re-sorts")
    parser.add_argument("--details", action="store_true", help="each requirement, and the expected ids it missed")
    args = parser.parse_args(argv)

    cases = load_cases(DATA_DIR / "evals")
    if not cases:
        raise SystemExit(f"no answer keys with requirements in {DATA_DIR / 'evals'}")
    encode = None if args.modes == ["keyword"] else sentence_transformer(args.model)  # one model for both
    rerank = cross_encoder(args.rerank) if args.rerank else None

    print(f"{len(cases)} requirements from {len({c.key for c in cases})} answer keys, {len(CV)} CV entries\n")
    print(f"{'':10} {'recall@5':>9} {'recall@10':>10} {'precision@5':>12} {'gaps empty':>11}")
    results: dict[str, list[Score]] = {}
    for mode in args.modes:
        search: Ranker = Search(CV, mode, encode, min_similarity=args.min_similarity,
                                query_prefix=args.query_prefix, doc_prefix=args.doc_prefix)
        if rerank:
            search = Reranked(search, rerank, args.rerank_depth)
        results[mode] = score(search, cases)
        row = summary(results[mode])
        print(f"{mode:10} {_percent(row['recall@5']):>9} {_percent(row['recall@10']):>10} "
              f"{_percent(row['precision@5']):>12} {_percent(row['gaps empty']):>11}")

    if args.details:
        for mode, scores in results.items():
            print(f"\n{mode}:")
            for s in scores:
                missed = sorted(s.case.expected - set(s.found[:5]))
                outcome = ("gap, found nothing" if not s.found else f"gap, but found {s.found[:3]}") \
                    if not s.case.expected else (f"missed {missed}" if missed else "all found")
                print(f"  [{s.case.key}] {s.case.requirement[:60]}: {outcome}")
