"""job-eval's batch: the pipeline over every answer-keyed posting, several rounds, scored together.

Each round runs every posting once, so the rounds take turns: a model that varies, or a
machine that slows down, spreads across the postings instead of landing on one of them.
Every run is appended to its posting's traces (data/evals/runs/<posting>.jsonl) with the
batch's label, exactly as job-pipeline would, so job-score still reads them one posting
at a time; compare() reads them all at once.
"""
import json
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

from job_assistant.evals.scoring import Requirement, RunScore, load_case, score_run
from job_assistant.traces import Trace
from job_postings import split_front_matter


@dataclass
class Posting:
    name: str  # the answer key's file name, e.g. "bbc_mle" - also its traces' file name
    text: str  # the advert, front matter removed
    requirements: list[Requirement]


@dataclass
class Outcome:
    posting: str
    round: int
    seconds: float
    trace: Trace | None = None
    error: str = ""  # why the run failed, when trace is None


def load_postings(evals_dir: Path, known_ids: set[str], names: list[str] | None = None) -> list[Posting]:
    """Every answer key that names its posting (other eval files, such as job-verify-eval's
    claims.yaml, are skipped), or only those in `names`."""
    postings = []
    for path in sorted(evals_dir.glob("*.yaml")):
        key = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not key.get("requirements") or not key.get("posting"):
            continue
        if names and path.stem not in names:
            continue
        _, text = split_front_matter((evals_dir / key["posting"]).read_text(encoding="utf-8"))
        postings.append(Posting(path.stem, text, load_case(path, known_ids)))
    if missing := set(names or []) - {p.name for p in postings}:
        raise SystemExit(f"no answer key with a posting for: {', '.join(sorted(missing))}")
    if not postings:
        raise SystemExit(f"no answer keys with a posting in {evals_dir}")
    return postings


def append_trace(traces_dir: Path, posting: str, trace: Trace) -> Path:
    traces_dir.mkdir(parents=True, exist_ok=True)
    out = traces_dir / f"{posting}.jsonl"
    with out.open("a", encoding="utf-8") as f:
        f.write(trace.to_json() + "\n")
    return out


async def run_batch(postings: list[Posting], rounds: int, run_one: Callable[[str], Awaitable[Trace]],
                    traces_dir: Path, label: str, progress: Callable[[str], None] = print) -> list[Outcome]:
    """Runs each posting `rounds` times, saving each trace as it finishes. A run that fails
    is reported and skipped, so one dropped connection doesn't lose the rest of the batch."""
    outcomes = []
    for round_ in range(1, rounds + 1):
        for posting in postings:
            progress(f"[round {round_}/{rounds}] {posting.name}: running...")
            started = time.perf_counter()
            try:
                trace = await run_one(posting.text)
            except Exception as error:  # noqa: BLE001 - any failure: record it, carry on
                outcome = Outcome(posting.name, round_, round(time.perf_counter() - started, 1),
                                  error=f"{type(error).__name__}: {error}")
                progress(f"[round {round_}/{rounds}] {posting.name}: FAILED after {outcome.seconds:.0f}s "
                         f"({outcome.error})")
            else:
                trace.label = label
                append_trace(traces_dir, posting.name, trace)
                outcome = Outcome(posting.name, round_, round(time.perf_counter() - started, 1), trace)
                score = score_run(_as_run(trace), posting.requirements)
                progress(f"[round {round_}/{rounds}] {posting.name}: done in {outcome.seconds:.0f}s - "
                         f"retrieved {_pct(score.retrieval_recall)}, cited {_pct(score.citation_recall)}, "
                         f"precision {_pct(score.citation_precision)}")
            outcomes.append(outcome)
    return outcomes


def _as_run(trace: Trace) -> dict[str, Any]:
    """The trace as job-score reads it back from the file."""
    return json.loads(trace.to_json())


# --- The comparison -------------------------------------------------------------

METRICS = ("retrieval_recall", "citation_recall", "citation_precision")


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def _avg(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return mean(present) if present else None


def compare(postings: list[Posting], runs: dict[str, list[dict[str, Any]]], labels: list[str]) -> str:
    """One table per setup (model, search and label), each posting a row, then their average.

    `runs` is each posting's traces, as read from its file. Only runs with one of `labels`
    count. The average gives each posting the same weight, however many runs it has, as
    the tables in docs/evals.md do.
    """
    by_setup: dict[str, dict[str, list[RunScore]]] = defaultdict(lambda: defaultdict(list))
    for posting in postings:
        for run in runs.get(posting.name, []):
            if run.get("label", "") in labels:
                score = score_run(run, posting.requirements)
                by_setup[score.config][posting.name].append(score)
    if not by_setup:
        return f"No runs labelled {', '.join(repr(label) for label in labels)}"

    width = max(len("average"), *(len(p.name) for p in postings))
    header = f"  {'':<{width}}  {'runs':>4}  {'retrieved':>9}  {'cited':>6}  {'precision':>9}  {'made-up':>7}"
    blocks = []
    for setup, scores in by_setup.items():
        lines = [setup, header]
        averages: list[list[float | None]] = []
        for posting in postings:
            if not (these := scores.get(posting.name)):
                continue
            values = [_avg([getattr(s, m) for s in these]) for m in METRICS]
            averages.append(values)
            lines.append(_line(posting.name, width, len(these), values, sum(len(s.made_up) for s in these)))
        if len(averages) > 1:
            overall = [_avg([v[i] for v in averages]) for i in range(len(METRICS))]
            total = sum(len(s) for s in scores.values())
            lines.append(_line("average", width, total, overall, sum(len(s.made_up) for v in scores.values()
                                                                       for s in v)))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _line(name: str, width: int, n: int, values: list[float | None], made_up: int) -> str:
    retrieved, cited, precision = (_pct(v) for v in values)
    return f"  {name:<{width}}  {n:>4}  {retrieved:>9}  {cited:>6}  {precision:>9}  {made_up:>7}"
