"""job-eval: run the pipeline over every answer-keyed posting, then compare setups in one table.

    uv run job-eval --label baseline --provider ollama --no-think            # 2 rounds of every posting
    uv run job-eval bbc_mle --label match-v1 --rounds 3 --provider ollama --no-think
    uv run job-eval --compare baseline match-v1                              # no runs: just the table

Each run is saved to its posting's traces with the label, as `job-pipeline --label` does,
so `job-score <posting>` still shows them one posting at a time. Which search cv-server
uses comes from JOB_SEARCH, and is recorded too.
"""
import argparse
import asyncio
import json
import sys

from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from job_assistant.assessment.pipeline import run_pipeline
from job_assistant.cli.pipeline import add_model_args, check_model_args, pipeline_model
from job_assistant.config import ROOT, get_settings
from job_assistant.console import utf8_output
from job_assistant.evals.batch import Posting, compare, load_postings, run_batch
from job_assistant.mcp import server


def read_runs(postings: list[Posting]) -> dict[str, list[dict]]:
    traces = get_settings().traces_dir
    runs = {}
    for posting in postings:
        path = traces / f"{posting.name}.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        runs[posting.name] = [json.loads(line) for line in lines if line.strip()]
    return runs


async def amain(args: argparse.Namespace, postings: list[Posting]) -> None:
    model, provider, concurrency = pipeline_model(args)
    total = args.rounds * len(postings)
    print(f"{total} runs: {args.rounds} rounds of {', '.join(p.name for p in postings)}, "
          f"search {get_settings().search}, label {args.label!r}", file=sys.stderr, flush=True)

    # One cv-server for the whole batch: starting it (and loading an embedding model) once.
    async with stdio_client(server("cv-server")) as (read, write), ClientSession(read, write) as session:
        await session.initialize()

        async def run_one(text: str):
            return await run_pipeline(model, session, text, provider=provider, limit=args.limit,
                                      max_concurrency=concurrency)

        outcomes = await run_batch(postings, args.rounds, run_one, get_settings().traces_dir, args.label,
                                   progress=lambda line: print(line, file=sys.stderr, flush=True))

    failed = [o for o in outcomes if o.trace is None]
    minutes = sum(o.seconds for o in outcomes) / 60
    print(f"\n{total - len(failed)} of {total} runs saved in {minutes:.0f} min"
          + (f"; {len(failed)} failed" if failed else ""), file=sys.stderr)
    print(compare(postings, read_runs(postings), [args.label]))


def main() -> None:
    utf8_output()
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run the pipeline over the answer-keyed postings and score it.")
    parser.add_argument("postings", nargs="*", help="answer key names, e.g. bbc_mle (default: every one)")
    parser.add_argument("--label", help="what this batch tries, e.g. baseline or match-v1 (required to run)")
    parser.add_argument("--rounds", type=int, default=2, help="runs of each posting (default 2)")
    parser.add_argument("--compare", nargs="+", metavar="LABEL",
                        help="run nothing: show the saved runs with these labels side by side")
    add_model_args(parser)
    args = parser.parse_args()
    check_model_args(parser, args)
    if not args.compare and not args.label:
        parser.error("give the batch a --label (or --compare labels, to run nothing)")
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")

    settings = get_settings()
    known_ids = {e["id"] for e in json.loads(settings.cv_file.read_text(encoding="utf-8"))}
    postings = load_postings(settings.evals_dir, known_ids, args.postings or None)
    if args.compare:
        print(compare(postings, read_runs(postings), args.compare))
    else:
        asyncio.run(amain(args, postings))
