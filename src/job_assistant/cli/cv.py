"""job-cv: tailor your CV to a posting, in your Word template, checking every bullet."""
import argparse
import asyncio
import json
from contextlib import AsyncExitStack
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from job_assistant.config import ROOT, get_settings
from job_assistant.console import utf8_output
from job_assistant.drafting.cv import Employers, cv_drafting, read_template
from job_assistant.drafting.engine import is_verified, round_report, run_draft
from job_assistant.events import print_progress
from job_assistant.llm import model_name
from job_assistant.mcp import server
from job_assistant.workflow.runtime import ModelChoice
from job_postings import split_front_matter


async def amain(args: argparse.Namespace, choice: ModelChoice) -> None:
    meta, posting = split_front_matter(args.posting.read_text(encoding="utf-8"))
    employers = Employers.load(args.employers)
    template = read_template(args.template, employers)
    model, checker_model = choice.models()
    concurrency = args.max_concurrency or choice.concurrency

    async with AsyncExitStack() as stack:
        read, write = await stack.enter_async_context(stdio_client(server("cv-server")))
        cv = await stack.enter_async_context(ClientSession(read, write))
        await cv.initialize()
        state = await run_draft(model, cv, posting, cv_drafting(employers, template),
                                company=meta.get("company") or "", role=meta.get("role") or "",
                                limit=args.limit, max_concurrency=concurrency, checker_model=checker_model,
                                examples=[template.current()], progress=print_progress)

    verified = is_verified(state["rounds"])
    stem = args.posting.stem
    settings = get_settings()
    settings.drafts_dir.mkdir(parents=True, exist_ok=True)
    from job_assistant.drafting.docx import save_cv  # leaves with the CLI, in cli/cv.py

    out, plan_path, warnings = save_cv(state, args.template, employers, settings.drafts_dir, stem, meta.get("role"))
    plan_md = plan_path.read_text(encoding="utf-8")

    settings.cv_traces_dir.mkdir(parents=True, exist_ok=True)
    record = {"started_at": datetime.now().isoformat(timespec="seconds"),
              "provider": f"cv-{choice.label}", "model": model_name(model),
              "checker": f"{choice.checker or choice.provider}/{model_name(checker_model or model)}", "posting": stem,
              "drafts": state.get("attempt", 0), "verified": verified, "rounds": state["rounds"],
              "plan": state.get("document", ""), "warnings": warnings}
    with (settings.cv_traces_dir / f"{stem}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    print(plan_md)
    print("---")
    print(f"{record['provider']}/{record['model']}  checker={record['checker']}  drafts={record['drafts']}  "
          + ("VERIFIED" if verified else "NOT VERIFIED"))
    print("\n".join(round_report(state["rounds"])))
    for w in warnings:
        print(f"WARNING: {w}")
    if not verified:
        print("WARNING: the CV still has unsupported points (listed above and in the plan file).")
    print(f"CV saved to {out}\nplan (with citations) saved to {plan_path}")


def main() -> None:
    utf8_output()
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Tailor your CV to a job posting, checking every bullet.")
    parser.add_argument("posting", type=Path, help="text/markdown file containing the job posting")
    parser.add_argument("--template", type=Path, default=get_settings().template,
                        help="your CV as a .docx (default data/cv_template.docx)")
    parser.add_argument("--employers", type=Path, default=get_settings().employers,
                        help="entry -> job mapping (default data/cv_employers.yaml)")
    ModelChoice.add_arguments(parser)
    parser.add_argument("--limit", type=int, default=10, help="results per search (default 10)")
    parser.add_argument("--max-concurrency", type=int,
                        help="branches run at once (default: all for Claude, 1 for Ollama)")
    args = parser.parse_args()
    asyncio.run(amain(args, ModelChoice.from_args(parser, args)))
