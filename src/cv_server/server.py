"""cv-server: exposes CV evidence and past cover letters over MCP (stdio).

Note: mcp 2.x renamed FastMCP -> MCPServer. Most tutorials (and the
Phase 2 plan) still say `from mcp.server.fastmcp import FastMCP`.
"""
import json
import os
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError

from cv_server.search import DEFAULT_MODEL, Search
from job_postings import list_postings, posting_path, split_front_matter

# data/ is gitignored (personal data); tests point this at tests/fixtures instead.
DATA_DIR = Path(os.environ.get("CV_SERVER_DATA_DIR", Path(__file__).resolve().parents[2] / "data"))

mcp = MCPServer("cv-server")


def _load(name: str) -> list[dict[str, Any]]:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


CV = _load("cv.json")
LETTERS = _load("letters.json")

# keyword (the default), embedding or hybrid: see search.py. job_assistant sets these from
# JOB_SEARCH and JOB_EMBEDDING_MODEL (config.server_env).
SEARCH = Search(CV, os.environ.get("CV_SERVER_SEARCH", "keyword"),
                model=os.environ.get("CV_SERVER_EMBEDDING_MODEL", DEFAULT_MODEL))


def _public(entry: dict[str, Any]) -> dict[str, Any]:
    """Tags are a search aid only - don't send them to the model."""
    return {k: entry[k] for k in ("id", "category", "text", "source")}


# --- Tools (model-controlled) -----------------------------------------------
# The docstring is what the model sees as the tool's description, and the type
# hints become the tool's JSON input schema.

@mcp.tool()
def list_past_applications() -> list[dict[str, Any]]:
    """List every job application on file (company, role, date, type) without the letter text.

    Call this first to discover exact company names before calling
    get_past_letters, or to see which kinds of roles the user has applied for.
    """
    return [
        {k: letter[k] for k in ("id", "company", "role", "date", "category")}
        for letter in LETTERS
    ]


@mcp.tool()
def get_cv_evidence(query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Search the user's CV for evidence supporting one skill, technology or job requirement.

    Each result is a single, self-contained claim about the user's experience,
    projects, skills, education or publications, with an `id` and the `source`
    document it came from.

    Call this once per requirement (e.g. "Terraform", then "mentoring",
    then "NLP") rather than with one long query - keyword matching works best
    with 1-3 focused terms, and exact phrases ("code review") rank above
    the same words found apart. Cite the returned `id`s for every claim you make
    about the user. An empty list means no keyword match: try a synonym or
    broader term (e.g. "IaC" -> "infrastructure") before concluding the user
    lacks that experience.

    Args:
        query: A skill, technology or requirement, e.g. "Terraform", "AWS Lambda",
            "mentoring juniors", "OMOP".
        limit: Maximum number of entries to return (default 10).
    """
    return [_public(entry) for _, entry in SEARCH.rank(query)[:limit]]


@mcp.tool()
def get_past_letters(company: str) -> list[dict[str, Any]]:
    """Get the full text of cover letters and application answers the user previously wrote to a company.

    Matching is a case-insensitive substring on the company name ("future"
    matches "Our Future Health"). If you don't know the exact name, call
    list_past_applications first. Returns an empty list if there is no match.

    Use these for the user's tone, structure and phrasing, not as a source of
    facts - cite get_cv_evidence for claims. Letters with status "draft" may
    contain errors; check `notes` for known issues.

    Args:
        company: Full or partial company name, e.g. "BBC", "Genomics England", "future health".
    """
    needle = company.strip().lower()
    return [letter for letter in LETTERS if needle in letter["company"].lower()]


# --- Resources (application/user-controlled) ---------------------------------
# The model can't call these. The client lists them (resources/list) and chooses
# what to read (resources/read) and put into context.
#
# Errors: only ResourceError messages reach the client; any other exception is a crash,
# reported as a generic internal error (-32603). ResourceNotFoundError, a ResourceError,
# also sends -32602 (invalid params), meaning "bad request", not "server broke".

@mcp.resource(
    "cv://full",
    name="Full CV",
    description="Every CV evidence entry, for putting the whole CV in context instead of searching it.",
    mime_type="application/json",
)
def full_cv() -> str:
    return json.dumps([_public(entry) for entry in CV], indent=2, ensure_ascii=False)


@mcp.resource(
    "cv://entry/{entry_id}",
    name="CV entry",
    description="A single CV evidence entry by id, e.g. cv://entry/cv-005.",
    mime_type="application/json",
)
def cv_entry(entry_id: str) -> str:
    for entry in CV:
        if entry["id"] == entry_id:
            return json.dumps(_public(entry), indent=2, ensure_ascii=False)
    raise ResourceNotFoundError(f"No CV entry with id {entry_id!r}")


# Postings are read from disk on every request (unlike the CV, loaded once), so a
# newly pasted posting shows up without restarting the server.
POSTINGS_DIR = DATA_DIR / "evals" / "postings"


@mcp.resource(
    "postings://index",
    name="Saved job postings",
    description="Every saved job posting: name, company, role, url and the date it was saved.",
    mime_type="application/json",
)
def postings_index() -> str:
    return json.dumps(list_postings(POSTINGS_DIR), indent=2, ensure_ascii=False)


@mcp.resource(
    "postings://posting/{name}",
    name="Job posting",
    description="One saved job posting's text, without its header, e.g. postings://posting/bbc_mle.",
    mime_type="text/markdown",
)
def posting(name: str) -> str:
    try:
        path = posting_path(POSTINGS_DIR, name)
    except ValueError as e:  # an unsafe or malformed name can't name any posting
        raise ResourceNotFoundError(str(e)) from e
    if not path.exists():
        raise ResourceNotFoundError(f"No saved posting named {name!r} - read postings://index for the names")
    return split_front_matter(path.read_text(encoding="utf-8"))[1]


def main() -> None:
    mcp.run()  # stdio by default
