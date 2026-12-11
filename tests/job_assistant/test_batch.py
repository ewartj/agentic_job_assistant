"""job-eval's batch (job_assistant.evals.batch): which postings run, in what order, and the table."""
import json

import pytest

from job_assistant.evals.batch import Posting, compare, load_postings, run_batch
from job_assistant.evals.scoring import Requirement, score_run
from job_assistant.traces import Trace, Turn

pytestmark = pytest.mark.anyio

KNOWN = {"cv-001", "cv-002", "cv-003"}


def write_key(evals, name, posting=True):
    (evals / "postings").mkdir(parents=True, exist_ok=True)
    (evals / "postings" / f"{name}.md").write_text(f"---\ncompany: Acme\n---\nThe {name} advert", encoding="utf-8")
    lines = [f"posting: postings/{name}.md"] if posting else []
    lines += ["requirements:", "  - requirement: Terraform", "    expected: [cv-001]"]
    (evals / f"{name}.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def trace(retrieved, cited):
    t = Trace(task="", provider="pipeline-ollama", model="qwen", mode="tools", search="hybrid")
    t.turns = [Turn("", [{"name": "get_cv_evidence", "args": {}, "cv_ids": retrieved, "is_error": False}], 1, 1, 0.1)]
    t.cited_ids = cited
    t.stop = "done"
    return t


def test_every_answer_key_with_a_posting_is_loaded_without_its_front_matter(tmp_path):
    write_key(tmp_path, "acme")
    write_key(tmp_path, "beta")
    write_key(tmp_path, "no_posting", posting=False)  # e.g. a key written before postings were saved
    (tmp_path / "claims.yaml").write_text("claims: []\n", encoding="utf-8")  # job-verify-eval's file
    postings = load_postings(tmp_path, KNOWN)
    assert [(p.name, p.text.strip()) for p in postings] == [("acme", "The acme advert"), ("beta", "The beta advert")]


def test_named_postings_only_and_an_unknown_name_is_an_error(tmp_path):
    write_key(tmp_path, "acme")
    write_key(tmp_path, "beta")
    assert [p.name for p in load_postings(tmp_path, KNOWN, ["beta"])] == ["beta"]
    with pytest.raises(SystemExit, match="typo"):
        load_postings(tmp_path, KNOWN, ["beta", "typo"])


async def test_rounds_take_turns_and_each_run_is_saved_with_the_label(tmp_path):
    postings = [Posting("acme", "acme advert", []), Posting("beta", "beta advert", [])]
    order = []

    async def run_one(text):
        order.append(text)
        return trace(["cv-001"], ["cv-001"])

    outcomes = await run_batch(postings, 2, run_one, tmp_path, "match-v1", progress=lambda line: None)

    assert order == ["acme advert", "beta advert", "acme advert", "beta advert"]
    assert [(o.posting, o.round) for o in outcomes] == [("acme", 1), ("beta", 1), ("acme", 2), ("beta", 2)]
    saved = [json.loads(line) for line in (tmp_path / "acme.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(saved) == 2 and {run["label"] for run in saved} == {"match-v1"}


async def test_a_failed_run_is_reported_and_the_batch_carries_on(tmp_path):
    postings = [Posting("acme", "acme advert", []), Posting("beta", "beta advert", [])]
    lines = []

    async def run_one(text):
        if text == "acme advert":
            raise ConnectionError("Ollama went away")
        return trace([], [])

    outcomes = await run_batch(postings, 1, run_one, tmp_path, "x", progress=lines.append)

    assert [o.trace is None for o in outcomes] == [True, False]
    assert "ConnectionError: Ollama went away" in outcomes[0].error
    assert any("acme: FAILED" in line for line in lines)
    assert not (tmp_path / "acme.jsonl").exists() and (tmp_path / "beta.jsonl").exists()


def run_dict(t, label):
    t.label = label
    return json.loads(t.to_json())


def test_compare_averages_each_posting_then_the_postings_and_keeps_labels_apart():
    key = [Requirement("Terraform", {"cv-001", "cv-002"})]
    postings = [Posting("acme", "", key), Posting("beta", "", key)]
    runs = {
        "acme": [run_dict(trace(["cv-001", "cv-002"], ["cv-001", "cv-002"]), "v1"),  # cited 100%
                 run_dict(trace(["cv-001", "cv-002"], ["cv-001"]), "v1"),  # cited 50%
                 run_dict(trace(["cv-001"], []), "old")],  # another label: left out
        "beta": [run_dict(trace(["cv-001"], ["cv-001", "cv-003"]), "v1")],  # cv-003 never retrieved
    }
    table = compare(postings, runs, ["v1"])
    rows = {line.split()[0]: line.split()[1:] for line in table.splitlines()[2:]}

    assert table.splitlines()[0] == "pipeline-ollama/qwen [tools, hybrid search] v1"
    assert rows["acme"] == ["2", "100%", "75%", "100%", "0"]
    assert rows["beta"] == ["1", "50%", "50%", "50%", "1"]
    assert rows["average"] == ["3", "75%", "62%", "75%", "1"]  # (75 + 50) / 2, each posting weighed once


def test_compare_with_no_matching_runs_says_so():
    assert compare([Posting("acme", "", [])], {"acme": []}, ["v9"]) == "No runs labelled 'v9'"


def test_the_label_keeps_setups_apart_in_job_score_and_old_traces_have_none():
    key = [Requirement("Terraform", {"cv-001"})]
    labelled = run_dict(trace(["cv-001"], ["cv-001"]), "match-v1")
    old = {k: v for k, v in labelled.items() if k != "label"}
    assert score_run(labelled, key).config.endswith("hybrid search] match-v1")
    assert score_run(old, key).config.endswith("hybrid search]")
