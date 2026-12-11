"""Settings: one place for paths and defaults, overridable from the environment."""
import argparse
import json
from pathlib import Path

import pytest
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from job_assistant.config import Settings, get_settings
from job_assistant.mcp import server
from job_assistant.workflow.runtime import ModelChoice, open_service

FIXTURES = Path(__file__).parents[1] / "fixtures"


@pytest.fixture
def fresh_settings():
    """get_settings() is cached per process; clear it around tests that change the environment."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_every_path_follows_the_data_dir(tmp_path):
    s = Settings(data_dir=tmp_path)
    paths = [s.cv_file, s.template, s.employers, s.postings_dir, s.claims_file, s.drafts_dir, s.traces_dir,
             s.letter_traces_dir, s.cv_traces_dir, s.runs_db, s.tracker_db]
    assert all(p.is_relative_to(tmp_path) for p in paths)
    env = s.server_env()
    assert (env["CV_SERVER_DATA_DIR"], env["TRACKER_DB"]) == (str(tmp_path), str(tmp_path / "tracker.db"))


def test_the_cv_servers_search_is_passed_on(tmp_path):
    env = Settings(data_dir=tmp_path, search="hybrid", embedding_model="some-model").server_env()
    assert (env["CV_SERVER_SEARCH"], env["CV_SERVER_EMBEDDING_MODEL"]) == ("hybrid", "some-model")


def test_settings_come_from_job_environment_variables(monkeypatch, tmp_path, fresh_settings):
    monkeypatch.setenv("JOB_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("JOB_PROVIDER", "ollama")
    monkeypatch.setenv("JOB_PORT", "9001")
    s = get_settings()
    assert (s.data_dir, s.provider, s.port) == (tmp_path, "ollama", 9001)


def test_command_line_defaults_come_from_settings_and_flags_override_them(monkeypatch, fresh_settings):
    monkeypatch.setenv("JOB_PROVIDER", "ollama")
    monkeypatch.setenv("JOB_CHECKER", "claude")
    parser = argparse.ArgumentParser()
    ModelChoice.add_arguments(parser)

    defaults = ModelChoice.from_args(parser, parser.parse_args([]))
    assert (defaults.provider, defaults.checker) == ("ollama", "claude")
    flagged = ModelChoice.from_args(parser, parser.parse_args(["--provider", "claude"]))
    assert flagged.provider == "claude"


def choose(*flags: str) -> ModelChoice:
    parser = argparse.ArgumentParser()
    ModelChoice.add_arguments(parser)
    return ModelChoice.from_args(parser, parser.parse_args(list(flags)))


def test_no_think_turns_off_only_the_drafting_models_thinking(fresh_settings):
    model, checker = choose("--provider", "ollama", "--no-think").models()
    assert model.reasoning is False
    assert checker is not None and checker.reasoning is None  # checks better thinking
    assert (model.model, checker.model) == ("qwen4:35b-a3b", "qwen4:35b-a3b")


def test_one_model_drafts_and_checks_when_their_settings_match(fresh_settings):
    assert choose("--provider", "ollama").models()[1] is None
    assert choose("--provider", "ollama", "--no-think", "--checker-no-think").models()[1] is None


def test_thinking_can_be_set_in_the_environment(monkeypatch, fresh_settings):
    monkeypatch.setenv("JOB_PROVIDER", "ollama")
    monkeypatch.setenv("JOB_NO_THINK", "true")
    choice = choose()
    assert (choice.no_think, choice.checker_no_think, choice.label) == (True, False, "ollama-nothink")


@pytest.mark.parametrize("flags", [["--provider", "claude", "--no-think"],
                                   ["--provider", "ollama", "--checker", "claude", "--checker-no-think"]])
def test_thinking_flags_only_apply_to_ollama(flags, fresh_settings):
    with pytest.raises(SystemExit):
        choose(*flags)


@pytest.mark.anyio
async def test_a_server_process_is_told_where_the_data_is(monkeypatch, fresh_settings):
    # The MCP server is a separate process that doesn't inherit our environment; it used to
    # read the default data/ whatever JOB_DATA_DIR said. Now it's given the path.
    monkeypatch.setenv("JOB_DATA_DIR", str(FIXTURES))
    async with stdio_client(server("cv-server")) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        index = await session.read_resource("postings://index")
    assert {p["name"] for p in json.loads(index.contents[0].text)} == {"acme_ds", "plain"}  # the fixtures'


@pytest.mark.anyio
async def test_the_real_service_opens_from_settings(monkeypatch, tmp_path, files, fresh_settings):  # noqa: F811
    # What job-apply and job-web do at start-up: real server processes, the checkpointer,
    # the template and employers file - all found through JOB_DATA_DIR. No model is called.
    template, _ = files  # the fixture writes cv.docx and employers.yaml into tmp_path
    for name in ("cv.json", "letters.json"):
        (tmp_path / name).write_text((FIXTURES / name).read_text(encoding="utf-8"), encoding="utf-8")
    template.replace(tmp_path / "cv_template.docx")
    (tmp_path / "employers.yaml").replace(tmp_path / "cv_employers.yaml")
    monkeypatch.setenv("JOB_DATA_DIR", str(tmp_path))

    async with open_service(ModelChoice(provider="ollama")) as service:
        assert await service.runs() == []
    assert (tmp_path / "runs.db").exists()  # the checkpointer went where the settings said
