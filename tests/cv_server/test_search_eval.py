"""cv-search-eval's scoring: what counts as found, and how the numbers are averaged."""
import pytest

from cv_server.search_eval import Case, Score, load_cases, main, summary


def case(expected=(), acceptable=(), requirement="Terraform") -> Case:
    return Case("acme", requirement, set(expected), set(acceptable))


def test_recall_counts_only_expected_ids_within_the_cut_off():
    s = Score(case(expected={"cv-1", "cv-2"}), found=["cv-9", "cv-1", "cv-8", "cv-7", "cv-6", "cv-2"])
    assert (s.recall(5), s.recall(10)) == (0.5, 1.0)


def test_precision_counts_acceptable_ids_as_right_too():
    s = Score(case(expected={"cv-1"}, acceptable={"cv-2"}), found=["cv-1", "cv-2", "cv-3", "cv-4"])
    assert s.precision(5) == 0.5


def test_a_gap_has_no_recall_and_should_find_nothing():
    found_nothing, found_something = Score(case(), []), Score(case(), ["cv-1"])
    assert found_nothing.recall(5) is None
    assert summary([found_nothing, found_something])["gaps empty"] == 0.5


def test_averages_leave_out_what_doesnt_apply():
    row = summary([Score(case(expected={"cv-1"}), ["cv-1"]), Score(case(), [])])  # one requirement, one gap
    assert (row["recall@5"], row["precision@5"], row["gaps empty"]) == (1.0, 1.0, 1.0)


def test_answer_keys_are_read_and_other_eval_files_skipped(tmp_path):
    (tmp_path / "acme.yaml").write_text(
        "posting: postings/acme.md\nrequirements:\n"
        "  - requirement: Terraform\n    expected: [cv-001]\n    acceptable: [cv-002]\n"
        "  - requirement: Kubernetes\n    expected: []\n", encoding="utf-8")
    (tmp_path / "claims.yaml").write_text("claims: []\n", encoding="utf-8")  # job-verify-eval's file
    cases = load_cases(tmp_path)
    assert [(c.requirement, c.expected, c.acceptable) for c in cases] == \
        [("Terraform", {"cv-001"}, {"cv-002"}), ("Kubernetes", set(), set())]


def test_keyword_needs_no_model_and_scores_the_fixture_cv(monkeypatch, tmp_path, capsys):
    import cv_server.server
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "acme.yaml").write_text(  # cv-001 is the fixture CV's Terraform entry
        "requirements:\n  - requirement: Terraform\n    expected: [cv-001]\n", encoding="utf-8")
    monkeypatch.setattr(cv_server.server, "DATA_DIR", tmp_path)

    main(["--modes", "keyword", "--details"])

    out = capsys.readouterr().out
    assert "1 requirements from 1 answer keys" in out
    assert out.splitlines()[3].split()[:2] == ["keyword", "100%"]  # recall@5
    assert "[acme] Terraform: all found" in out


def test_rerank_and_prefixes_reach_the_search(monkeypatch, tmp_path, capsys):
    import cv_server.search_eval as search_eval
    import cv_server.server
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "acme.yaml").write_text(
        "requirements:\n  - requirement: Terraform\n    expected: [cv-001]\n", encoding="utf-8")
    monkeypatch.setattr(cv_server.server, "DATA_DIR", tmp_path)
    encoded, reranked = [], []

    def encode(texts):
        encoded.extend(texts)
        return [[1.0] for _ in texts]  # every entry equally close: the keyword ranking decides

    def score(query, texts):
        reranked.append(query)
        return [0.0] * len(texts)

    monkeypatch.setattr(search_eval, "sentence_transformer", lambda model: encode)
    monkeypatch.setattr(search_eval, "cross_encoder", lambda model: score)

    main(["--modes", "hybrid", "--query-prefix", "q: ", "--rerank", "some/cross-encoder"])

    assert "q: Terraform" in encoded and reranked == ["Terraform"]
    assert capsys.readouterr().out.splitlines()[3].split()[:2] == ["hybrid", "100%"]


def test_no_answer_keys_is_a_message(monkeypatch, tmp_path):
    import cv_server.server
    monkeypatch.setattr(cv_server.server, "DATA_DIR", tmp_path)
    with pytest.raises(SystemExit, match="no answer keys"):
        main([])
