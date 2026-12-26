"""Tests for the private dataset sync guardrails."""

from pathlib import Path

from scripts.dataset import data_files, is_data_path


def test_collected_data_paths_are_refused() -> None:
    """Refuse every path that carries collected data."""
    assert is_data_path("data/matches.jsonl")
    assert is_data_path("data/private/matches.jsonl")
    assert is_data_path("test.ipynb")
    assert is_data_path("docs/samples/match_1.json.gz")


def test_code_and_docs_pass() -> None:
    """Let code and written docs through."""
    assert not is_data_path("scripts/dataset.py")
    assert not is_data_path("data/notes.md")
    assert not is_data_path("docs/PRD.md")


def test_data_files_skip_the_response_cache(tmp_path: Path) -> None:
    """Sync JSONLs only, and never the response cache."""
    (tmp_path / "private").mkdir()
    (tmp_path / "fotmob_cache").mkdir()
    (tmp_path / "matches.jsonl").write_text("{}\n")
    (tmp_path / "private" / "pilot.jsonl").write_text("{}\n")
    (tmp_path / "fotmob_cache" / "cached.jsonl").write_text("{}\n")
    (tmp_path / "notes.md").write_text("hi\n")
    names = [p.relative_to(tmp_path).as_posix() for p in data_files(tmp_path)]
    assert names == ["matches.jsonl", "private/pilot.jsonl"]
