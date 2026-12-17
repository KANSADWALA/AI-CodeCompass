import pytest


@pytest.fixture(autouse=True)
def _repo_stores_in_tmp(tmp_path, monkeypatch):
    """Fetched repos are written to disk; keep the tests' copies out of the project's data/ folder."""
    monkeypatch.setenv("CODECOMPASS_STORE_DIR", str(tmp_path / "repos"))
