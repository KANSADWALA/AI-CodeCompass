import pytest


@pytest.fixture(autouse=True)
def _repo_stores_in_tmp(tmp_path, monkeypatch):
    """Fetched repos are written to disk; keep the tests' copies out of the project's data/ folder."""
    monkeypatch.setenv("CODECOMPASS_STORE_DIR", str(tmp_path / "repos"))
    # The API loads the user's .env on import; tests must not pick up its settings (e.g. local folders on)
    monkeypatch.delenv("ALLOW_LOCAL_REPO_PATH", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setenv("CODECOMPASS_DB", str(tmp_path / "mem.db"))
