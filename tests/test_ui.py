"""Smoke tests for the Streamlit UI with canned results (no backend needed)."""
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

FINDING = {"severity": "high", "tool": "bandit", "rule": "B113", "file": "a.py", "line": 3, "message": "no timeout"}
NO_LINE = {"severity": "medium", "tool": "radon", "rule": "MI-C", "file": "b.py", "line": None, "message": "low MI"}


def result(task):
    return {"success": True, "task_type": task, "result": f"{task} report", "findings": [FINDING, NO_LINE],
            "files_processed": 2, "processing_time": 3.0, "_repo_label": "demo", "_finished": "17 Dec 10:00",
            "statistics": {"total_functions": 1, "total_classes": 0, "total_lines": 20,
                           "languages": {"python": {"files": 2, "lines": 20}}},
            "metadata": {"analyzers": {"bandit": {"status": "ok", "findings": 1},
                                       "radon": {"status": "timeout", "reason": "slow"}},
                         "repo_id": "abc", "file_lines": {"a.py": 12, "b.py": 8},
                         "skipped_large_files": [{"path": "x.min.js", "size_kb": 300, "reason": "minified"}]}}


def app(monkeypatch):
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")   # nothing listens: the sidebar shows "not reachable"
    at = AppTest.from_file("ui/streamlit_app.py", default_timeout=30)
    at.session_state["results_cache"] = {"refactor": result("refactor"), "auto": result("auto")}
    at.session_state["last_result"] = result("auto")
    return at


def test_two_results_with_findings_render(monkeypatch):
    at = app(monkeypatch).run()
    assert not at.exception, at.exception                  # used to crash: duplicate widget keys
    assert len(at.tabs) == 2 and "Backend not reachable" in at.sidebar.error[0].value
    labels = at.selectbox[0].options
    assert "a.py:3 B113" in labels[0] and ":None" not in labels[1] and ".0 " not in labels[0]


def test_dashboard_uses_parser_languages(monkeypatch):
    from unittest import mock
    at = app(monkeypatch)
    with mock.patch("streamlit_option_menu.option_menu", return_value="Dashboard"):
        at.run()
    assert not at.exception, at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Languages"] == "1" and metrics["Lines"] == "20" and metrics["Skipped files"] == "1"
