import subprocess

import pytest

from agents.parser_agent import ParserAgent
from agents.refactor_agent import RefactorAgent
from core import static_analysis
from core.static_analysis import run_static_analysis, write_python_files

BAD = '''import os
import subprocess


def run(cmd):
    subprocess.call(cmd, shell=True)
    return undefined_name


def branchy(x):
    if x == 1:
        return 1
    elif x == 2:
        return 2
    elif x == 3:
        return 3
    elif x == 4:
        return 4
    elif x == 5:
        return 5
    elif x == 6:
        return 6
    elif x == 7:
        return 7
    elif x == 8:
        return 8
    elif x == 9:
        return 9
    elif x == 10:
        return 10
    return 0


def never_called():
    pass
'''

FILES = {"pkg/bad.py": BAD, "README.md": "# hi"}
ALL = all(static_analysis._installed(t) for t in static_analysis.ANALYZERS)
needs_tools = pytest.mark.skipif(not ALL, reason="ruff/radon/bandit/vulture not installed")


@needs_tools
def test_all_analyzers_find_real_issues():
    report = run_static_analysis(FILES)
    assert {n: i["status"] for n, i in report["tools"].items()} == dict.fromkeys(static_analysis.ANALYZERS, "ok")
    by_tool = {}
    for f in report["findings"]:
        assert f["file"] == "pkg/bad.py"          # paths mapped back to repo-relative
        by_tool.setdefault(f["tool"], set()).add(f["rule"].split()[0])
    assert {"F401", "F821"} <= by_tool["ruff"]      # unused import, undefined name
    assert any(r.startswith("CC-") for r in by_tool["radon"])  # branchy() complexity 11
    assert "B602" in by_tool["bandit"]               # subprocess with shell=True
    assert "dead-code" in by_tool["vulture"]
    sev = [f["severity"] for f in report["findings"]]
    assert sev == sorted(sev, key=static_analysis.SEVERITY_ORDER.get)  # most severe first
    assert report["findings"][0]["severity"] == "high"


@needs_tools
def test_crlf_files_keep_correct_line_numbers():
    report = run_static_analysis({"w.py": "import os\r\n\r\n\r\nx = undefined_name\r\n"})
    lines = {f["rule"]: f["line"] for f in report["findings"] if f["tool"] == "ruff"}
    assert lines["F401"] == 1 and lines["F821"] == 4


def test_no_python_files_skips_everything():
    report = run_static_analysis({"a.js": "x"})
    assert report["findings"] == [] and all(i["status"] == "skipped" for i in report["tools"].values())


def test_missing_tool_is_skipped(monkeypatch):
    monkeypatch.setattr(static_analysis, "_installed", lambda m: m != "bandit")
    monkeypatch.setattr(static_analysis, "ANALYZERS", {"bandit": static_analysis._bandit})
    report = run_static_analysis(FILES)
    assert report["tools"]["bandit"]["status"] == "skipped" and "pip install bandit" in report["tools"]["bandit"]["reason"]


def test_timeout_and_crash_only_skip_that_tool(monkeypatch):
    def slow(root, timeout):
        raise subprocess.TimeoutExpired("ruff", timeout)

    def broken(root, timeout):
        raise ValueError("bad json")

    monkeypatch.setattr(static_analysis, "_installed", lambda m: True)
    monkeypatch.setattr(static_analysis, "ANALYZERS", {"ruff": slow, "radon": broken})
    report = run_static_analysis(FILES, timeout=1)
    assert report["tools"]["ruff"]["status"] == "timeout"
    assert report["tools"]["radon"] == {"status": "error", "reason": "bad json"}


def test_unsafe_paths_are_not_written(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    written = write_python_files({"../escape.py": "x", "/abs.py": "x", "ok/a.py": "x", "a.txt": "x"}, str(root))
    assert written == ["ok/a.py"]
    assert not (tmp_path / "escape.py").exists()


def test_refactor_agent_keeps_findings_when_llm_fails(monkeypatch):
    class DownLLM:
        def invoke(self, prompt):
            raise ConnectionError("Ollama is down")

    monkeypatch.setattr("agents.refactor_agent.run_static_analysis",
                        lambda files: {"tools": {"ruff": {"status": "ok", "findings": 1}},
                                       "findings": [{"tool": "ruff", "rule": "F821", "severity": "high",
                                                     "file": "pkg/bad.py", "line": 7, "message": "undefined"}]})
    agent = RefactorAgent()
    agent.llm = DownLLM()
    result = agent.analyze_code(FILES, ParserAgent().parse_files(FILES))
    assert "Could not generate" in result["report"] and len(result["findings"]) == 1


def test_refactor_prompt_contains_measured_findings(monkeypatch):
    class Capture:
        prompt = ""

        def invoke(self, prompt):
            Capture.prompt = prompt
            return "plan"

    monkeypatch.setattr("agents.refactor_agent.run_static_analysis",
                        lambda files: {"tools": {"bandit": {"status": "ok", "findings": 1},
                                                 "vulture": {"status": "skipped", "reason": "not installed"}},
                                       "findings": [{"tool": "bandit", "rule": "B602 shell", "severity": "high",
                                                     "file": "pkg/bad.py", "line": 6, "message": "shell=True"}]})
    agent = RefactorAgent()
    agent.llm = Capture()
    assert agent.analyze_code(FILES, ParserAgent().parse_files(FILES))["report"] == "plan"
    assert "[high] bandit B602 shell at pkg/bad.py:6" in Capture.prompt
    assert "vulture: skipped (not installed)" in Capture.prompt


def test_prompt_puts_project_code_before_docs_and_tests():
    from agents.refactor_agent import _is_peripheral
    assert _is_peripheral("docs_src/a/tutorial001.py") and _is_peripheral("tests/test_x.py")
    assert _is_peripheral("examples/demo.py") and not _is_peripheral("fastapi/routing.py")
    assert not _is_peripheral("docs.py")   # only folders count


def test_huge_file_is_flagged_not_scored(tmp_path, monkeypatch):
    pytest.importorskip("radon")
    import core.static_analysis as sa
    monkeypatch.setattr(sa, "MI_MAX_BYTES", 1000)
    (tmp_path / "big.py").write_text("x = 1\n" * 400)
    (tmp_path / "small.py").write_text("y = 2\n")
    found = sa._maintainability(str(tmp_path))
    assert [f["rule"] for f in found] == ["MI-size"] and found[0]["file"] == "big.py"
