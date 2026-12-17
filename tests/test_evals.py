import json
from pathlib import Path

from evals.run_evals import run, score, summarize

CASES = json.loads((Path(__file__).resolve().parent.parent / "evals" / "qa_cases.json").read_text(encoding="utf-8"))


def test_cases_file_is_valid():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids)) >= 10
    root = Path(__file__).resolve().parent.parent
    for c in CASES:
        assert c["question"].strip() and all(isinstance(f, list) and f for f in c["expect_facts"])
        assert all((root / f).exists() for f in c["expect_files"]), c["id"]   # cases must track real files


def test_score():
    case = {"expect_files": ["a.py"], "expect_facts": [["ruff"], ["sha", "hash"]]}
    good = score(case, {"answer": "Ruff runs; it compares a HASH", "sources": [{"file_path": "a.py"}]})
    assert good == {"file_hit": True, "fact_recall": 1.0, "missing_facts": [], "passed": True}
    cited = score(case, {"answer": "see a.py, ruff", "sources": []})
    assert cited["file_hit"] and cited["missing_facts"] == ["sha"] and not cited["passed"]
    assert not score(case, {"answer": "ruff sha", "sources": [{"file_path": "b.py"}]})["passed"]


def test_run_survives_errors():
    class Agent:
        def __init__(self):
            self.n = 0

        def answer_question(self, q, repo):
            self.n += 1
            if self.n == 2:
                raise ConnectionError("ollama down")
            return {"answer": "uses ruff in a.py", "sources": [], "steps": [{"tool": "grep"}],
                    "verification": {"status": "passed"}, "mode": "agent"}

    cases = [{"id": str(i), "question": "q", "expect_files": ["a.py"], "expect_facts": [["ruff"]]} for i in range(3)]
    report = run(Agent(), None, cases, log=lambda *_: None)
    s = report["summary"]
    assert s["cases"] == 3 and s["passed"] == 2 and s["errors"] == 1 and s["self_check_passed"] == 2
    assert report["results"][1]["error"] == "ollama down"


def test_summarize_empty():
    assert summarize([])["cases"] == 0
