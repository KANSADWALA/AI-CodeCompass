import io
import zipfile

import pytest
from fastapi.testclient import TestClient

from agents.code_fetcher import CodeFetcherAgent, parse_github_url
from agents.parser_agent import ParserAgent
from agents.refactor_agent import RefactorAgent
from core.graph_workflow import filter_files, is_test_path

PY_SRC = '''
import os

def top():
    """doc"""
    return 1

class Foo:
    def a(self):
        pass

    def b(self, x):
        return x
'''


def make_zip(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_python_methods_not_double_counted():
    parsed = ParserAgent().parse_files({"m.py": PY_SRC})["m.py"]
    assert isinstance(parsed, dict) and parsed["error"] is None
    assert [f["name"] for f in parsed["functions"]] == ["top"]
    assert [m["name"] for m in parsed["classes"][0]["methods"]] == ["a", "b"]
    assert parsed["imports"][0]["module"] == "os"


def test_refactor_sees_parsed_dicts():
    # Regression: dicts always carry "error": None, which used to make every file get skipped
    parsed = ParserAgent().parse_files({"m.py": PY_SRC})
    issues = RefactorAgent()._identify_code_issues({"m.py": PY_SRC}, parsed)
    missing = {i.get("function") or i.get("class") for i in issues["missing_docs"]}
    assert missing == {"Foo", "Foo.a", "Foo.b"}


def test_duplicate_detection_reports_each_pair_once():
    block = "\n".join(f"value_{i} = compute_something_long({i}, another_argument)" for i in range(8))
    files = {"a.py": block, "b.py": block, "c.py": "x = 1\n"}
    issues = {"duplicate_code": []}
    RefactorAgent()._check_duplicate_code(files, issues)
    assert [(d["file1"], d["file2"]) for d in issues["duplicate_code"]] == [("a.py", "b.py")]


@pytest.mark.parametrize("path,expected", [
    ("tests/test_x.py", True), ("src/foo_test.go", True), ("web/app.spec.ts", True),
    ("src/latest.py", False), ("contest/main.py", False),
])
def test_is_test_path(path, expected):
    assert is_test_path(path) is expected


def test_filter_files_limits_and_filters():
    files = {f"f{i}.py": "" for i in range(10)} | {"tests/test_a.py": "", "x.md": ""}
    out = filter_files(files, [".py"], include_tests=False, max_files=3)
    assert list(out) == ["f0.py", "f1.py", "f2.py"]
    assert filter_files(out, [".py"], False, 3) == out  # idempotent


def test_zip_strips_top_dir_skips_vendored_and_large():
    fetcher = CodeFetcherAgent(max_file_kb=1)
    data = make_zip({
        "repo-main/app.py": "print(1)",
        "repo-main/node_modules/x.js": "x",
        "repo-main/.git/config.json": "{}",
        "repo-main/big.py": "a" * 2048,
        "repo-main/image.png": "bin",
    })
    files, skipped = fetcher.fetch_from_zip_bytes(data)
    assert files == {"app.py": "print(1)"}
    assert skipped == [{"path": "big.py", "size_kb": 2, "reason": "too large"}]


def test_bad_zip_raises_value_error():
    with pytest.raises(ValueError):
        CodeFetcherAgent().fetch_from_zip_bytes(b"not a zip")


@pytest.mark.parametrize("url,expected", [
    ("https://github.com/a/b", ("a", "b", None)),
    ("github.com/a/b.git", ("a", "b", None)),
    ("https://github.com/a/b/tree/dev/src", ("a", "b", "dev")),
])
def test_parse_github_url(url, expected):
    assert parse_github_url(url) == expected


@pytest.mark.parametrize("url", ["https://evil.com/a/b", "http://169.254.169.254/a/b", "https://github.com/a"])
def test_parse_github_url_rejects(url):
    with pytest.raises(ValueError):
        parse_github_url(url)


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return "fake answer"


class FakeChat:
    """Tool-calling chat stand-in: looks up a symbol once, then answers."""

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        from langchain_core.messages import AIMessage, ToolMessage
        if not any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(content="", tool_calls=[{"name": "get_symbol", "args": {"name": "top"},
                                                      "id": "c1", "type": "tool_call"}])
        return AIMessage(content="top returns 1 (`m.py:4`)")


@pytest.fixture
def client(tmp_path, monkeypatch):
    from api.main import app, agents, last_repo
    monkeypatch.setenv("CODECOMPASS_DB", str(tmp_path / "memory.db"))  # never touch the real memory file
    with TestClient(app) as c:
        last_repo.clear()
        fake = FakeLLM()
        for name in ("summary", "doc_generator", "refactor", "qa", "planner", "fixer"):
            agents[name].llm = fake
        agents["qa"].chat = FakeChat()
        c.fake = fake
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "healthy" and "parser" in body["agents_loaded"]


def test_analyze_zip_docs_end_to_end(client):
    resp = client.post("/analyze-zip", data={"task_type": "docs"},
                       files={"file": ("r.zip", make_zip({"r/m.py": PY_SRC}), "application/zip")})
    body = resp.json()
    assert resp.status_code == 200 and body["success"], body
    assert body["files_processed"] == 1 and body["statistics"]["total_functions"] == 1
    # the class and its methods reach the LLM prompt (bug: docs used to get an empty structure)
    assert any("Foo" in p and "methods: a, b" in p for p in client.fake.prompts)


def test_analyze_reuses_code_files(client):
    resp = client.post("/analyze", json={"task_type": "summary", "code_files": {"m.py": PY_SRC}})
    body = resp.json()
    assert body["success"] and body["result"] == "fake answer"
    assert "m.py" in body["parsed_code"]


def test_repo_path_disabled_by_default(client):
    body = client.post("/analyze", json={"task_type": "summary", "repo_path": "C:/"}).json()
    assert not body["success"] and "ALLOW_LOCAL_REPO_PATH" in body["result"]


def test_question_requires_analysis(client):
    assert client.post("/question", json={"question": "what?"}).status_code == 400


def test_qa_agent_through_api(client):
    body = client.post("/analyze", json={"task_type": "qa", "user_query": "what does top do?",
                                         "code_files": {"m.py": PY_SRC}}).json()
    assert body["success"] and body["result"].startswith("top returns 1")
    assert body["steps"][0]["tool"] == "get_symbol"
    assert body["sources"] == [{"file_path": "m.py", "start_line": 4, "end_line": 6}]
    # follow-up question reuses the analyzed repo
    follow = client.post("/question", json={"question": "and again?"}).json()
    assert follow["mode"] == "agent" and follow["steps"][0]["tool"] == "get_symbol"


def test_refactor_returns_findings(client):
    body = client.post("/analyze", json={"task_type": "refactor",
                                         "code_files": {"m.py": "import os\n\ndef f():\n    return y\n"}}).json()
    assert body["success"] and body["result"] == "fake answer"
    assert set(body["metadata"]["analyzers"]) == {"ruff", "radon", "bandit", "vulture"}
    if body["metadata"]["analyzers"]["ruff"]["status"] == "ok":
        assert {"F401", "F821"} <= {f["rule"] for f in body["findings"]}


def test_auto_runs_planned_steps(client):
    # FakeLLM returns no JSON, so the keyword fallback plans summary + refactor + qa
    body = client.post("/analyze", json={"task_type": "auto", "code_files": {"m.py": PY_SRC},
                                         "user_query": "Give me an overview, find bugs, and how does top work?"}).json()
    assert body["success"], body
    plan = body["metadata"]["plan"]
    assert plan["source"] == "fallback" and [s["task"] for s in plan["steps"]] == ["summary", "refactor", "qa"]
    assert [r["status"] for r in body["metadata"]["step_results"]] == ["ok", "ok", "ok"]
    assert "## Summary" in body["result"] and "## Q&A:" in body["result"] and "top returns 1" in body["result"]
    assert body["steps"][0]["tool"] == "get_symbol"   # qa sources/steps still come back
    assert body["metadata"]["memory"]["conversation_id"]   # follow-ups work after an auto run with a Q&A step


def test_auto_two_questions_and_failing_step(client, monkeypatch):
    from api.main import agents
    monkeypatch.setattr(agents["planner"], "plan", lambda req, files: {"source": "llm", "steps": [
        {"task": "qa", "question": "what does top do?"}, {"task": "docs"}, {"task": "qa", "question": "again?"}]})
    monkeypatch.setattr(agents["doc_generator"], "generate_documentation",
                        lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    body = client.post("/analyze", json={"task_type": "auto", "user_query": "x",
                                         "code_files": {"m.py": PY_SRC}}).json()
    assert body["success"], body
    assert [r["status"] for r in body["metadata"]["step_results"]] == ["ok", "error", "ok"]
    assert "This step failed: boom" in body["result"]
    assert len(body["steps"]) == 2 and body["sources"] == [{"file_path": "m.py", "start_line": 4, "end_line": 6}]


def test_auto_without_request_plans_summary(client):
    body = client.post("/analyze", json={"task_type": "auto", "code_files": {"m.py": PY_SRC}}).json()
    assert body["success"] and [s["task"] for s in body["metadata"]["plan"]["steps"]] == ["summary"]


def test_fix_propose_apply_flow(client, monkeypatch):
    from api.main import agents
    client.post("/analyze", json={"task_type": "summary", "code_files": {"m.py": PY_SRC}})
    lines = PY_SRC.splitlines()
    line = next(i for i, x in enumerate(lines, 1) if x.startswith("def top"))
    monkeypatch.setattr(agents["fixer"].llm, "invoke", lambda p: "```python\ndef top():\n    return 2\n```")
    prop = client.post("/fix", json={"file": "m.py", "line": line, "instruction": "return 2"}).json()
    assert "+    return 2" in prop["diff"] and "new_content" not in prop
    applied = client.post(f"/fix/{prop['id']}/apply").json()
    assert applied["applied"] and "return 2" in applied["new_content"]
    assert client.post(f"/fix/{prop['id']}/apply").status_code == 404          # can't apply twice
    # a proposal made before that change is now stale
    monkeypatch.setattr(agents["fixer"].llm, "invoke", lambda p: "```python\ndef top():\n    return 3\n```")
    stale = client.post("/fix", json={"file": "m.py", "line": line, "instruction": "return 3"})
    monkeypatch.setattr(agents["fixer"].llm, "invoke", lambda p: "```python\ndef top():\n    return 4\n```")
    other = client.post("/fix", json={"file": "m.py", "line": line, "instruction": "return 4"}).json()
    assert client.post(f"/fix/{other['id']}/apply").status_code == 200
    assert stale.status_code == 200 and client.post(f"/fix/{stale.json()['id']}/apply").status_code == 409


def test_fix_errors(client):
    assert client.post("/fix", json={"file": "m.py", "instruction": "x"}).status_code == 400   # nothing analyzed
    client.post("/analyze", json={"task_type": "summary", "code_files": {"m.py": PY_SRC}})
    assert client.post("/fix", json={"instruction": "x"}).status_code == 400
    assert client.post("/fix", json={"file": "zz.py", "instruction": "x"}).status_code == 422
    assert client.delete("/fix/nope").status_code == 404


def test_new_analysis_drops_old_proposals(client, monkeypatch):
    from api.main import agents
    client.post("/analyze", json={"task_type": "summary", "code_files": {"m.py": PY_SRC}})
    line = next(i for i, x in enumerate(PY_SRC.splitlines(), 1) if x.startswith("def top"))
    monkeypatch.setattr(agents["fixer"].llm, "invoke", lambda p: "```python\ndef top():\n    return 2\n```")
    prop = client.post("/fix", json={"file": "m.py", "line": line, "instruction": "return 2"}).json()
    client.post("/analyze", json={"task_type": "summary", "code_files": {"m.py": PY_SRC}})
    assert client.post(f"/fix/{prop['id']}/apply").status_code == 404


def test_followups_remember_the_conversation(client):
    from api.main import agents
    seen = []
    orig = agents["qa"].answer_question
    agents["qa"].answer_question = lambda q, repo, extra_context=None, **kw: seen.append(extra_context) or orig(q, repo)
    try:
        first = client.post("/analyze", json={"task_type": "qa", "user_query": "what does top do?",
                                              "code_files": {"m.py": PY_SRC}, "label": "demo"}).json()
        cid = first["metadata"]["memory"]["conversation_id"]
        assert cid and first["metadata"]["memory"]["repo_id"]
        follow = client.post("/question", json={"question": "where is it called?", "conversation_id": cid}).json()
        assert follow["conversation_id"] == cid
        assert "what does top do?" in seen[-1] and "top returns 1" in seen[-1]   # history reached the agent
        convo = client.get(f"/conversations/{cid}").json()["messages"]
        assert [m["role"] for m in convo] == ["user", "assistant", "user", "assistant"]
        # an unknown conversation id starts a new one instead of failing
        fresh = client.post("/question", json={"question": "hi", "conversation_id": "nope"}).json()
        assert fresh["conversation_id"] not in (cid, "nope")
    finally:
        agents["qa"].answer_question = orig


def test_memory_survives_restart(client):
    from api.main import app, last_repo
    client.post("/analyze", json={"task_type": "summary", "code_files": {"m.py": PY_SRC}, "label": "demo"})
    last_repo.clear()
    with TestClient(app) as restarted:   # lifespan runs again, like an API restart (same CODECOMPASS_DB)
        assert last_repo.get("label") == "demo" and "m.py" in last_repo["code_files"]
        repos = restarted.get("/repos").json()
        assert repos["memory_enabled"] and repos["repos"][0]["label"] == "demo"
        assert repos["current"] == repos["repos"][0]["repo_id"]


def test_switch_repo_by_id(client):
    a = client.post("/analyze", json={"task_type": "summary", "code_files": {"m.py": PY_SRC}}).json()
    client.post("/analyze", json={"task_type": "summary", "code_files": {"other.py": "def z():\n    return 0\n"}})
    rid = a["metadata"]["memory"]["repo_id"]
    body = client.post("/question", json={"question": "what does top do?", "repo_id": rid}).json()
    assert body["repo_id"] == rid and body["sources"][0]["file_path"] == "m.py"
    assert client.post("/question", json={"question": "x", "repo_id": "missing"}).status_code == 404


def test_refactor_trend_between_runs(client):
    v1 = {"m.py": "import os\nimport sys\n\ndef f():\n    return 1\n"}
    v2 = {"m.py": "import os\n\ndef f():\n    return y\n"}
    first = client.post("/analyze", json={"task_type": "refactor", "code_files": v1, "label": "repo"}).json()
    if first["metadata"]["analyzers"]["ruff"]["status"] != "ok":
        pytest.skip("ruff not installed")
    assert first["metadata"]["memory"]["trend"] is None          # nothing to compare with yet
    trend = client.post("/analyze", json={"task_type": "refactor", "code_files": v2, "label": "repo"}).json()[
        "metadata"]["memory"]["trend"]
    assert trend["fixed_count"] >= 1 and any("sys" in f["message"] for f in trend["fixed"])
    assert any(f["rule"] == "F821" for f in trend["new"])


def test_memory_off_still_answers(client, monkeypatch):
    from api.main import agents
    from core.memory import MemoryStore
    monkeypatch.setenv("CODECOMPASS_MEMORY", "off")
    monkeypatch.setitem(agents, "memory", MemoryStore())
    first = client.post("/analyze", json={"task_type": "qa", "user_query": "what does top do?",
                                          "code_files": {"m.py": PY_SRC}}).json()
    assert first["success"] and first["metadata"]["memory"]["conversation_id"] is None
    body = client.post("/question", json={"question": "what does top do?", "conversation_id": "x"}).json()
    assert body["answer"].startswith("top returns 1") and body["conversation_id"] is None
    assert client.get("/repos").json()["memory_enabled"] is False
    assert client.get("/conversations/x").status_code == 404


def test_question_stream_events(client):
    import json as _json
    client.post("/analyze", json={"task_type": "summary", "code_files": {"m.py": PY_SRC}})
    with client.stream("POST", "/question/stream", json={"question": "what does top do?"}) as resp:
        assert resp.status_code == 200
        events = [_json.loads(line) for line in resp.iter_lines() if line]
    types = [e["type"] for e in events]
    assert types[0] == "thinking" and "tool_call" in types and "tool_result" in types and "check" in types
    assert types[-1] == "answer" and types.count("answer") == 1
    assert events[-1]["answer"].startswith("top returns 1") and events[-1]["conversation_id"]
    call = next(e for e in events if e["type"] == "tool_call")
    assert call["tool"] == "get_symbol" and call["args"] == {"name": "top"}


def test_question_stream_errors(client, monkeypatch):
    import json as _json
    from api.main import agents
    assert client.post("/question/stream", json={"question": "x"}).status_code == 400   # nothing analyzed
    client.post("/analyze", json={"task_type": "summary", "code_files": {"m.py": PY_SRC}})
    monkeypatch.setattr(agents["qa"], "answer_question",
                        lambda *a, **k: (_ for _ in ()).throw(ConnectionError("ollama down")))
    with client.stream("POST", "/question/stream", json={"question": "x"}) as resp:
        events = [_json.loads(line) for line in resp.iter_lines() if line]
    assert events == [{"type": "error", "detail": "Question answering failed: ollama down"}]


def test_big_repo_flow_stays_on_disk(client, monkeypatch):
    """Zip -> files on disk; the response doesn't carry them; re-run and fix by repo id; restart keeps it."""
    from api.main import agents, last_repo
    from core.file_store import FileStore
    body = client.post("/analyze-zip", data={"task_type": "summary"},
                       files={"file": ("r.zip", make_zip({"r/m.py": PY_SRC, "r/u.py": "x = 1\n"}),
                                       "application/zip")}).json()
    assert body["success"] and body["code_files"] is None and body["parsed_code"] is None
    rid = body["metadata"]["repo_id"]
    assert body["metadata"]["file_lines"]["m.py"] >= len(PY_SRC.splitlines()) and isinstance(
        last_repo["code_files"], FileStore)
    again = client.post("/analyze", json={"task_type": "summary", "repo_id": rid}).json()
    assert again["success"] and again["metadata"]["repo_id"] == rid and again["files_processed"] == 2
    narrowed = client.post("/analyze", json={"task_type": "summary", "repo_id": rid, "max_files": 1}).json()
    assert narrowed["files_processed"] == 1 and narrowed["metadata"]["repo_id"] != rid
    client.post("/analyze", json={"task_type": "summary", "repo_id": rid})          # back to the whole repo
    line = next(i for i, x in enumerate(PY_SRC.splitlines(), 1) if x.startswith("def top"))
    monkeypatch.setattr(agents["fixer"].llm, "invoke", lambda p: "```python\ndef top():\n    return 2\n```")
    prop = client.post("/fix", json={"file": "m.py", "line": line, "instruction": "return 2"}).json()
    applied = client.post(f"/fix/{prop['id']}/apply").json()
    new_id = applied["repo_id"]
    assert new_id != rid and "return 2" in last_repo["code_files"]["m.py"]
    stored = agents["memory"].load_repo(new_id)
    assert "return 2" in stored["code_files"]["m.py"] and "m.py" in stored["parsed_code"]
    gone = client.post("/analyze", json={"task_type": "summary", "repo_id": "nope"}).json()
    assert not gone["success"] and "analyze it again" in gone["result"]
    # The user removes the repo's data when done: stored copy, history and the in-process copy all go
    path = last_repo["code_files"].path
    listed = client.get("/storage").json()
    assert listed["current"] == new_id and any(r["repo_id"] == new_id for r in listed["repos"])
    after = client.delete(f"/repos/{new_id}").json()
    import os
    assert not os.path.exists(path) and not last_repo and all(r["repo_id"] != new_id for r in after["repos"])
    assert client.delete(f"/repos/{new_id}").status_code == 404
    assert client.delete("/storage").json()["not_deleted"] == []
