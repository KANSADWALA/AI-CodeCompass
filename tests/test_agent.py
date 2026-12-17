import pytest
from langchain_core.messages import AIMessage, ToolMessage

from agents.parser_agent import ParserAgent
from agents.qa_agent import QAAgent, _collect_sources, _locations
from core.repo_tools import RepoIndex, build_tools

FILES = {
    "api/main.py": "from core.util import helper\n\n\ndef start():\n    \"\"\"Start it.\"\"\"\n    return helper(1)\n",
    "core/util.py": "def helper(x):\n    return x + 1\n\n\nclass Store:\n    def save(self, item):\n        return item\n",
    "README.md": "# Demo\n" + "line\n" * 300,
}


@pytest.fixture
def repo():
    return RepoIndex(FILES, ParserAgent().parse_files(FILES))


# ---------------- tools ----------------

def test_list_files_patterns(repo):
    assert "api/main.py" in repo.list_files("*.py") and "README.md" not in repo.list_files("*.py")
    assert "core/util.py" in repo.list_files("util")          # plain word = substring
    assert "No files match" in repo.list_files("*.java")


def test_read_file_ranges_and_paths(repo):
    out = repo.read_file("./core\\util.py", 2, 2)               # normalizes ./ and backslashes
    assert out.startswith("core/util.py lines 2-2 of 7") and "return x + 1" in out
    assert "lines 1-150 of 301" in repo.read_file("README.md")  # capped at 150 lines
    assert "start_line=151" in repo.read_file("README.md")
    assert "lines 301-301" in repo.read_file("README.md", 999, 5)  # out-of-range is clamped, not an error
    assert repo.read_file("main.py").startswith("api/main.py lines")  # unique file name resolves
    assert "Did you mean" in repo.read_file("core/utils.py")


def test_grep(repo):
    assert "core/util.py:1:" in repo.grep(r"def helper")
    assert "invalid regex" in repo.grep("helper(")            # falls back to literal search
    assert "No matches" in repo.grep("nonexistent_thing")
    assert "more matches" in repo.grep("line", max_results=3)


def test_get_symbol(repo):
    assert "function helper in core/util.py lines 1-2" in repo.get_symbol("helper")
    assert "method Store.save in core/util.py" in repo.get_symbol("Store.save")
    assert "method Store.save" in repo.get_symbol("save")
    assert "class Store" in repo.get_symbol("store")          # case-insensitive fallback
    assert "Similar: helper" in repo.get_symbol("helpr")


def test_find_usages_marks_definition(repo):
    out = repo.find_usages("helper")
    assert "core/util.py:1: [definition]" in out and "api/main.py:6:" in out
    assert "needs an identifier" in repo.find_usages("a b")


def test_search_code_without_index(repo):
    assert "unavailable" in repo.search_code("anything")


def test_tool_output_is_capped():
    big = RepoIndex({"a.txt": ("x" * 190 + "\n") * 400}, {})
    assert "[truncated" in big.read_file("a.txt")


def test_tools_have_schemas(repo):
    tools = {t.name: t for t in build_tools(repo)}
    assert set(tools) == {"list_files", "read_file", "grep", "search_code", "get_symbol", "find_usages"}
    assert "start_line" in tools["read_file"].args
    assert "4| def start():" in tools["read_file"].invoke({"path": "api/main.py", "start_line": "4", "end_line": 4})


# ---------------- agent loop ----------------

class ScriptedChat:
    """Stands in for ChatOllama: returns scripted replies and records what it was sent."""

    def __init__(self, replies, error=None):
        self.replies = list(replies)
        self.error = error
        self.calls = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if self.error:
            raise self.error
        self.calls.append(list(messages))
        return self.replies.pop(0) if self.replies else AIMessage(content="final answer")


class FakeLLM:
    def invoke(self, prompt):
        return "rag answer"


def call(name, args, i=0):
    return {"name": name, "args": args, "id": f"c{name}{i}", "type": "tool_call"}


def make_agent(replies, max_steps=8, error=None):
    agent = QAAgent(max_steps=max_steps)
    agent.chat = ScriptedChat(replies, error)
    agent.llm = FakeLLM()
    return agent


def assert_history_valid(messages):
    """Every AI tool call must be answered by a ToolMessage before the next AI message."""
    pending = set()
    for m in messages:
        if isinstance(m, ToolMessage):
            pending.discard(m.tool_call_id)
        elif isinstance(m, AIMessage):
            assert not pending, f"unanswered tool calls {pending}"
            pending = {c["id"] for c in m.tool_calls}


def test_agent_uses_tool_then_answers(repo):
    agent = make_agent([AIMessage(content="", tool_calls=[call("get_symbol", {"name": "helper"})]),
                        AIMessage(content="helper adds one (`core/util.py:1`).")])
    result = agent.answer_question("what does helper do?", repo)
    assert result["mode"] == "agent" and result["answer"].startswith("helper adds one")
    assert [s["tool"] for s in result["steps"]] == ["get_symbol"]
    assert result["sources"][0] == {"file_path": "core/util.py", "start_line": 1, "end_line": 2}
    # the tool result reached the model on its second turn
    assert any(isinstance(m, ToolMessage) and "def helper" in m.content for m in agent.chat.calls[1])


def test_agent_step_budget_forces_final_answer(repo):
    looping = [AIMessage(content="", tool_calls=[call("grep", {"pattern": f"p{i}"}, i)]) for i in range(4)]
    agent = make_agent(looping, max_steps=3)  # 4th tool request hits the budget
    result = agent.answer_question("q", repo)
    assert len(result["steps"]) == 3
    assert result["answer"] == "final answer"            # produced by the finalize step
    assert "tool budget" in agent.chat.calls[-1][-1].content
    assert_history_valid(agent.chat.calls[-1])


def test_agent_recovers_from_bad_calls(repo):
    agent = make_agent([
        AIMessage(content="", tool_calls=[call("delete_repo", {}), call("read_file", {"wrong": 1}, 1)]),
        AIMessage(content="done"),
    ])
    result = agent.answer_question("q", repo)
    previews = [s["result_preview"] for s in result["steps"]]
    assert "Unknown tool 'delete_repo'" in previews[0]
    assert "read_file failed" in previews[1]
    assert result["answer"] == "done"


def test_agent_repeated_call_is_flagged(repo):
    same = {"pattern": "helper"}
    agent = make_agent([AIMessage(content="", tool_calls=[call("grep", same, 0)]),
                        AIMessage(content="", tool_calls=[call("grep", same, 1)]),
                        AIMessage(content="ok")])
    result = agent.answer_question("q", repo)
    assert "already made this exact call" in result["steps"][1]["result_preview"]


def test_agent_caps_calls_per_turn(repo):
    many = [call("list_files", {"pattern": f"*{i}"}, i) for i in range(7)]
    agent = make_agent([AIMessage(content="", tool_calls=many), AIMessage(content="ok")])
    result = agent.answer_question("q", repo)
    assert sum("Skipped" in s["result_preview"] for s in result["steps"]) == 2
    assert_history_valid(agent.chat.calls[-1])


def test_agent_recovers_json_text_tool_call(repo):
    agent = make_agent([AIMessage(content='```json\n{"name": "get_symbol", "arguments": {"name": "start"}}\n```'),
                        AIMessage(content="start calls helper")])
    result = agent.answer_question("q", repo)
    assert [s["tool"] for s in result["steps"]] == ["get_symbol"]


def test_model_without_tool_support_falls_back_to_rag(repo):
    agent = make_agent([], error=Exception("registry.ollama.ai/library/llama2:latest does not support tools"))
    result = agent.answer_question("q", repo)
    assert result["mode"].startswith("rag") and "couldn't find" in result["answer"]


def test_other_errors_propagate(repo):
    agent = make_agent([], error=ConnectionError("Ollama is down"))
    with pytest.raises(ConnectionError):
        agent.answer_question("q", repo)


def test_empty_answer_falls_back(repo):
    agent = make_agent([AIMessage(content="   ")])
    assert agent.answer_question("q", repo)["mode"] == "rag (agent returned no answer)"


def test_empty_question(repo):
    assert make_agent([]).answer_question("  ", repo)["answer"] == "Please enter a question."


def test_sources_ignore_unknown_paths(repo):
    locs = _locations("grep", "2 match(es):\nnot/real.py:3: x\ncore/util.py:1: def helper", repo)
    assert locs == [{"file_path": "core/util.py", "start_line": 1, "end_line": None}]
    assert _collect_sources([{"locations": locs + locs}], repo) == locs  # one entry per file


def test_failing_progress_listener_is_ignored():
    from langchain_core.messages import AIMessage
    from agents.qa_agent import QAAgent
    from agents.parser_agent import ParserAgent
    from core.repo_tools import RepoIndex

    class Chat:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            return AIMessage(content="done")

    def boom(event):
        raise RuntimeError("listener broke")

    files = {"m.py": "def f():\n    return 1\n"}
    agent = QAAgent(max_steps=2)
    agent.chat = Chat()
    r = agent.answer_question("q", RepoIndex(files, ParserAgent().parse_files(files)), on_event=boom)
    assert r["answer"] == "done"
