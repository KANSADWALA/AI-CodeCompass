import pytest

from agents.fixer_agent import FixerAgent, extract_code, reindent, splice, strip_echoed_context
from agents.parser_agent import ParserAgent
from core.repo_tools import RepoIndex

SRC = ("import os\n\n\nclass Store:\n    def load(self, path):\n        data = open(path).read()\n"
       "        return data\n\n\ndef unused():\n    return undefined_name\n")


class Replies:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def fixer(*replies):
    f = FixerAgent()
    f.llm = Replies(*replies)
    return f


def repo(files=None):
    files = files or {"m.py": SRC}
    return RepoIndex(files, ParserAgent().parse_files(files))


FIXED_LOAD = "```python\ndef load(self, path):\n    with open(path) as fh:\n        data = fh.read()\n    return data\n```"


def test_proposes_focused_fix_in_enclosing_method():
    f = fixer(FIXED_LOAD)
    r = f.propose(repo(), "m.py", line=6, instruction="close the file")
    assert r["ok"], r
    p = r["proposal"]
    assert p["region"] == [5, 7]                     # just the method, not the whole file
    assert "+        with open(path) as fh:" in p["diff"] and p["diff"].startswith("--- a/m.py")
    assert p["checks"]["syntax"] == "ok" and p["attempts"] == ["ok"]
    assert "class Store:" in p["new_content"] and "def unused" in p["new_content"]
    assert ">>> CODE TO REWRITE (lines 5-7)" in f.llm.prompts[0]


def test_syntax_error_gets_one_retry():
    f = fixer("```python\ndef load(self, path)\n    return 1\n```", FIXED_LOAD)
    r = f.propose(repo(), "m.py", line=6, instruction="close the file")
    assert r["ok"] and r["proposal"]["attempts"][0].startswith("it is not valid Python")
    assert "previous attempt was rejected" in f.llm.prompts[1]


def test_gives_up_after_retry():
    f = fixer("no code here", "```\n```")
    r = f.propose(repo(), "m.py", line=6, instruction="x")
    assert not r["ok"] and "Could not produce a safe fix" in r["error"] and len(r["attempts"]) == 2


def test_unchanged_code_is_rejected():
    same = "```python\n    def load(self, path):\n        data = open(path).read()\n        return data\n```"
    r = fixer(same, same).propose(repo(), "m.py", line=6, instruction="x")
    assert not r["ok"] and "unchanged" in r["error"]


def test_new_analyzer_problems_are_rejected():
    pytest.importorskip("ruff")
    bad = "```python\ndef load(self, path):\n    return missing_thing + path\n```"
    r = fixer(bad, bad).propose(repo(), "m.py", line=6, instruction="x")
    assert not r["ok"] and "F821" in r["error"]


def test_finding_resolution_is_reported():
    pytest.importorskip("ruff")
    finding = {"tool": "ruff", "rule": "F821", "file": "m.py", "line": 11, "message": "Undefined name"}
    r = fixer("```python\ndef unused():\n    return None\n```").propose(repo(), "", finding=finding)
    assert r["ok"], r
    assert r["proposal"]["checks"]["finding_resolved"] is True and "F821" in r["proposal"]["task"]


@pytest.mark.parametrize("kwargs,error", [
    ({"path": "nope.py", "instruction": "x"}, "not in the analyzed repository"),
    ({"path": "m.py", "line": 99, "instruction": "x"}, "outside m.py"),
    ({"path": "m.py", "line": 3}, "Say what to fix"),
])
def test_bad_requests(kwargs, error):
    r = fixer().propose(repo(), **kwargs)
    assert not r["ok"] and error in r["error"]


def test_big_file_needs_a_line():
    big = {"big.py": "x = 1\n" * 400}
    r = fixer().propose(repo(big), "big.py", instruction="x")
    assert not r["ok"] and "give a line number" in r["error"]


def test_model_failure_is_reported():
    r = fixer(ConnectionError("ollama down"), ConnectionError("ollama down")).propose(repo(), "m.py", 6, "x")
    assert not r["ok"] and "model call failed" in r["error"]


def test_oversize_rewrite_rejected():
    huge = "```python\ndef load(self, path):\n" + "    x = 1\n" * 120 + "    return x\n```"
    r = fixer(huge, huge).propose(repo(), "m.py", line=6, instruction="x")
    assert not r["ok"] and "focused fix" in r["error"]


def test_non_python_file_skips_python_checks():
    files = {"a.js": "function f() {\n  return 1\n}\n"}
    r = fixer("```js\nfunction f() {\n  return 2;\n}\n```").propose(repo(files), "a.js", line=2, instruction="x")
    assert r["ok"] and r["proposal"]["checks"]["syntax"].startswith("not checked")


def test_helpers():
    assert extract_code("text\n```py\na\n```\nmore\n```\nbb\ncc\n```") == "bb\ncc"
    assert extract_code("plain = 1") == "plain = 1" and extract_code("") is None
    assert reindent(["def f():", "    pass"], ["    def f():", "        pass"]) == ["    def f():", "        pass"]
    assert splice("a\r\nb\r\nc\r\n", 2, 2, ["B", "B2"]) == "a\r\nB\r\nB2\r\nc\r\n"   # CRLF kept
    assert splice("a\nb", 2, 2, ["x"]) == "a\nx"                                      # no trailing newline kept


def test_invented_helper_call_is_rejected():
    bad = "```python\ndef load(self, path):\n    return self._read_all(path)\n```"
    r = fixer(bad, bad).propose(repo(), "m.py", line=6, instruction="simplify")
    assert not r["ok"] and "_read_all" in r["error"]
    ok = ("```python\ndef load(self, path):\n    return self._read_all(path)\n\n"
          "def _read_all(self, path):\n    with open(path) as fh:\n        return fh.read()\n```")
    assert fixer(ok).propose(repo(), "m.py", line=6, instruction="simplify")["ok"]


def test_unresolved_finding_is_retried_then_rejected():
    pytest.importorskip("ruff")
    finding = {"tool": "ruff", "rule": "F821", "file": "m.py", "line": 11, "message": "Undefined name"}
    still = "```python\ndef unused():\n    # TODO: fix this\n    return undefined_name\n```"
    f = fixer(still, still)
    r = f.propose(repo(), "", finding=finding)
    assert not r["ok"] and "still reports the same finding" in r["error"] and len(f.llm.prompts) == 2


def test_echoed_context_is_dropped():
    assert strip_echoed_context(["a", "b", "NEW", "c"], ["x", "a", "b"], ["c", "d"]) == ["NEW"]
    assert strip_echoed_context(["NEW"], ["a"], ["b"]) == ["NEW"]
    assert strip_echoed_context(["", "NEW"], ["x", ""], []) == ["", "NEW"]   # blank lines alone don't count
    # end to end: the model repeats the line before the method and the code after it
    echo = ("```python\nclass Store:\n    def load(self, path):\n        with open(path) as fh:\n"
            "            return fh.read()\n\n\ndef unused():\n```")
    r = fixer(echo).propose(repo(), "m.py", line=6, instruction="close the file")
    assert r["ok"], r
    assert r["proposal"]["new_content"].count("class Store:") == 1 and r["proposal"]["new_content"].count("def unused") == 1


def test_library_method_calls_are_not_flagged():
    # .readlines() / .splitlines() appear nowhere in the repo but are real library methods
    ok = "```python\ndef load(self, path):\n    with open(path) as fh:\n        return fh.readlines()\n```"
    assert fixer(ok).propose(repo(), "m.py", line=6, instruction="return lines")["ok"]
    bad = "```python\ndef load(self, path):\n    return self.read_everything(path)\n```"
    r = fixer(bad, bad).propose(repo(), "m.py", line=6, instruction="x")
    assert not r["ok"] and "read_everything" in r["error"]


def test_already_broken_file_can_still_be_fixed():
    files = {"b.py": "def ok():\n    return 1\n\n\ndef broken(:\n    pass\n"}
    r = fixer("```python\ndef ok():\n    return 2\n```").propose(repo(files), "b.py", line=2, instruction="return 2")
    assert r["ok"] and r["proposal"]["checks"]["syntax"].startswith("not checked")


def test_huge_finding_message_is_capped():
    finding = {"tool": "ruff", "rule": "X" * 500, "file": "m.py", "line": 6, "message": "m" * 100000}
    f = fixer(FIXED_LOAD)
    f.propose(repo(), "", finding=finding)
    assert len(f.llm.prompts[0]) < 5000
