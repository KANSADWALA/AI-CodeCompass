import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agents.parser_agent import ParserAgent
from agents.qa_agent import QAAgent
from core.repo_tools import RepoIndex
from core.verifier import AnswerVerifier, feedback_message

FILES = {
    "api/main.py": "from core.util import helper\n\n\ndef start():\n    return helper(1)\n",
    "core/util.py": "def helper(x):\n    return x + 1\n\n\nclass Store:\n    def save(self, item):\n        return item\n",
    "web/main.py": "print('other main')\n",
}


@pytest.fixture
def repo():
    return RepoIndex(FILES, ParserAgent().parse_files(FILES))


def check(repo, answer, seen=()):
    return AnswerVerifier(repo).verify(answer, seen)


def test_valid_answer_passes(repo):
    r = check(repo, "`helper` in `core/util.py:1-2` adds one; `Store.save()` returns the item "
                    "and `start` calls it (api/main.py:4).")
    assert r["ok"] and r["errors"] == [] and r["checked"] == 3


def test_missing_file_is_an_error_with_suggestion(repo):
    r = check(repo, "See `core/utils.py:1`.")
    assert not r["ok"] and "does not exist" in r["errors"][0] and "`core/util.py`" in r["errors"][0]


def test_line_past_end_of_file(repo):
    r = check(repo, "It happens at core/util.py:40.")
    assert r["errors"] == ["`core/util.py:40` is not a valid location: core/util.py has 7 lines."]
    assert not check(repo, "core/util.py:5-2")["ok"]   # reversed range


def test_invented_symbol(repo):
    r = check(repo, "The `parse_everything()` function does it.")
    assert r["errors"] == ["`parse_everything()` does not appear anywhere in the repository."]


def test_invented_symbol_suggests_real_one(repo):
    r = check(repo, "`helpers()` does it.")
    assert r["errors"] == ["`helpers()` does not appear anywhere in the repository. Did you mean `helper`?"]


def test_proposed_code_only_warns(repo):
    answer = "You could add `split_helper`:\n```python\ndef split_helper(x):\n    return x\n```"
    r = check(repo, answer)
    assert r["ok"] and any("split_helper" in w for w in r["warnings"])


def test_plain_words_and_tech_names_are_ignored(repo):
    r = check(repo, "It uses `True`, `summary` and `x`; built with Node.js and a README.md like file.")
    assert r["ok"] and r["checked"] == 0


def test_ambiguous_bare_file_name_is_not_an_error(repo):
    assert check(repo, "Look at `main.py`.")["ok"]          # two main.py files exist
    assert check(repo, "Look at `util.py`.")["ok"]          # unique suffix resolves


def test_unseen_citation_is_a_warning(repo):
    seen = [{"file_path": "core/util.py", "start_line": 1, "end_line": 2}]
    r = check(repo, "core/util.py:2 and core/util.py:7", seen)
    assert r["ok"] and len(r["warnings"]) == 1 and "core/util.py:7" in r["warnings"][0]


def test_invented_code_block_warns(repo):
    block = "```python\nresult = compute_everything(data)\nwrite_to_database(result)\nnotify_all_users(result)\n```"
    r = check(repo, f"`helper` is used here:\n{block}")
    assert any("does not match the repository" in w for w in r["warnings"])
    real = "```python\ndef helper(x):\n    return x + 1\nfrom core.util import helper\n```"
    assert not check(repo, real)["warnings"]


def test_feedback_lists_errors(repo):
    msg = feedback_message(check(repo, "See `core/utils.py`."))
    assert "core/utils.py" in msg and "Use the tools" in msg


# ---------------- revise loop ----------------

class ScriptedChat:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        return self.replies.pop(0) if self.replies else AIMessage(content="")


def agent(replies, max_revisions=1):
    a = QAAgent(max_steps=4, max_revisions=max_revisions)
    a.chat = ScriptedChat(replies)
    return a


def test_bad_answer_is_revised(repo):
    a = agent([AIMessage(content="It is in `core/utils.py`."),
               AIMessage(content="", tool_calls=[{"name": "list_files", "args": {"pattern": "util"},
                                                  "id": "c1", "type": "tool_call"}]),
               AIMessage(content="It is in `core/util.py:1`.")])
    r = a.answer_question("where is helper?", repo)
    assert r["answer"] == "It is in `core/util.py:1`."
    assert r["verification"]["status"] == "revised" and r["verification"]["revisions"] == 1
    feedback = [m for m in a.chat.calls[1] if isinstance(m, HumanMessage)][-1].content
    assert "core/utils.py" in feedback and "Did you mean" in feedback


def test_still_wrong_after_revisions_is_reported(repo):
    a = agent([AIMessage(content="See `core/utils.py`."), AIMessage(content="See `core/nope.py`.")])
    r = a.answer_question("q", repo)
    assert r["verification"]["status"] == "failed" and r["verification"]["errors"]
    assert len(a.chat.calls) == 2  # one revision, then stop


def test_worse_revision_keeps_better_answer(repo):
    a = agent([AIMessage(content="`helper` is in `core/utils.py`."),
               AIMessage(content="`foo_bar` in `x/y.py` and `z/w.py`.")])
    r = a.answer_question("q", repo)
    assert r["answer"] == "`helper` is in `core/utils.py`."
    assert r["verification"]["status"] == "failed" and r["verification"]["attempts"] == 2


def test_empty_revision_keeps_first_answer(repo):
    a = agent([AIMessage(content="See `core/utils.py`.")])  # revision returns empty content
    r = a.answer_question("q", repo)
    assert r["answer"] == "See `core/utils.py`." and r["mode"] == "agent"


def test_revisions_disabled(repo):
    a = agent([AIMessage(content="See `core/utils.py`.")], max_revisions=0)
    r = a.answer_question("q", repo)
    assert r["verification"]["status"] == "failed" and len(a.chat.calls) == 1


def test_good_answer_is_not_revised(repo):
    a = agent([AIMessage(content="`helper` adds one.")])
    r = a.answer_question("q", repo)
    assert r["verification"]["status"] == "passed" and len(a.chat.calls) == 1

