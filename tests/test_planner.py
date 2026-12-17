import pytest

from agents.planner_agent import PlannerAgent, keyword_plan, parse_json, validate_plan


class Replies:
    def __init__(self, *replies):
        self.replies = list(replies)

    def invoke(self, prompt):
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def planner(*replies):
    p = PlannerAgent()
    p.llm = Replies(*replies)
    return p


@pytest.mark.parametrize("text", ['{"steps": [{"task": "qa"}]}', 'Sure!\n```json\n{"steps": [{"task": "qa"}]}\n```',
                                  'Plan: {"steps": [{"task": "qa"}]} done', '[{"task": "qa"}]'])
def test_parse_json_variants(text):
    data = parse_json(text)
    assert (data["steps"] if isinstance(data, dict) else data) == [{"task": "qa"}]


def test_parse_json_rejects_prose():
    with pytest.raises(ValueError):
        parse_json("I would run the summary first.")


def test_validate_plan_cleans_up():
    steps = validate_plan({"steps": [
        {"task": "Summary"}, {"task": "summary"}, {"task": "rm -rf"}, "documentation", 42,
        {"task": "qa", "question": "Where is X?"}, {"task": "qa", "question": "where is x?"}, {"task": "qa"},
        {"task": "refactor"}]}, "original request")
    assert steps == [{"task": "summary"}, {"task": "docs"}, {"task": "qa", "question": "Where is X?"},
                     {"task": "qa", "question": "original request"}]   # capped at 4, dupes and junk dropped


@pytest.mark.parametrize("request_text,expected", [
    ("Explain this repo and tell me what to fix first", ["summary", "refactor"]),
    ("How does the parser handle Java?", ["qa"]),
    ("Write docs for this project", ["docs"]),
    ("any security issues?", ["refactor"]),
    ("hello", ["qa"]),
])
def test_keyword_plan(request_text, expected):
    assert [s["task"] for s in keyword_plan(request_text)] == expected


def test_llm_plan_gets_missing_named_tasks():
    r = planner('{"steps": [{"task": "summary"}]}').plan("Explain this repo and what to fix first", [])
    assert r["source"] == "llm+keywords" and [s["task"] for s in r["steps"]] == ["summary", "refactor"]


def test_llm_plan_used():
    r = planner('{"steps": [{"task": "refactor"}, {"task": "qa", "question": "Where is auth?"}]}').plan("x", [])
    assert r["source"] == "llm" and r["steps"][1] == {"task": "qa", "question": "Where is auth?"}


@pytest.mark.parametrize("reply", ['{"steps": [{"task": "deploy"}]}', "no idea", ConnectionError("ollama down")])
def test_bad_llm_plan_falls_back(reply):
    r = planner(reply).plan("find bugs please", [])
    assert r["source"] == "fallback" and r["steps"] == [{"task": "refactor"}] and r["note"]


def test_empty_request_plans_summary():
    assert planner().plan("  ", [])["steps"] == [{"task": "summary"}]


RESULTS = [{"task": "summary", "output": "S text", "status": "ok"},
           {"task": "qa", "question": "Q?", "output": "A text", "status": "ok"}]


def test_synthesize_combines():
    out = planner("Short answer.").synthesize("req", RESULTS)
    assert out.startswith("Short answer.") and "## Summary\n\nS text" in out and "## Q&A: Q?\n\nA text" in out


def test_synthesize_drops_opening_with_bad_references():
    out = planner("See `made_up_fn`.").synthesize("req", RESULTS, check=lambda t: ["bad"] if "made_up" in t else [])
    assert out.startswith("## Summary")


def test_synthesize_survives_llm_failure_and_single_step():
    assert planner(RuntimeError("x")).synthesize("req", RESULTS).startswith("## Summary")
    assert planner().synthesize("req", RESULTS[:1]) == "S text"   # one step: no LLM call, no header


@pytest.mark.parametrize("data", [{"steps": "summary"}, {"task": "summary"}, {"steps": {"task": "summary"}}, "summary"])
def test_validate_plan_odd_shapes(data):
    assert validate_plan(data, "r") == [{"task": "summary"}]


@pytest.mark.parametrize("data", [None, 5, {"steps": None}, {"steps": [None, []]}])
def test_validate_plan_junk_is_empty(data):
    assert validate_plan(data, "r") == []


def test_huge_request_is_capped():
    p = planner('{"steps": [{"task": "qa"}]}')
    seen = []
    p.llm.invoke = lambda prompt: seen.append(prompt) or '{"steps": [{"task": "qa"}]}'
    r = p.plan("x" * 50000, [])
    assert len(seen[0]) < 5000 and len(r["steps"][0]["question"]) == 1000
