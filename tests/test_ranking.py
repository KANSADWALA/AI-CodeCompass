from core.graph_workflow import filter_files
from core.ranking import file_score, folder_overview, more, ranked_files, top, top_dependencies


def fn(name):
    return {"name": name}


PARSED = {
    "pkg/core.py": {"functions": [fn("a"), fn("b")], "classes": [{"name": "C", "methods": [fn("m1"), fn("m2")]}],
                    "imports": [{"module": "os.path"}, {"module": "requests"}]},
    "pkg/util.py": {"functions": [fn("u")], "classes": [], "imports": [{"module": "os"}]},
    "main.py": {"functions": [fn("main")], "classes": [], "imports": [{"module": "requests"}]},
    "tests/test_core.py": {"functions": [fn(f"test_{i}") for i in range(20)], "classes": [], "imports": []},
    "broken.py": {"error": "parse failed"},
}


def test_ranking_prefers_central_code():
    order = ranked_files(PARSED)
    assert order[0] == "main.py" and order.index("pkg/core.py") < order.index("pkg/util.py")
    assert order[-1] == "broken.py" and file_score("tests/test_core.py", PARSED["tests/test_core.py"]) < 6


def test_top_and_more():
    assert top([3, 1, 2], 2, key=lambda x: x) == ([3, 2], 1)
    assert top([1], 5) == ([1], 0) and more(0, "x") == "" and "4 more files" in more(4, "files")


def test_folder_overview_and_dependencies():
    text = folder_overview(list(PARSED))
    assert "- pkg/ (2 files)" in text and "- (root) (2 files)" in text
    assert set(top_dependencies(PARSED)[:2]) == {"os", "requests"}  # 2 files each


def test_no_file_limit_by_default():
    files = {f"f{i}.py": "x = 1" for i in range(1500)}
    assert len(filter_files(files, None, True, None)) == 1500
    assert len(filter_files(files, None, True, 10)) == 10


def test_big_repo_prompts_stay_bounded():
    from agents.doc_generator import DocumentationGenerator
    from agents.summary_agent import SummaryAgent
    parsed = {f"m{i // 50}/f{i}.py": {"functions": [fn(f"f{i}_{j}") for j in range(i % 7)], "classes": [],
                                      "imports": [], "lines": 10, "language": "python"} for i in range(3000)}
    files = {p: "x" for p in parsed}
    prompts = []

    class LLM:
        def invoke(self, prompt):
            prompts.append(prompt)
            return "ok"

    for agent, call in ((SummaryAgent(), "generate_summary"), (DocumentationGenerator(), "generate_documentation")):
        agent.llm = LLM()
        getattr(agent, call)(files, parsed)
    assert prompts and all(len(p) < 12000 for p in prompts)
    assert any("more files not shown" in p for p in prompts) and any("Folders:" in p for p in prompts)


def test_analyzer_timeout_scales(monkeypatch):
    import core.static_analysis as sa
    seen = []
    monkeypatch.setattr(sa, "_installed", lambda m: True)
    for name in sa.ANALYZERS:
        monkeypatch.setitem(sa.ANALYZERS, name, lambda root, timeout: seen.append(timeout) or [])
    monkeypatch.setattr(sa, "write_python_files", lambda files, root: [])
    sa.run_static_analysis({f"f{i}.py": "" for i in range(1000)})
    assert set(seen) == {600}   # 120s base x (1000 / 200)
    seen.clear()
    sa.run_static_analysis({"a.py": ""})
    assert set(seen) == {120}
