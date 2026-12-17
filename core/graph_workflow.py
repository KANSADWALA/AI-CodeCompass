import logging
import time
from typing import Any, Dict, List, Literal, Mapping, Optional

from langgraph.graph import END, StateGraph
from pydantic import BaseModel

from core.file_store import FileStore
from core.repo_tools import RepoIndex
from core.verifier import AnswerVerifier

logger = logging.getLogger(__name__)

PARSE_BATCH = 500   # files parsed per batch for disk-backed repos

TaskType = Literal["summary", "qa", "docs", "refactor", "auto"]  # auto: planner picks the steps


class CodeCompassState(BaseModel):
    """State flowing through the analysis workflow"""
    repo_url: Optional[str] = None
    repo_path: Optional[str] = None
    user_query: Optional[str] = None
    task_type: TaskType = "summary"

    # Filters
    max_files: Optional[int] = None  # None = every file; a number caps it (for quick looks at huge repos)
    include_tests: bool = True
    file_extensions: Optional[List[str]] = None

    # Data (code_files / parsed_code may be passed in to skip fetching / parsing). Usually a FileStore
    # (on disk, read on demand), typed Any so pydantic keeps it as is instead of copying it into a dict
    code_files: Any = {}
    parsed_code: Any = {}
    skipped_large_files: List[Dict[str, Any]] = []

    # Results
    summary: Optional[str] = None
    documentation: Optional[str] = None
    qa_response: Optional[str] = None
    qa_sources: List[Dict[str, Any]] = []
    qa_steps: List[Dict[str, Any]] = []
    qa_verification: Dict[str, Any] = {}
    refactor_suggestions: Optional[str] = None
    refactor_findings: List[Dict[str, Any]] = []
    analyzer_status: Dict[str, Any] = {}
    plan: Dict[str, Any] = {}                 # auto: {"steps", "source", "note"?}
    step_results: List[Dict[str, Any]] = []   # auto: one entry per executed step
    final_answer: Optional[str] = None        # auto: combined answer
    messages: List[str] = []


def is_test_path(path: str) -> bool:
    """tests/foo.py, test_foo.py, foo_test.go, foo.test.js, foo.spec.ts ..."""
    parts = path.replace("\\", "/").lower().split("/")
    if any(p in ("test", "tests", "__tests__", "spec") for p in parts[:-1]):
        return True
    stem = parts[-1].split(".")[0]
    return (stem.startswith("test_") or stem.endswith("_test")
            or ".test." in parts[-1] or ".spec." in parts[-1])


def filter_files(code_files: Mapping[str, str], file_extensions: Optional[List[str]],
                 include_tests: bool, max_files: Optional[int]) -> Mapping[str, str]:
    """Apply the extension / test / max_files filters by path only (no file is read). Idempotent.

    A FileStore comes back as a view of itself; a dict as a new dict."""
    exts = tuple(e.lower() if e.startswith(".") else "." + e.lower() for e in file_extensions or [])
    kept = [path for path in sorted(code_files)
            if (not exts or path.lower().endswith(exts)) and (include_tests or not is_test_path(path))]
    kept = kept[:max_files] if max_files else kept
    if isinstance(code_files, FileStore):
        return code_files.view(kept)
    return {path: code_files[path] for path in kept}


class CodeCompassWorkflow:
    def __init__(self, agents_dict: Dict[str, Any]):
        self.agents = agents_dict
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(CodeCompassState)
        workflow.add_node("fetch_code", self._fetch_code_node)
        workflow.add_node("parse_code", self._parse_code_node)
        workflow.add_node("summary", self._generate_summary_node)
        workflow.add_node("qa", self._answer_question_node)
        workflow.add_node("docs", self._generate_docs_node)
        workflow.add_node("refactor", self._suggest_refactors_node)
        workflow.add_node("auto", self._plan_and_execute_node)

        workflow.set_entry_point("fetch_code")
        workflow.add_edge("fetch_code", "parse_code")
        workflow.add_conditional_edges("parse_code", lambda s: s.task_type,
                                       {t: t for t in ("summary", "qa", "docs", "refactor", "auto")})
        for task in ("summary", "qa", "docs", "refactor", "auto"):
            workflow.add_edge(task, END)
        return workflow.compile()

    def _fetch_code_node(self, state: CodeCompassState) -> dict:
        messages = list(state.messages)
        skipped = list(state.skipped_large_files)
        if state.code_files:
            raw_files = state.code_files
            messages.append(f"Received {len(raw_files)} files")
        elif state.repo_url:
            raw_files, skipped = self.agents["code_fetcher"].fetch_from_url(state.repo_url)
        elif state.repo_path:
            raw_files, skipped = self.agents["code_fetcher"].fetch_from_path(state.repo_path)
        else:
            raise ValueError("No repository URL, path or files provided")

        files = filter_files(raw_files, state.file_extensions, state.include_tests, state.max_files)
        if not files:
            raise ValueError("No supported source files found after filtering")
        messages.append(f"Using {len(files)} of {len(raw_files)} files"
                        + (f" (max_files={state.max_files})" if state.max_files and len(files) == state.max_files
                           < len(raw_files) else ""))
        return {"code_files": files, "skipped_large_files": skipped, "messages": messages}

    def _parse_code_node(self, state: CodeCompassState) -> dict:
        files = state.code_files
        if isinstance(files, FileStore):
            # Parse what isn't parsed yet, a batch at a time, and keep the results on disk with the files
            todo = files.parsed.missing()
            for i in range(0, len(todo), PARSE_BATCH):
                batch = todo[i:i + PARSE_BATCH]
                files.set_parsed(self.agents["parser"].parse_files({p: files[p] for p in batch}))
            return {"parsed_code": files.parsed, "messages": state.messages + [f"Parsed {len(todo)} files"]}
        # Only parse files we don't already have results for
        parsed = {k: v for k, v in state.parsed_code.items() if k in state.code_files}
        missing = {k: v for k, v in state.code_files.items() if k not in parsed}
        if missing:
            parsed.update(self.agents["parser"].parse_files(missing))
        return {"parsed_code": parsed, "messages": state.messages + [f"Parsed {len(missing)} files"]}

    def _generate_summary_node(self, state: CodeCompassState) -> dict:
        summary = self.agents["summary"].generate_summary(state.code_files, state.parsed_code)
        return {"summary": summary, "messages": state.messages + ["Summary generated"]}

    def _answer_question_node(self, state: CodeCompassState, extra_context: Optional[str] = None) -> dict:
        if not state.user_query:
            return {"qa_response": "Please enter a question.", "messages": state.messages}
        result = self.agents["qa"].answer_question(state.user_query, self.repo_index(state), extra_context)
        tools_used = sorted({step["tool"] for step in result["steps"]})
        check = result.get("verification", {})
        return {"qa_response": result["answer"], "qa_sources": result["sources"], "qa_steps": result["steps"],
                "qa_verification": check,
                "messages": state.messages + [f"Question answered ({result['mode']}, {len(result['steps'])} tool "
                                              f"calls{': ' + ', '.join(tools_used) if tools_used else ''}; "
                                              f"self-check {check.get('status', 'skipped')})"]}

    def repo_index(self, state: CodeCompassState) -> RepoIndex:
        return RepoIndex(state.code_files, state.parsed_code, vector_store=self.agents["vector_store"],
                         chunker=self.agents["embedding_processor"],
                         detect_language=self.agents["parser"].detect_language)

    def _generate_docs_node(self, state: CodeCompassState) -> dict:
        docs = self.agents["doc_generator"].generate_documentation(state.code_files, state.parsed_code)
        return {"documentation": docs, "messages": state.messages + ["Documentation generated"]}

    def _suggest_refactors_node(self, state: CodeCompassState) -> dict:
        result = self.agents["refactor"].analyze_code(state.code_files, state.parsed_code)
        ran = [name for name, info in result["tools"].items() if info["status"] == "ok"]
        return {"refactor_suggestions": result["report"], "refactor_findings": result["findings"],
                "analyzer_status": result["tools"],
                "messages": state.messages + [f"Refactor report generated from {len(result['findings'])} analyzer "
                                              f"findings ({', '.join(ran) or 'no analyzers ran'})"]}

    def _plan_and_execute_node(self, state: CodeCompassState) -> dict:
        """Supervisor: plan the steps, run each sub-agent in order, then merge the results."""
        request = (state.user_query or "").strip()
        plan = self.agents["planner"].plan(request, list(state.code_files))
        messages = state.messages + [f"Plan ({plan['source']}): " + " -> ".join(s["task"] for s in plan["steps"])]
        state = state.model_copy(update={"messages": messages, "plan": plan})
        runners = {"summary": (self._generate_summary_node, "summary"),
                   "docs": (self._generate_docs_node, "documentation"),
                   "refactor": (self._suggest_refactors_node, "refactor_suggestions")}
        results, sources, tool_steps = [], [], []
        for step in plan["steps"]:
            started = time.time()
            try:
                if step["task"] == "qa":
                    update = self._answer_question_node(state.model_copy(update={"user_query": step["question"]}),
                                                        extra_context=_context_from(results))
                    output = update.get("qa_response") or ""
                else:
                    node, field = runners[step["task"]]
                    update = node(state)
                    output = update.get(field) or ""
                failed = not output.strip() or output.lstrip().startswith(("Error", "⚠️"))
                status = "error" if failed else "ok"
            except Exception as e:  # noqa: BLE001 - one failing step must not lose the others' results
                logger.exception(f"Plan step {step['task']} failed")
                update, output, status = {"messages": state.messages + [f"{step['task']} failed: {e}"]}, \
                    f"This step failed: {e}", "error"
            state = state.model_copy(update=update)  # keep the step's sources / findings for the response
            if step["task"] == "qa":  # several qa steps: keep every step's sources and tool calls
                sources += [s for s in update.get("qa_sources", []) if s not in sources]
                tool_steps += update.get("qa_steps", [])
            results.append({**step, "output": output, "status": status, "seconds": round(time.time() - started, 1),
                            **({"verification": update.get("qa_verification", {})} if step["task"] == "qa" else {})})

        verifier = AnswerVerifier(self.repo_index(state))
        final = self.agents["planner"].synthesize(request, results, check=lambda t: verifier.verify(t)["errors"])
        ok = sum(r["status"] == "ok" for r in results)
        return {**state.model_dump(include={"qa_verification", "refactor_findings", "analyzer_status", "summary",
                                            "documentation", "refactor_suggestions", "qa_response"}),
                "qa_sources": sources, "qa_steps": tool_steps,
                "plan": plan, "step_results": results, "final_answer": final,
                "messages": state.messages + [f"Ran {len(results)} planned steps ({ok} succeeded)"]}

    def run(self, initial_state: CodeCompassState) -> CodeCompassState:
        result = self.graph.invoke(initial_state)
        return CodeCompassState(**result) if isinstance(result, dict) else result


def _context_from(results: List[Dict[str, Any]]) -> Optional[str]:
    """Short notes from earlier plan steps, so a later question can build on them."""
    notes = [f"[{r['task']} step]\n{r['output'][:1500]}" for r in results if r["status"] == "ok"]
    return "Results from earlier analysis steps (verify against the code before relying on them):\n\n" + \
        "\n\n".join(notes) if notes else None
