"""Supervisor for free-text requests: plan which agents to run, then merge their results.

"Explain this repo and tell me what to fix first" becomes [summary, refactor, qa(...)] instead of the user
picking one task from a dropdown. The plan is validated, so a bad LLM reply can't run unknown steps, and a
keyword fallback still produces a sensible plan when the LLM returns no usable JSON.
"""
import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional

from core.llm import make_llm

logger = logging.getLogger(__name__)

TASKS = {
    "summary": "overview of the whole codebase: purpose, architecture, main components",
    "docs": "generate documentation for the codebase's modules, classes and functions",
    "refactor": "run static analyzers (ruff, radon, bandit, vulture) and rank bugs, security issues and refactors",
    "qa": "answer one specific question about the code by searching and reading it; needs a 'question'",
}
MAX_PLAN_STEPS = 4
MAX_REQUEST_CHARS = 2000
KEYWORDS = [  # fallback plan when the LLM gives no usable JSON; checked in order
    ("summary", r"\b(overview|summar|explain (the|this) (repo|project|codebase)|what (does|is) (this|the) "
                r"(repo|project|codebase)|architecture)"),
    ("docs", r"\b(document|docs|docstring|readme)"),
    ("refactor", r"\b(refactor|bug|issue|smell|secur|vulnerab|lint|complex|dead code|unused|improve|fix|clean)"),
]

PLAN_PROMPT = """You plan work for a code analysis assistant. Choose the steps needed to fully answer the
user's request, using only these tools:

{tools}

Rules:
- Use as few steps as possible (1 to {max_steps}); never repeat a tool except "qa" with different questions.
- Use "qa" for anything specific (a function, a flow, a file, "how does X work", "where is Y").
- Order steps so earlier results help later ones.
- Reply with JSON only, no prose: {{"steps": [{{"task": "<tool>", "question": "<only for qa>"}}]}}

The repository has {n_files} files, for example:
{files}

User request: {request}
JSON:"""

SYNTH_PROMPT = """You are a senior engineer reporting back to the user. Their request was:
{request}

These are the results of the steps that were run:
{results}

Write a short opening (at most 8 sentences) that directly answers the request, drawing only on the results
above. Keep file names, function names and file:line references exactly as they appear in the results; do not
introduce new ones. If a step failed, say what is missing. Do not repeat the results in full; they are shown
to the user below your text."""


class PlannerAgent:
    def __init__(self, model_name: Optional[str] = None):
        self.llm = make_llm(model_name)

    # ---------- planning ----------

    def plan(self, request: str, file_paths: List[str]) -> Dict[str, Any]:
        """Returns {"steps": [{"task", "question"?}], "source": "llm" | "fallback", "note"?}."""
        request = (request or "").strip()[:MAX_REQUEST_CHARS]
        if not request:
            return {"steps": [{"task": "summary"}], "source": "fallback", "note": "empty request"}
        prompt = PLAN_PROMPT.format(
            tools="\n".join(f'- "{t}": {d}' for t, d in TASKS.items()), max_steps=MAX_PLAN_STEPS,
            n_files=len(file_paths), files="\n".join(f"- {p}" for p in sorted(file_paths)[:25]), request=request)
        try:
            steps = validate_plan(parse_json(self.llm.invoke(prompt)), request)
            if steps:
                # Small models under-plan ("explain it and what to fix" -> summary only): add tasks the
                # request clearly names that the LLM left out
                missing = [s for s in keyword_plan(request) if s["task"] != "qa" and s not in steps]
                steps = validate_plan(steps + missing, request)
                return {"steps": steps, "source": "llm+keywords" if missing else "llm"}
            note = "LLM plan had no valid steps"
        except Exception as e:  # noqa: BLE001 - any LLM/JSON failure falls back to keywords
            note = f"LLM planning failed: {e}"
        logger.warning(f"{note}; using keyword plan")
        return {"steps": keyword_plan(request), "source": "fallback", "note": note}

    # ---------- synthesis ----------

    def synthesize(self, request: str, results: List[Dict[str, Any]],
                   check: Optional[Callable[[str], List[str]]] = None) -> str:
        """One combined answer: a short LLM-written opening plus every step's full output.

        check(text) returns reference errors; an opening that cites things that don't exist is dropped,
        so the combined answer never adds claims the step results didn't make."""
        sections = "\n\n".join(f"## {_title(r)}\n\n{r['output']}" for r in results)
        if len(results) == 1:
            return results[0]["output"]
        digest = "\n\n".join(f"### {_title(r)} ({r['status']})\n{r['output'][:2500]}" for r in results)
        try:
            opening = (self.llm.invoke(SYNTH_PROMPT.format(request=request, results=digest)) or "").strip()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Synthesis failed: {e}")
            opening = ""
        errors = check(opening) if opening and check else []
        if errors:
            logger.warning(f"Dropping synthesized opening with bad references: {errors}")
            opening = ""
        return f"{opening}\n\n---\n\n{sections}" if opening else sections


def parse_json(text: str) -> Any:
    """First JSON object or array in an LLM reply; tolerates ```json fences and surrounding prose."""
    text = (text or "").strip()
    for candidate in [text, *re.findall(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)]:
        try:
            return json.loads(candidate)
        except ValueError:
            pass
    start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
    if start < 0:
        raise ValueError("no JSON in reply")
    return json.JSONDecoder().raw_decode(text[start:])[0]


def validate_plan(data: Any, request: str) -> List[Dict[str, str]]:
    """Keep only known tasks, drop duplicates, give qa a question, cap the length."""
    raw = data.get("steps", data) if isinstance(data, dict) else data
    if isinstance(raw, (str, dict)):  # {"steps": "summary"} or one bare step object
        raw = [raw]
    if not isinstance(raw, list):
        raw = []
    steps, seen = [], set()
    for item in raw:
        if isinstance(item, str):
            item = {"task": item}
        if not isinstance(item, dict):
            continue
        task = str(item.get("task", "")).strip().lower()
        task = {"documentation": "docs", "doc": "docs", "question": "qa", "refactoring": "refactor"}.get(task, task)
        if task not in TASKS:
            continue
        step = {"task": task}
        if task == "qa":
            question = str(item.get("question") or "").strip() or request
            step["question"] = question[:1000]
            key = ("qa", question.lower())
        else:
            key = (task,)
        if key not in seen:
            seen.add(key)
            steps.append(step)
    return steps[:MAX_PLAN_STEPS]


def keyword_plan(request: str) -> List[Dict[str, str]]:
    text = request.lower()
    steps = [{"task": task} for task, pattern in KEYWORDS if re.search(pattern, text)]
    # Specific questions ("how does X work", "where is Y") need the code-reading agent
    if not steps or re.search(r"\b(how|where|why|which|who)\b", text):
        steps.append({"task": "qa", "question": request})
    return validate_plan(steps, request)


def _title(result: Dict[str, Any]) -> str:
    names = {"summary": "Summary", "docs": "Documentation", "refactor": "Refactoring report"}
    return f"Q&A: {result['question']}" if result["task"] == "qa" else names[result["task"]]
