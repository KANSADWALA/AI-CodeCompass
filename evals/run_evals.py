"""Measure Q&A answer quality on a fixed set of questions about a repo.

    python evals/run_evals.py                          # this repo, default model
    python evals/run_evals.py --model qwen2.5-coder:7b --limit 3
    python evals/run_evals.py --repo D:/other/repo --cases my_cases.json

A case passes when the answer cites (or the agent read) one of `expect_files` and mentions every fact in
`expect_facts` (each fact is a list of accepted spellings, matched case-insensitively). Results also record the
self-check status, tool calls and time, and are saved to evals/results/ for comparing models or prompt changes.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def score(case: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    answer = (result.get("answer") or "").lower()
    read = {s.get("file_path") for s in result.get("sources", [])}
    expected = case.get("expect_files", [])
    file_hit = not expected or any(f in read or f.lower() in answer for f in expected)
    facts = case.get("expect_facts", [])
    found = [any(alt.lower() in answer for alt in fact) for fact in facts]
    recall = sum(found) / len(facts) if facts else 1.0
    return {"file_hit": file_hit, "fact_recall": round(recall, 2),
            "missing_facts": [fact[0] for fact, ok in zip(facts, found, strict=True) if not ok],
            "passed": file_hit and recall == 1.0}


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows) or 1
    ok = [r for r in rows if "error" not in r]
    return {"cases": len(rows), "passed": sum(r.get("passed", False) for r in rows),
            "pass_rate": round(sum(r.get("passed", False) for r in rows) / n, 2),
            "file_hit_rate": round(sum(r.get("file_hit", False) for r in rows) / n, 2),
            "avg_fact_recall": round(sum(r.get("fact_recall", 0) for r in rows) / n, 2),
            "self_check_passed": sum(r.get("verification") in ("passed", "revised") for r in ok),
            "errors": len(rows) - len(ok),
            "avg_seconds": round(sum(r.get("seconds", 0) for r in ok) / (len(ok) or 1), 1),
            "avg_tool_calls": round(sum(r.get("tool_calls", 0) for r in ok) / (len(ok) or 1), 1)}


def run(agent, repo, cases: List[Dict[str, Any]], log=print) -> Dict[str, Any]:
    rows = []
    for i, case in enumerate(cases, 1):
        started = time.time()
        try:
            result = agent.answer_question(case["question"], repo)
            row = {"id": case["id"], **score(case, result), "mode": result.get("mode"),
                   "verification": (result.get("verification") or {}).get("status"),
                   "tool_calls": len(result.get("steps", [])), "seconds": round(time.time() - started, 1),
                   "answer": result.get("answer", "")}
        except Exception as e:  # noqa: BLE001 - one broken case (e.g. Ollama hiccup) must not stop the run
            row = {"id": case["id"], "passed": False, "error": str(e)[:300], "seconds": round(time.time() - started, 1)}
        rows.append(row)
        mark = "PASS" if row.get("passed") else "FAIL"
        log(f"[{i}/{len(cases)}] {mark} {case['id']}  ({row['seconds']}s)"
            + (f"  missing: {row['missing_facts']}" if row.get("missing_facts") else "")
            + ("" if row.get("file_hit", True) else "  no expected file") + (f"  error: {row['error']}" if "error" in row else ""))
    return {"summary": summarize(rows), "results": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=str(ROOT), help="folder to ask about (default: this repo)")
    parser.add_argument("--cases", default=str(ROOT / "evals" / "qa_cases.json"))
    parser.add_argument("--model", help="Ollama model (default: OLLAMA_AGENT_MODEL / OLLAMA_MODEL)")
    parser.add_argument("--limit", type=int, help="only the first N cases")
    parser.add_argument("--out", default=str(ROOT / "evals" / "results"))
    args = parser.parse_args(argv)

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    if args.model:
        os.environ["OLLAMA_MODEL"] = os.environ["OLLAMA_AGENT_MODEL"] = args.model
    from agents.code_fetcher import CodeFetcherAgent
    from agents.parser_agent import ParserAgent
    from agents.qa_agent import QAAgent
    from core.embeddings import CodeEmbeddingProcessor
    from core.repo_tools import RepoIndex
    from core.vector_store import CodeVectorStore

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))[:args.limit]
    files, _ = CodeFetcherAgent().fetch_from_path(args.repo)
    parser_agent = ParserAgent()
    repo = RepoIndex(files, parser_agent.parse_files(files), CodeVectorStore(), CodeEmbeddingProcessor(),
                     parser_agent.detect_language)
    model = os.getenv("OLLAMA_AGENT_MODEL") or os.getenv("OLLAMA_MODEL", "llama3.1")
    print(f"Evaluating {len(cases)} cases on {len(files)} files with {model}")
    report = run(QAAgent(), repo, cases)
    report.update(model=model, repo=args.repo, cases_file=args.cases, timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"qa_{time.strftime('%Y%m%d_%H%M%S')}_{model.replace(':', '-').replace('/', '-')}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Saved {path}")
    return report


if __name__ == "__main__":
    main()
