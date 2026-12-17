import json
import logging
import os
import queue
import shutil
import tempfile
import time
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

load_dotenv()

from agents.code_fetcher import CodeFetcherAgent  # noqa: E402  (after load_dotenv so env vars apply)
from core.file_store import FileStore  # noqa: E402
from core.llm import model_status  # noqa: E402
from agents.doc_generator import DocumentationGenerator  # noqa: E402
from agents.fixer_agent import FixerAgent, sha  # noqa: E402
from agents.parser_agent import ParserAgent  # noqa: E402
from agents.qa_agent import QAAgent  # noqa: E402
from agents.refactor_agent import RefactorAgent  # noqa: E402
from agents.planner_agent import PlannerAgent  # noqa: E402
from agents.summary_agent import SummaryAgent  # noqa: E402
from core.embeddings import CodeEmbeddingProcessor  # noqa: E402
from core.memory import MemoryStore  # noqa: E402
from core.graph_workflow import CodeCompassState, CodeCompassWorkflow, TaskType  # noqa: E402
from core.vector_store import CodeVectorStore  # noqa: E402

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

VERSION = "2.1.0"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "2048"))
# Reading arbitrary server folders is only safe when the API runs on your own machine

agents: Dict[str, Any] = {}
workflow: Optional[CodeCompassWorkflow] = None
# ponytail: last analyzed repo, shared by all clients; follow-up /question calls use it. Per-session store if multi-user.
last_repo: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global workflow
    agents.update({
        "parser": ParserAgent(),
        "vector_store": CodeVectorStore(),  # embedding model loads lazily on first Q&A
        "embedding_processor": CodeEmbeddingProcessor(),
        "code_fetcher": CodeFetcherAgent(),
        "summary": SummaryAgent(),
        "qa": QAAgent(),
        "doc_generator": DocumentationGenerator(),
        "refactor": RefactorAgent(),
        "planner": PlannerAgent(),
        "fixer": FixerAgent(),
        "memory": MemoryStore(),
    })
    workflow = CodeCompassWorkflow(agents)
    stored = agents["memory"].load_repo()  # follow-up questions keep working after a restart
    if stored:
        last_repo.update(stored)
        logger.info(f"Restored last analyzed repo {stored['label'] or stored['repo_id']} from memory")
    logger.info(f"AI CodeCompass ready with agents: {list(agents)}")
    yield
    agents.clear()


app = FastAPI(
    title="AI CodeCompass API",
    version=VERSION,
    description="AI-powered code analysis and development assistant",
    lifespan=lifespan,
)


class AnalyzeRequest(BaseModel):
    repo_url: Optional[str] = Field(None, description="GitHub repository URL to analyze")
    repo_path: Optional[str] = Field(None, description="Local path (only if ALLOW_LOCAL_REPO_PATH=true)")
    task_type: TaskType = "summary"
    user_query: Optional[str] = Field(None, max_length=2000, description="Question for the qa task")
    max_files: Optional[int] = Field(None, ge=1, description="Optional cap on files to process (default: all)")
    include_tests: bool = True
    file_extensions: Optional[List[str]] = None
    # Results of a previous call, sent back to skip fetching and parsing
    code_files: Optional[Dict[str, str]] = None
    parsed_code: Optional[Dict[str, Any]] = None
    repo_id: Optional[str] = Field(None, max_length=64, description="Re-run on a remembered repo (from an "
                                                                    "earlier response) instead of fetching it")
    label: Optional[str] = Field(None, max_length=300, description="Name to remember the repo by (default: URL)")
    conversation_id: Optional[str] = Field(None, max_length=64, description="qa: continue this conversation")


class AnalyzeResponse(BaseModel):
    success: bool
    task_type: str
    result: str
    sources: List[Dict[str, Any]] = []
    steps: List[Dict[str, Any]] = []  # qa: the agent's tool calls, in order
    findings: List[Dict[str, Any]] = []  # refactor: static-analysis findings, most severe first
    verification: Dict[str, Any] = {}    # qa: self-check of the answer against the repo
    metadata: Dict[str, Any] = {}
    statistics: Optional[Dict[str, Any]] = None
    processing_time: float
    files_processed: int
    code_files: Optional[Dict[str, str]] = None
    parsed_code: Optional[Dict[str, Any]] = None


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    context: Optional[str] = Field(None, max_length=5000, description="Additional context for the question")
    conversation_id: Optional[str] = Field(None, max_length=64, description="Continue this conversation")
    repo_id: Optional[str] = Field(None, max_length=64, description="Ask about a remembered repo (see /repos)")


class QuestionResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]] = []
    steps: List[Dict[str, Any]] = []
    mode: str = "agent"
    verification: Dict[str, Any] = {}
    conversation_id: Optional[str] = None
    repo_id: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    version: str
    agents_loaded: List[str]
    parsers_available: List[str]
    models: Dict[str, Any] = {}   # configured models and whether Ollama has them


def last_repo_label(code_files: Dict[str, str]) -> Optional[str]:
    """Re-runs send files without a URL; keep the label of the repo they came from."""
    return last_repo.get("label") if last_repo.get("code_files") and set(code_files) <= set(last_repo["code_files"]) \
        else None


def _run_analysis(request: AnalyzeRequest, files: Optional[FileStore] = None) -> AnalyzeResponse:
    """`files`: an already-fetched store (zip upload); kept out of the request model, which would copy it."""
    start = time.time()
    try:
        if workflow is None:
            raise HTTPException(status_code=503, detail="Workflow not initialized")
        if request.repo_path and not request.code_files and os.getenv("ALLOW_LOCAL_REPO_PATH", "false").lower() != "true":
            raise ValueError("repo_path is disabled; set ALLOW_LOCAL_REPO_PATH=true to allow local folders")

        code_files, parsed_code = files or request.code_files or {}, request.parsed_code or {}
        if request.repo_id and not code_files:
            stored = dict(last_repo) if last_repo.get("repo_id") == request.repo_id else \
                agents["memory"].load_repo(request.repo_id)
            if not stored:
                raise ValueError(f"Repo {request.repo_id} is no longer remembered; analyze it again")
            code_files, parsed_code = stored["code_files"], stored["parsed_code"]
            request.label = request.label or stored.get("label")
        result = workflow.run(CodeCompassState(
            repo_url=None if code_files else request.repo_url,
            repo_path=None if code_files else request.repo_path,
            task_type=request.task_type,
            user_query=request.user_query,
            max_files=request.max_files,
            include_tests=request.include_tests,
            file_extensions=request.file_extensions,
            code_files=code_files,
            parsed_code=parsed_code,
        ))
        output = {
            "summary": result.summary,
            "qa": result.qa_response,
            "docs": result.documentation,
            "refactor": result.refactor_suggestions,
            "auto": result.final_answer,
        }[request.task_type] or "No result generated."
        memory = agents["memory"]
        label = request.label or request.repo_url or request.repo_path or last_repo_label(result.code_files)
        rid = memory.save_repo(result.code_files, result.parsed_code, label)
        with repo_lock:
            last_repo.clear()
            last_repo.update(code_files=result.code_files, parsed_code=result.parsed_code, repo_id=rid, label=label)
            proposals.clear()  # fixes proposed against the previous repo no longer apply
        on_disk = isinstance(result.code_files, FileStore)
        remembered = {"repo_id": rid}
        if result.refactor_findings or result.analyzer_status:
            remembered["trend"] = memory.findings_trend(label, rid, result.refactor_findings)
        memory.record_run(rid, request.task_type, result.refactor_findings if result.analyzer_status else None)
        if request.task_type in ("qa", "auto") and result.qa_response:  # auto counts when a Q&A step ran
            cid = memory.conversation(request.conversation_id, rid)
            memory.add_turn(cid, request.user_query or "", output, {"sources": result.qa_sources})
            remembered["conversation_id"] = cid

        return AnalyzeResponse(
            success=True,
            task_type=request.task_type,
            result=output,
            sources=result.qa_sources,
            steps=result.qa_steps,
            findings=result.refactor_findings,
            verification=result.qa_verification,
            metadata={
                "messages": result.messages,
                "skipped_large_files": result.skipped_large_files,
                "analyzers": result.analyzer_status,
                "memory": remembered,
                "plan": result.plan,
                "step_results": [{k: v for k, v in r.items() if k != "output"} for r in result.step_results],
                "repo_info": {"url": request.repo_url, "max_files": request.max_files,
                              "include_tests": request.include_tests},
                "repo_id": rid,
                # Lines per file (from the parser), so clients can show stats without the files themselves
                "file_lines": {p: d.get("lines", 0) for p, d in result.parsed_code.items() if isinstance(d, dict)},
            },
            statistics=agents["parser"].get_file_statistics(result.parsed_code),
            processing_time=time.time() - start,
            files_processed=len(result.code_files),
            # A disk-backed repo stays on the server (send repo_id back to re-run); small inline repos echo back
            code_files=None if on_disk else result.code_files,
            parsed_code=None if on_disk else result.parsed_code,
        )
    except HTTPException:
        raise
    except Exception as e:
        # ValueError = bad input (bad URL, no files...); anything else is a bug worth a traceback
        if isinstance(e, ValueError):
            logger.warning(f"Analysis rejected: {e}")
        else:
            logger.exception("Analysis failed")
        return AnalyzeResponse(
            success=False,
            task_type=request.task_type,
            result=f"Analysis failed: {e}",
            metadata={"error": str(e)},
            processing_time=time.time() - start,
            files_processed=0,
        )


@app.get("/health", response_model=HealthResponse)
def health_check():
    if not agents:
        raise HTTPException(status_code=503, detail="Agents not initialized")
    return HealthResponse(
        status="healthy",
        version=VERSION,
        agents_loaded=list(agents.keys()),
        parsers_available=list(agents["parser"].parsers.keys()),
        models=model_status(),
    )


# Plain `def` endpoints: FastAPI runs them in a thread pool, so slow LLM calls don't block the server
@app.post("/analyze", response_model=AnalyzeResponse)
def analyze_repo(request: AnalyzeRequest):
    """Analyze a GitHub repository (or files returned by an earlier call)"""
    return _run_analysis(request)


@app.post("/analyze-zip", response_model=AnalyzeResponse)
def analyze_zip(
    file: UploadFile = File(..., description="Zipped repository"),
    task_type: TaskType = Form("summary"),
    user_query: Optional[str] = Form(None),
    max_files: Optional[int] = Form(None, ge=1),
    include_tests: bool = Form(True),
):
    """Analyze an uploaded zip of a repository"""
    # The upload is already spooled to disk by the server; read the zip from there instead of into memory
    size = file.file.seek(0, os.SEEK_END)
    file.file.seek(0)
    if size > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Zip exceeds {MAX_UPLOAD_MB} MB (set MAX_UPLOAD_MB to raise it)")
    try:
        # A real temp file: zipfile needs seekable(), which SpooledTemporaryFile lacks before Python 3.11
        with tempfile.TemporaryFile() as tmp:
            shutil.copyfileobj(file.file, tmp, 1024 * 1024)
            tmp.seek(0)
            code_files, skipped = agents["code_fetcher"].fetch_from_zip_file(tmp)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if not code_files:
        raise HTTPException(status_code=400, detail="No supported source files found in the zip")
    response = _run_analysis(AnalyzeRequest(
        task_type=task_type, user_query=user_query, max_files=max_files,
        include_tests=include_tests, label=(file.filename or "upload.zip")[:300],
    ), files=code_files)
    response.metadata.setdefault("skipped_large_files", []).extend(skipped)
    return response


def _prepare_question(request: QuestionRequest):
    """Pick the repo (conversation's, repo_id's or the current one) and build the agent's context."""
    if workflow is None:
        raise HTTPException(status_code=503, detail="Workflow not initialized")
    memory = agents["memory"]
    wanted = request.repo_id or (memory.conversation_repo(request.conversation_id) if request.conversation_id else None)
    if wanted and wanted != last_repo.get("repo_id"):
        stored = memory.load_repo(wanted)
        if not stored:
            raise HTTPException(status_code=404, detail=f"Repo {wanted} is not in memory; see /repos")
        with repo_lock:
            last_repo.clear()
            last_repo.update(stored)
            proposals.clear()
    if not last_repo.get("code_files"):
        raise HTTPException(status_code=400, detail="No repository analyzed yet; run /analyze first")
    snapshot = dict(last_repo)
    cid = memory.conversation(request.conversation_id, snapshot.get("repo_id") or "")
    context = "\n\n".join(c for c in (memory.history_context(cid), request.context) if c) or None
    return snapshot, cid, context, workflow.repo_index(CodeCompassState(**snapshot))


def _answer(request: QuestionRequest, prepared, on_event=None) -> QuestionResponse:
    snapshot, cid, context, repo = prepared
    result = agents["qa"].answer_question(request.question, repo, extra_context=context, on_event=on_event)
    agents["memory"].add_turn(cid, request.question, result["answer"],
                              {"sources": result["sources"], "mode": result["mode"]})
    return QuestionResponse(**result, conversation_id=cid, repo_id=snapshot.get("repo_id"))


@app.post("/question", response_model=QuestionResponse)
def ask_question(request: QuestionRequest):
    """Ask a follow-up question about the repository from the most recent analysis"""
    prepared = _prepare_question(request)
    try:
        return _answer(request, prepared)
    except Exception as e:  # usually Ollama unreachable or the model missing
        logger.exception("Question answering failed")
        raise HTTPException(status_code=502, detail=f"Question answering failed: {e}") from e


@app.post("/question/stream")
def ask_question_stream(request: QuestionRequest):
    """Same as /question, but streams the agent's steps as they happen: one JSON object per line.

    Events: thinking, tool_call, tool_result, check, fallback; then exactly one final
    {"type": "answer", ...QuestionResponse} or {"type": "error", "detail"}."""
    prepared = _prepare_question(request)  # bad requests fail fast with a normal HTTP error
    events: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()

    def work():
        try:
            events.put({"type": "answer", **_answer(request, prepared, on_event=events.put).model_dump()})
        except Exception as e:  # noqa: BLE001 - reported to the client as an event
            logger.exception("Streaming question failed")
            events.put({"type": "error", "detail": f"Question answering failed: {e}"})
        finally:
            events.put(None)

    def lines():
        threading.Thread(target=work, daemon=True).start()
        # ponytail: if the client disconnects the worker still finishes (an LLM call can't be cancelled)
        while (event := events.get()) is not None:
            yield json.dumps(event, default=str) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.get("/repos")
def list_repos():
    """Repos remembered from earlier analyses (most recent first)."""
    return {"repos": agents["memory"].list_repos(), "current": last_repo.get("repo_id"),
            "memory_enabled": agents["memory"].enabled}


@app.get("/storage")
def get_storage():
    """Everything kept on disk: remembered repos (with sizes), unused store files and the memory database."""
    return {**agents["memory"].storage(), "current": last_repo.get("repo_id")}


def _forget_current() -> Optional[str]:
    """Drop the in-process copy of the current repo (and its search index); returns its store file, if any."""
    with repo_lock:
        files = last_repo.get("code_files")
        last_repo.clear()
        proposals.clear()
    agents["vector_store"].clear()
    return files.path if isinstance(files, FileStore) else None


@app.delete("/repos/{repo_id}")
def delete_repo(repo_id: str):
    """Delete a repo's stored copy, conversations and run history. The original repo/folder is never touched."""
    memory = agents["memory"]
    store = _forget_current() if repo_id == last_repo.get("repo_id") else None
    found = memory.delete_repo(repo_id)
    if store:  # memory off: the current repo's copy isn't in the database, but it's still on disk
        memory.drop_store(store)
        found = True
    if not found:
        raise HTTPException(status_code=404, detail="Unknown repo; see /storage")
    return {"deleted": repo_id, **memory.storage()}


@app.delete("/storage")
def delete_all_storage():
    """Delete every remembered repo, conversation and run, and every leftover store file."""
    _forget_current()
    return agents["memory"].delete_all()


@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    messages = agents["memory"].messages(conversation_id)
    if not messages:
        raise HTTPException(status_code=404, detail="Unknown conversation")
    return {"conversation_id": conversation_id, "repo_id": agents["memory"].conversation_repo(conversation_id),
            "messages": messages}


# ---------- fix-it agent: propose -> (user reviews diff) -> apply or reject ----------

MAX_PROPOSALS = 20
proposals: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
repo_lock = threading.Lock()  # apply mutates last_repo while other requests may read it


class FixRequest(BaseModel):
    file: Optional[str] = None
    line: Optional[int] = Field(None, ge=1)
    instruction: str = Field("", max_length=2000)
    finding: Optional[Dict[str, Any]] = None  # one entry from /analyze "findings"


@app.post("/fix")
def propose_fix(request: FixRequest):
    """Propose a patch. Nothing is changed until /fix/{id}/apply is called."""
    if not last_repo.get("code_files"):
        raise HTTPException(status_code=400, detail="No repository analyzed yet; run /analyze first")
    if not request.file and not (request.finding or {}).get("file"):
        raise HTTPException(status_code=400, detail="Give a file (or a finding that has one)")
    result = agents["fixer"].propose(workflow.repo_index(CodeCompassState(**last_repo)), request.file or "",
                                     request.line, request.instruction, request.finding)
    if not result["ok"]:
        raise HTTPException(status_code=422, detail=result["error"])
    proposal = result["proposal"]
    with repo_lock:
        proposals[proposal["id"]] = proposal
        while len(proposals) > MAX_PROPOSALS:
            proposals.popitem(last=False)
    return {k: v for k, v in proposal.items() if k not in ("new_content", "original_sha")}


@app.post("/fix/{proposal_id}/apply")
def apply_fix(proposal_id: str):
    """Apply an approved proposal to the analyzed repo (in memory) and return the patch to download."""
    with repo_lock:
        proposal = proposals.get(proposal_id)
        if proposal is None:
            raise HTTPException(status_code=404, detail="Unknown or expired proposal (already applied or rejected?)")
        current = last_repo.get("code_files", {}).get(proposal["file"])
        if current is None or sha(current) != proposal["original_sha"]:
            proposals.pop(proposal_id)
            raise HTTPException(status_code=409, detail="The file changed since this fix was proposed; propose it again")
        proposals.pop(proposal_id)
        reparsed = agents["parser"].parse_files({proposal["file"]: proposal["new_content"]})
        store = last_repo["code_files"]
        if isinstance(store, FileStore):  # edit the one row on disk, no copy of the repo
            store.put(proposal["file"], proposal["new_content"], reparsed.get(proposal["file"]))
            new_id = store.repo_id
            if last_repo.get("repo_id"):
                agents["memory"].rekey(last_repo["repo_id"], new_id, store.path)
            last_repo.update(repo_id=new_id, parsed_code=store.parsed)
        else:
            code_files = {**store, proposal["file"]: proposal["new_content"]}
            parsed = {**last_repo.get("parsed_code", {}), **reparsed}
            new_id = agents["memory"].update_file(last_repo.get("repo_id"), proposal["file"],
                                                  proposal["new_content"], parsed) if last_repo.get("repo_id") else None
            last_repo.update(code_files=code_files, parsed_code=parsed, repo_id=new_id or last_repo.get("repo_id"))
    return {"applied": True, "file": proposal["file"], "patch": proposal["diff"], "repo_id": last_repo.get("repo_id"),
            "new_content": proposal["new_content"],
            "note": "Applied to the analyzed copy. To change your files, run: git apply <patch file>"}


@app.delete("/fix/{proposal_id}")
def reject_fix(proposal_id: str):
    with repo_lock:
        if proposals.pop(proposal_id, None) is None:
            raise HTTPException(status_code=404, detail="Unknown or expired proposal")
    return {"rejected": True}


@app.post("/parse-files")
def parse_files(files: Dict[str, str]):
    """Parse individual files ({path: content}) without full repository analysis"""
    parser = agents["parser"]
    parsed = parser.parse_files(files)
    return {"success": True, "parsed_files": parsed, "statistics": parser.get_file_statistics(parsed)}


@app.get("/supported-languages")
def get_supported_languages():
    parser = agents["parser"]
    return {
        "supported_languages": sorted({lang.value for lang in parser.supported_extensions.values()}),
        "file_extensions": {ext: lang.value for ext, lang in parser.supported_extensions.items()},
        "tree_sitter_parsers": list(parser.parsers.keys()),
        "tree_sitter_available": bool(parser.parsers),
    }


@app.get("/")
def root():
    return {
        "message": "AI CodeCompass API",
        "version": VERSION,
        "endpoints": ["/health", "/analyze", "/analyze-zip", "/question", "/parse-files",
                      "/supported-languages", "/docs"],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=True)
