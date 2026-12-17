import logging
import os
import time
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

load_dotenv()

from agents.code_fetcher import CodeFetcherAgent  # noqa: E402  (after load_dotenv so env vars apply)
from agents.doc_generator import DocumentationGenerator  # noqa: E402
from agents.fixer_agent import FixerAgent, sha  # noqa: E402
from agents.parser_agent import ParserAgent  # noqa: E402
from agents.qa_agent import QAAgent  # noqa: E402
from agents.refactor_agent import RefactorAgent  # noqa: E402
from agents.planner_agent import PlannerAgent  # noqa: E402
from agents.summary_agent import SummaryAgent  # noqa: E402
from core.embeddings import CodeEmbeddingProcessor  # noqa: E402
from core.graph_workflow import CodeCompassState, CodeCompassWorkflow, TaskType  # noqa: E402
from core.vector_store import CodeVectorStore  # noqa: E402

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

VERSION = "2.1.0"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "200"))
# Reading arbitrary server folders is only safe when the API runs on your own machine
ALLOW_LOCAL_REPO_PATH = os.getenv("ALLOW_LOCAL_REPO_PATH", "false").lower() == "true"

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
        "code_fetcher": CodeFetcherAgent(max_download_mb=MAX_UPLOAD_MB),
        "summary": SummaryAgent(),
        "qa": QAAgent(),
        "doc_generator": DocumentationGenerator(),
        "refactor": RefactorAgent(),
        "planner": PlannerAgent(),
        "fixer": FixerAgent(),
    })
    workflow = CodeCompassWorkflow(agents)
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
    max_files: int = Field(100, ge=1, le=1000, description="Maximum number of files to process")
    include_tests: bool = True
    file_extensions: Optional[List[str]] = None
    # Results of a previous call, sent back to skip fetching and parsing
    code_files: Optional[Dict[str, str]] = None
    parsed_code: Optional[Dict[str, Any]] = None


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


class QuestionResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]] = []
    steps: List[Dict[str, Any]] = []
    mode: str = "agent"
    verification: Dict[str, Any] = {}


class HealthResponse(BaseModel):
    status: str
    version: str
    agents_loaded: List[str]
    parsers_available: List[str]


def _run_analysis(request: AnalyzeRequest) -> AnalyzeResponse:
    start = time.time()
    try:
        if workflow is None:
            raise HTTPException(status_code=503, detail="Workflow not initialized")
        if request.repo_path and not request.code_files and not ALLOW_LOCAL_REPO_PATH:
            raise ValueError("repo_path is disabled; set ALLOW_LOCAL_REPO_PATH=true to allow local folders")

        result = workflow.run(CodeCompassState(
            repo_url=request.repo_url,
            repo_path=request.repo_path,
            task_type=request.task_type,
            user_query=request.user_query,
            max_files=request.max_files,
            include_tests=request.include_tests,
            file_extensions=request.file_extensions,
            code_files=request.code_files or {},
            parsed_code=request.parsed_code or {},
        ))
        output = {
            "summary": result.summary,
            "qa": result.qa_response,
            "docs": result.documentation,
            "refactor": result.refactor_suggestions,
            "auto": result.final_answer,
        }[request.task_type] or "No result generated."
        last_repo.update(code_files=result.code_files, parsed_code=result.parsed_code)
        proposals.clear()  # fixes proposed against the previous repo no longer apply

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
                "plan": result.plan,
                "step_results": [{k: v for k, v in r.items() if k != "output"} for r in result.step_results],
                "repo_info": {"url": request.repo_url, "max_files": request.max_files,
                              "include_tests": request.include_tests},
            },
            statistics=agents["parser"].get_file_statistics(result.parsed_code),
            processing_time=time.time() - start,
            files_processed=len(result.code_files),
            code_files=result.code_files,
            parsed_code=result.parsed_code,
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
    max_files: int = Form(100, ge=1, le=1000),
    include_tests: bool = Form(True),
):
    """Analyze an uploaded zip of a repository"""
    data = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    try:
        code_files, skipped = agents["code_fetcher"].fetch_from_zip_bytes(data)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if not code_files:
        raise HTTPException(status_code=400, detail="No supported source files found in the zip")
    response = _run_analysis(AnalyzeRequest(
        task_type=task_type, user_query=user_query, max_files=max_files,
        include_tests=include_tests, code_files=code_files,
    ))
    response.metadata.setdefault("skipped_large_files", []).extend(skipped)
    return response


@app.post("/question", response_model=QuestionResponse)
def ask_question(request: QuestionRequest):
    """Ask a follow-up question about the repository from the most recent analysis"""
    if workflow is None:
        raise HTTPException(status_code=503, detail="Workflow not initialized")
    if not last_repo.get("code_files"):
        raise HTTPException(status_code=400, detail="No repository analyzed yet; run /analyze first")
    repo = workflow.repo_index(CodeCompassState(**last_repo))
    try:
        result = agents["qa"].answer_question(request.question, repo, extra_context=request.context)
    except Exception as e:  # usually Ollama unreachable or the model missing
        logger.exception("Question answering failed")
        raise HTTPException(status_code=502, detail=f"Question answering failed: {e}") from e
    return QuestionResponse(**result)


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
        code_files = {**last_repo["code_files"], proposal["file"]: proposal["new_content"]}
        parsed = {**last_repo.get("parsed_code", {}),
                  **agents["parser"].parse_files({proposal["file"]: proposal["new_content"]})}
        last_repo.update(code_files=code_files, parsed_code=parsed)
    return {"applied": True, "file": proposal["file"], "patch": proposal["diff"],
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
