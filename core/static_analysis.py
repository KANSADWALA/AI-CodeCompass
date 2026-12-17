"""Run real static analyzers (ruff, radon, bandit, vulture) on a repository held in memory.

Python files are written to a private temp dir, each tool runs as a subprocess with a timeout,
and results come back as one normalized list of findings:
    {"tool", "rule", "severity": high|medium|low, "file", "line", "message"}
A missing tool, a timeout or a crash only skips that tool; it never fails the analysis.
None of these tools execute the analyzed code; ruff runs --isolated so repo config files are ignored.
"""
import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

from core.graph_workflow import is_test_path

logger = logging.getLogger(__name__)

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}
RUFF_RULES = "E9,F,B,C901,SIM"         # syntax errors, pyflakes, bugbear, complexity, simplifications
RUFF_IGNORE = "B008"                   # function calls in defaults: the standard FastAPI Depends/File/Form idiom
# Framework hooks look unused to vulture; it can't see that FastAPI/pytest/pydantic call them
VULTURE_IGNORE_DECORATORS = ("@*.get,@*.post,@*.put,@*.patch,@*.delete,@*.route,@*.websocket,@*.middleware,"
                             "@*.exception_handler,@*.on_event,@pytest.fixture,@*.validator,@*.field_validator,"
                             "@*.model_validator,@*.command,@*.task,@property")
VULTURE_KINDS = ("unused function", "unused method", "unused class", "unused property", "unreachable code")
RUFF_HIGH = {"F821", "F822", "F823", "F811", "F631", "F632", "F701", "F702", "F706", "F704"}
VULTURE_LINE = re.compile(r"^(.+?):(\d+): (.+?) \((\d+)% confidence")

Finding = Dict[str, Any]


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _norm(path: str, root: str) -> str:
    """Tool-reported path -> repo-relative 'a/b.py'."""
    p = path.replace("\\", "/")
    root_p = root.replace("\\", "/").rstrip("/") + "/"
    if p.lower().startswith(root_p.lower()):
        p = p[len(root_p):]
    while p.startswith("./"):
        p = p[2:]
    return p


def write_python_files(code_files: Dict[str, str], root: str) -> List[str]:
    """Write .py files under root, refusing any path that would escape it (e.g. '../x.py' from a client)."""
    root_path = Path(root).resolve()
    written = []
    for rel, content in code_files.items():
        if not rel.endswith(".py"):
            continue
        target = (root_path / rel).resolve()
        if root_path not in target.parents:
            logger.warning(f"Skipping unsafe path {rel!r}")
            continue
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            # newline="" keeps line endings as-is; otherwise CRLF files become CR CR LF and line numbers double
            with open(target, "w", encoding="utf-8", errors="replace", newline="") as f:
                f.write(content)
            written.append(rel)
        except OSError as e:
            logger.warning(f"Could not write {rel!r} for analysis: {e}")
    return written


def _run(args: List[str], cwd: str, timeout: int) -> Tuple[int, str, str]:
    proc = subprocess.run([sys.executable, "-m", *args], cwd=cwd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)
    return proc.returncode, proc.stdout, proc.stderr


# ---------- per-tool parsers ----------

def _ruff(root: str, timeout: int) -> List[Finding]:
    code, out, err = _run(["ruff", "check", ".", "--output-format", "json", "--no-cache", "--isolated",
                           "--exit-zero", "--select", RUFF_RULES, "--ignore", RUFF_IGNORE], root, timeout)
    if code != 0:
        raise RuntimeError(err.strip()[:300] or f"exit code {code}")
    findings = []
    for item in json.loads(out or "[]"):
        rule = item.get("code") or "syntax"
        sev = "high" if rule == "syntax" or rule.startswith("E9") or rule in RUFF_HIGH \
            else "medium" if rule[:1] in ("F", "B") else "low"
        findings.append({"tool": "ruff", "rule": rule, "severity": sev,
                         "file": _norm(item.get("filename", ""), root),
                         "line": (item.get("location") or {}).get("row"), "message": item.get("message", "")})
    return findings


def _radon(root: str, timeout: int) -> List[Finding]:
    findings = []
    code, out, err = _run(["radon", "cc", "-j", "-s", "."], root, timeout)
    if code != 0:
        raise RuntimeError(err.strip()[:300] or f"exit code {code}")
    for path, blocks in json.loads(out or "{}").items():
        if not isinstance(blocks, list):  # radon reports unparsable files as {"error": ...}
            continue
        for b in blocks:
            cc = b.get("complexity", 0)
            if cc <= 10:
                continue
            name = f"{b['classname']}.{b['name']}" if b.get("classname") else b.get("name")
            findings.append({"tool": "radon", "rule": f"CC-{b.get('rank')}", "severity": "high" if cc > 20 else "medium" if cc > 15 else "low",
                             "file": _norm(path, root), "line": b.get("lineno"),
                             "message": f"{b.get('type', 'block')} {name} has cyclomatic complexity {cc} "
                                        f"(rank {b.get('rank')}); split it into smaller functions"})
    code, out, _ = _run(["radon", "mi", "-j", "."], root, timeout)
    if code == 0:
        for path, info in json.loads(out or "{}").items():
            mi = info.get("mi") if isinstance(info, dict) else None
            if mi is not None and mi < 20:
                findings.append({"tool": "radon", "rule": f"MI-{info.get('rank')}", "severity": "medium",
                                 "file": _norm(path, root), "line": None,
                                 "message": f"Low maintainability index {mi:.1f}/100"})
    return findings


def _bandit(root: str, timeout: int) -> List[Finding]:
    code, out, err = _run(["bandit", "-r", ".", "-f", "json", "-q"], root, timeout)
    if code not in (0, 1):  # 1 = issues found
        raise RuntimeError(err.strip()[:300] or f"exit code {code}")
    findings = []
    for r in json.loads(out or "{}").get("results", []):
        path = _norm(r.get("filename", ""), root)
        if r.get("test_id") == "B101" and is_test_path(path):  # asserts are how tests work
            continue
        findings.append({"tool": "bandit", "rule": f"{r.get('test_id')} {r.get('test_name', '')}".strip(),
                         "severity": (r.get("issue_severity") or "low").lower(),
                         "file": path, "line": r.get("line_number"),
                         "message": f"{r.get('issue_text', '')} (confidence {str(r.get('issue_confidence', '')).lower()})"})
    return findings


def _vulture(root: str, timeout: int) -> List[Finding]:
    code, out, err = _run(["vulture", ".", "--min-confidence", "60",
                           "--ignore-decorators", VULTURE_IGNORE_DECORATORS], root, timeout)
    if code not in (0, 1, 3):  # 3 = dead code found, 1 = some file had a syntax error
        raise RuntimeError(err.strip()[:300] or f"exit code {code}")
    findings = []
    for line in out.splitlines():
        m = VULTURE_LINE.match(line.strip())
        # Imports are covered by ruff F401; unused variables/attributes are mostly dataclass or pydantic fields
        if not m or not m.group(3).startswith(VULTURE_KINDS):
            continue
        findings.append({"tool": "vulture", "rule": "dead-code", "severity": "low",
                         "file": _norm(m.group(1), root), "line": int(m.group(2)),
                         "message": f"{m.group(3)} ({m.group(4)}% confidence; may be used dynamically)"})
    return findings


ANALYZERS = {"ruff": _ruff, "radon": _radon, "bandit": _bandit, "vulture": _vulture}


def run_static_analysis(code_files: Dict[str, str], timeout: int | None = None) -> Dict[str, Any]:
    """Returns {"tools": {name: {"status", "findings"|"reason"}}, "findings": [...sorted by severity]}."""
    timeout = timeout or int(os.getenv("ANALYZER_TIMEOUT", "120"))
    report: Dict[str, Any] = {"tools": {}, "findings": []}
    if not any(p.endswith(".py") for p in code_files):
        report["tools"] = {name: {"status": "skipped", "reason": "no Python files"} for name in ANALYZERS}
        return report

    with tempfile.TemporaryDirectory(prefix="codecompass_sa_") as tmp:
        root = str(Path(tmp).resolve())  # tools report resolved paths (no 8.3 short names)
        written = set(write_python_files(code_files, root))
        for name, fn in ANALYZERS.items():
            if not _installed(name):
                report["tools"][name] = {"status": "skipped", "reason": f"not installed (pip install {name})"}
                continue
            try:
                found = [f for f in fn(root, timeout) if f["file"] in written]
                report["tools"][name] = {"status": "ok", "findings": len(found)}
                report["findings"].extend(found)
            except subprocess.TimeoutExpired:
                report["tools"][name] = {"status": "timeout", "reason": f"took longer than {timeout}s"}
            except Exception as e:  # malformed output, crash: skip this tool only
                logger.warning(f"{name} failed: {e}")
                report["tools"][name] = {"status": "error", "reason": str(e)[:300]}

    report["findings"].sort(key=lambda f: (SEVERITY_ORDER.get(f["severity"], 3), f["file"], f["line"] or 0))
    return report
