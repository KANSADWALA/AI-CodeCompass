import logging
from typing import Any, Dict, List, Optional

from core.llm import make_llm
from core.ranking import more, top
from core.graph_workflow import is_test_path
from core.static_analysis import SEVERITY_ORDER, run_static_analysis

MAX_PROMPT_FINDINGS = 40

logger = logging.getLogger(__name__)

class RefactorAgent:
    def __init__(self, model_name: Optional[str] = None):
        self.llm = make_llm(model_name)
    
    def analyze_code(self, code_files: Dict[str, str], parsed_data: Dict[str, Any]) -> Dict[str, Any]:
        """Run real analyzers + structural heuristics, then have the LLM rank and explain the findings.

        Returns {"report": str, "findings": [...], "tools": {...}}; findings survive even if the LLM fails.
        """
        analysis = run_static_analysis(code_files)
        issues = self._identify_code_issues(code_files, parsed_data)
        try:
            report = self._generate_refactor_suggestions(issues, code_files, analysis)
        except Exception as e:  # e.g. Ollama down: still hand back the measured findings
            logger.error(f"Error generating refactor report: {e}")
            report = f"Could not generate the written report ({e}). The analyzer findings are listed below."
        return {"report": report, "findings": analysis["findings"], "tools": analysis["tools"]}

    def _identify_code_issues(self, code_files: Dict[str, str], parsed_data: Dict[str, Any]) -> Dict[str, List]:
        """Identify potential code quality issues"""
        issues = {
            "long_functions": [],
            "large_classes": [],
            "duplicate_code": [],
            "complex_functions": [],
            "naming_issues": [],
            "missing_docs": [],
            "code_smells": []
        }
        
        for file_path, data in parsed_data.items():
            if isinstance(data, dict) and not data.get("error"):
                has_docstrings = data.get("language") == "python"
                # Functions plus class methods (named Class.method)
                callables = list(data.get("functions", []))
                for cls in data.get("classes", []):
                    callables += [{**m, "name": f"{cls['name']}.{m['name']}"} for m in cls.get("methods", [])]

                # Check for long functions (>50 lines)
                for func in callables:
                    if func.get("line_end", 0) - func.get("line_start", 0) > 50:
                        issues["long_functions"].append({
                            "file": file_path,
                            "function": func["name"],
                            "lines": func.get("line_end", 0) - func.get("line_start", 0)
                        })
                    
                    # Check for missing docstrings (only the Python parser extracts docstrings)
                    if has_docstrings and not func.get("docstring"):
                        issues["missing_docs"].append({
                            "file": file_path,
                            "function": func["name"],
                            "type": "function"
                        })
                    
                    # Check for complex parameter lists
                    if len(func.get("args", [])) > 5:
                        issues["complex_functions"].append({
                            "file": file_path,
                            "function": func["name"],
                            "parameter_count": len(func.get("args", []))
                        })
                
                # Check for large classes (>500 lines)
                for cls in data.get("classes", []):
                    if cls.get("line_end", 0) - cls.get("line_start", 0) > 500:
                        issues["large_classes"].append({
                            "file": file_path,
                            "class": cls["name"],
                            "lines": cls.get("line_end", 0) - cls.get("line_start", 0)
                        })
                    
                    # Check for missing class docstrings
                    if has_docstrings and not cls.get("docstring"):
                        issues["missing_docs"].append({
                            "file": file_path,
                            "class": cls["name"],
                            "type": "class"
                        })
        
        # Check for potential duplicate code (simplified)
        self._check_duplicate_code(code_files, issues)
        
        return issues
    
    def _check_duplicate_code(self, code_files: Dict[str, str], issues: Dict[str, List], window: int = 5):
        """Find 5-line blocks (stripped, >100 chars) that appear in more than one file. One hit per file pair."""
        first_seen = {}  # block -> file it first appeared in
        reported = set()
        for file_path, content in code_files.items():
            lines = [line.strip() for line in content.split('\n') if line.strip()]
            for i in range(len(lines) - window + 1):
                block = "\n".join(lines[i:i + window])
                if len(block) <= 100:
                    continue
                other = first_seen.setdefault(block, file_path)
                pair = tuple(sorted((other, file_path)))
                if other != file_path and pair not in reported:
                    reported.add(pair)
                    issues["duplicate_code"].append({
                        "file1": pair[0],
                        "file2": pair[1],
                        "lines": window,
                        "content_preview": lines[i][:50] + "..."
                    })

    def _generate_refactor_suggestions(self, issues: Dict[str, List], code_files: Dict[str, str],
                                       analysis: Dict[str, Any]) -> str:
        """Ask the LLM to prioritise and explain measured findings (it must not invent new ones)."""
        # The project's own code first (most severe first), then tests, docs and examples
        findings = sorted(analysis["findings"], key=lambda f: (_is_peripheral(f["file"]),
                                                               SEVERITY_ORDER.get(f["severity"], 3)))
        tool_status = "\n".join(
            f"- {name}: {info['status']}" + (f" ({info['findings']} findings)" if "findings" in info
                                              else f" ({info.get('reason')})")
            for name, info in analysis["tools"].items())
        counts = {sev: sum(f["severity"] == sev for f in findings) for sev in ("high", "medium", "low")}
        listed = "\n".join(
            f"- [{f['severity']}] {f['tool']} {f['rule']} at {f['file']}{':' + str(f['line']) if f['line'] else ''}: "
            f"{f['message']}" for f in findings[:MAX_PROMPT_FINDINGS]) or "None"
        more = f"\n(... {len(findings) - MAX_PROMPT_FINDINGS} more lower-priority findings not shown)" \
            if len(findings) > MAX_PROMPT_FINDINGS else ""

        prompt = f"""You are a senior software engineer reviewing a codebase. Below are MEASURED findings from static
analysis tools plus structural checks. Turn them into a prioritized, actionable refactoring plan.

**Analyzer status:**
{tool_status}

**Analyzer findings** ({counts['high']} high, {counts['medium']} medium, {counts['low']} low), most severe first:
{listed}{more}

**Structural checks:**
Long functions (>50 lines):
{self._format_issues(issues['long_functions'])}

Large classes (>500 lines):
{self._format_issues(issues['large_classes'])}

Functions with >5 parameters:
{self._format_issues(issues['complex_functions'])}

Duplicate code blocks:
{self._format_issues(issues['duplicate_code'])}

Missing docstrings: {len(issues['missing_docs'])} functions/classes

**Project:** {len(code_files)} files; languages: {self._get_languages(code_files)}

Write:
1. **Fix first**: security issues and real bugs (high severity), each with why it matters and the concrete fix.
2. **Refactor next**: complexity and structure problems, with a specific plan (what to extract or split).
3. **Clean up**: dead code and style items, grouped rather than listed one by one.
4. **Overall assessment**: two or three sentences on code health.

Rules: cite every issue as `file:line`. Only discuss issues that appear above; do not invent new ones.
Dead-code findings can be false positives (code used dynamically or by frameworks), so say "verify before deleting".
"""
        return self.llm.invoke(prompt)

    def _format_issues(self, issues: List[Dict]) -> str:
        """Format issues for display in prompt"""
        if not issues:
            return "None found"
        
        lines = []
        worst, left = top(issues, 10, key=lambda i: i.get("lines") or i.get("parameter_count") or 0)
        for issue in worst:
            name = issue.get("function") or issue.get("class")
            if name:
                detail = (f"{issue['lines']} lines" if "lines" in issue
                          else f"{issue['parameter_count']} parameters" if "parameter_count" in issue
                          else f"no docstring ({issue.get('type')})")
                lines.append(f"- {issue['file']}: {name} ({detail})")
            elif "file1" in issue:
                lines.append(f"- Duplicate between {issue['file1']} and {issue['file2']}")
            else:
                lines.append(f"- {issue}")
        return "\n".join(lines) + more(left, "of these")
    
    def _get_languages(self, code_files: Dict[str, str]) -> str:
        """Get list of programming languages in the codebase"""
        extensions = set()
        for file_path in code_files:
            if '.' in file_path:
                ext = file_path.split('.')[-1]
                extensions.add(ext)
        
        return ", ".join(sorted(extensions))


def _is_peripheral(path: str) -> bool:
    """Tests, docs and example code: real findings, but rarely what to fix first."""
    parts = path.replace("\\", "/").lower().split("/")
    return is_test_path(path) or any(p.startswith(("doc", "example", "sample", "demo", "tutorial", "bench"))
                                     for p in parts[:-1])
