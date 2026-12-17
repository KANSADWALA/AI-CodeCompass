"""Deterministic self-check for agent answers: does every file, line and symbol it mentions really exist?

No LLM is involved, so the check itself cannot hallucinate. Errors are definite problems (a file that
isn't in the repo, a line past the end of a file, a function name that appears nowhere in the code);
warnings are softer signals (a location the agent never looked at, a code block that doesn't match).
"""
import builtins
import difflib
import keyword
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from agents.code_fetcher import SUPPORTED_EXTENSIONS
from core.repo_tools import RepoIndex

_EXTS = "|".join(sorted((e.lstrip(".") for e in SUPPORTED_EXTENSIONS), key=len, reverse=True))
CITATION = re.compile(rf"(?<![\w/.-])([\w./\\-]+\.(?:{_EXTS})):(\d+)(?:\s*-\s*(\d+))?\b", re.IGNORECASE)
FILE_MENTION = re.compile(rf"(?<![\w/.-])([\w./\\-]*[\w-]\.(?:{_EXTS}))(?![\w(])", re.IGNORECASE)
FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
INLINE_CODE = re.compile(r"`([^`\n]+)`")
IDENT = re.compile(r"[A-Za-z_][\w]*(?:\.[A-Za-z_]\w*)*")
WORD = re.compile(r"[A-Za-z_]\w*")
KNOWN = set(dir(builtins)) | set(keyword.kwlist) | {"self", "cls", "None", "True", "False"}
NEAR = 3  # a citation within 3 lines of something the agent read counts as "seen"


def _looks_like_symbol(token: str) -> bool:
    """`parse_files`, `ParserAgent`, `Store.save`; not plain words like `summary` or `True`."""
    name = token.removesuffix("()")
    if not IDENT.fullmatch(name) or len(name) < 3 or name in KNOWN:
        return False
    last = name.split(".")[-1]
    return "_" in name or "." in name or token.endswith("()") or (last[0].isupper() and not last.isupper()
                                                                   and any(c.islower() for c in last[1:]))


class AnswerVerifier:
    def __init__(self, repo: RepoIndex):
        self.repo = repo
        self._words: Optional[Set[str]] = None
        self._lines: Optional[Set[str]] = None

    @property
    def words(self) -> Set[str]:
        if self._words is None:
            self._words = {w for content in self.repo.code_files.values() for w in WORD.findall(content)}
        return self._words

    @property
    def symbol_names(self) -> List[str]:
        """Function/class/method names plus identifier-like words, for 'did you mean' hints."""
        names = {q.split(".")[-1] for q, *_ in self.repo.symbols()}
        names |= {w for w in self.words if _looks_like_symbol(w)}
        return sorted(names)

    @property
    def stripped_lines(self) -> Set[str]:
        if self._lines is None:
            self._lines = {line.strip() for content in self.repo.code_files.values()
                           for line in content.splitlines() if line.strip()}
        return self._lines

    def verify(self, answer: str, seen: Iterable[Dict[str, Any]] = ()) -> Dict[str, Any]:
        """Returns {"ok", "errors", "warnings", "checked"} where errors/warnings are lists of strings."""
        seen = list(seen)
        errors, warnings = [], []
        prose = FENCE.sub(" ", answer)  # code blocks may hold suggested code; check them separately
        checked = 0

        citations = CITATION.findall(prose)
        for raw_path, start, end in citations:
            checked += 1
            path = self.repo.resolve_path(raw_path)
            if path is None:
                errors.append(self._missing_file(raw_path))
                continue
            total = len(self.repo.lines(path))
            start_n, end_n = int(start), int(end) if end else int(start)
            if start_n < 1 or start_n > total or end_n > total or end_n < start_n:
                errors.append(f"`{raw_path}:{start}{'-' + end if end else ''}` is not a valid location: "
                              f"{path} has {total} lines.")
            elif seen and not self._was_seen(path, start_n, end_n, seen):
                warnings.append(f"`{path}:{start_n}` is cited but the agent never looked at that part of the file.")

        # File claims: `name.py` in backticks, or a path with a folder in prose. Bare words like
        # "Node.js" are left alone.
        inline = [t.strip() for t in INLINE_CODE.findall(prose)]
        cited = {p for p, *_ in citations}
        mentions = {t for t in inline if FILE_MENTION.fullmatch(t)} | \
                   {m for m in FILE_MENTION.findall(prose) if "/" in m}
        for raw_path in mentions - cited:
            checked += 1
            if self.repo.resolve_path(raw_path) is None and not self._is_ambiguous(raw_path):
                errors.append(self._missing_file(raw_path))

        # Symbols: an identifier in backticks that appears nowhere in the code. If the answer's own code
        # block defines it, it is a proposal, not a claim, so only warn.
        proposed = {w for block in FENCE.findall(answer) for w in WORD.findall(block)}
        for token in set(inline):
            if FILE_MENTION.fullmatch(token) or CITATION.fullmatch(token) or not _looks_like_symbol(token):
                continue
            checked += 1
            name = token.removesuffix("()").split(".")[-1]
            if name in self.words:
                continue
            if name in proposed:
                warnings.append(f"`{token}` is not in the repository (it appears only in the answer's own code).")
            else:
                close = difflib.get_close_matches(name, self.symbol_names, n=3, cutoff=0.6)
                errors.append(f"`{token}` does not appear anywhere in the repository."
                              + (f" Did you mean {', '.join(f'`{c}`' for c in close)}?" if close else ""))

        for block in FENCE.findall(answer):
            warning = self._check_snippet(block)
            if warning:
                warnings.append(warning)

        return {"ok": not errors, "errors": errors, "warnings": warnings, "checked": checked}

    # ---------- helpers ----------

    def _missing_file(self, raw_path: str) -> str:
        close = difflib.get_close_matches(raw_path.replace("\\", "/"), list(self.repo.code_files), n=3, cutoff=0.5)
        return f"File `{raw_path}` does not exist in the repository." + (
            f" Did you mean {', '.join(f'`{c}`' for c in close)}?" if close else "")

    def _is_ambiguous(self, raw_path: str) -> bool:
        """A bare name like 'main.py' matching several files is real, just not unique."""
        name = raw_path.replace("\\", "/").lstrip("./")
        return sum(1 for f in self.repo.code_files if f == name or f.endswith("/" + name)) > 1

    @staticmethod
    def _was_seen(path: str, start: int, end: int, seen: List[Dict[str, Any]]) -> bool:
        for loc in seen:
            if loc.get("file_path") != path or not loc.get("start_line"):
                continue
            lo = loc["start_line"] - NEAR
            hi = (loc.get("end_line") or loc["start_line"]) + NEAR
            if start <= hi and end >= lo:
                return True
        return False

    def _check_snippet(self, block: str) -> Optional[str]:
        lines = [line.strip() for line in block.splitlines()
                 if len(line.strip()) >= 8 and not line.strip().startswith(("#", "//", "..."))]
        if len(lines) < 3:
            return None
        found = sum(1 for line in lines if line in self.stripped_lines)
        if found / len(lines) < 0.5:
            return (f"A code block ({len(lines)} lines) mostly does not match the repository; "
                    f"if it is presented as existing code it may be invented.")
        return None


def feedback_message(result: Dict[str, Any]) -> str:
    """Instruction sent back to the agent when its answer fails verification."""
    issues = "\n".join(f"- {e}" for e in result["errors"])
    return ("An automatic check of your answer against the repository found problems:\n"
            f"{issues}\n\n"
            "Use the tools to look up the correct files, lines and names, then write the full answer again. "
            "Remove anything you cannot verify. Do not mention this check in your answer.")


def summarize(results: List[Tuple[str, Dict[str, Any]]], revisions: int) -> Dict[str, Any]:
    """Final verification record for the API: status passed | revised | failed."""
    final = results[-1][1]
    status = "passed" if final["ok"] and revisions == 0 else "revised" if final["ok"] else "failed"
    return {"status": status, "revisions": revisions, "checked": final["checked"],
            "errors": final["errors"], "warnings": final["warnings"],
            "history": [{"attempt": i + 1, "errors": r["errors"]} for i, (_, r) in enumerate(results)]}
