"""Read-only code navigation tools the Q&A agent can call.

Every tool works on one RepoIndex (the files + parse results of a single analysis), never touches the
disk or network, caps its output so small local models don't blow their context window, and returns
helpful text instead of raising, so a bad call becomes feedback the agent can correct.
"""
import difflib
import fnmatch
import re
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional

from langchain_core.tools import StructuredTool

from core.file_store import FileStore

MAX_TOOL_OUTPUT = 4000      # characters per tool result
LINE_CACHE_FILES = 256      # files whose lines are kept split in memory
MAX_READ_LINES = 150        # lines per read_file call
MAX_LINE_CHARS = 200        # long lines (minified code) are cut in listings


def _clip(text: str, limit: int = MAX_TOOL_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars; narrow your query or read a smaller range]"


def _short(line: str) -> str:
    line = line.rstrip()
    return line if len(line) <= MAX_LINE_CHARS else line[:MAX_LINE_CHARS] + " ..."


class RepoIndex:
    """One analyzed repository: files, parser output, and (lazily) its semantic index."""

    def __init__(self, code_files: Dict[str, str], parsed_code: Dict[str, Any],
                 vector_store=None, chunker=None, detect_language: Optional[Callable[[str], str]] = None):
        self.code_files = code_files
        self.parsed_code = parsed_code or {}
        self.vector_store = vector_store
        self.chunker = chunker
        self.detect_language = detect_language
        self._lines: "OrderedDict[str, List[str]]" = OrderedDict()  # bounded: a big repo won't fit

    # ---------- helpers ----------

    def lines(self, path: str) -> List[str]:
        if path in self._lines:
            self._lines.move_to_end(path)
            return self._lines[path]
        lines = self._lines[path] = self.code_files[path].splitlines()
        if len(self._lines) > LINE_CACHE_FILES:
            self._lines.popitem(last=False)
        return lines

    def resolve_path(self, path: str) -> Optional[str]:
        """Accept './a/b.py', '/a/b.py', 'a\\b.py', or a unique file name / suffix."""
        p = (path or "").strip().strip("`'\"").replace("\\", "/")
        while p.startswith("./"):
            p = p[2:]
        p = p.lstrip("/")
        if p in self.code_files:
            return p
        matches = [f for f in self.code_files if f == p or f.endswith("/" + p)]
        return matches[0] if len(matches) == 1 else None

    def _not_found(self, path: str) -> str:
        names = list(self.code_files)
        close = difflib.get_close_matches(path, names, n=5, cutoff=0.4)
        hint = f" Did you mean: {', '.join(close)}?" if close else " Use list_files to see available paths."
        return f"File '{path}' not found.{hint}"

    def symbols(self):
        """Yield (qualified_name, kind, path, info) for every function, class and method."""
        for path, data in self.parsed_code.items():
            if not isinstance(data, dict):
                continue
            for f in data.get("functions", []):
                yield f.get("name", ""), "function", path, f
            for c in data.get("classes", []):
                yield c.get("name", ""), "class", path, c
                for m in c.get("methods", []):
                    yield f"{c.get('name')}.{m.get('name')}", "method", path, m

    # ---------- tools ----------

    def list_files(self, pattern: str = "*", limit: int = 200) -> str:
        pattern = (pattern or "*").strip().replace("\\", "/")
        if "/" not in pattern and "*" not in pattern and "?" not in pattern:
            pattern = f"*{pattern}*"  # plain word: substring match
        hits = sorted(f for f in self.code_files if fnmatch.fnmatch(f, pattern) or fnmatch.fnmatch(f, "*/" + pattern))
        if not hits:
            return f"No files match '{pattern}'. The repo has {len(self.code_files)} files; try pattern='*'."
        limit = max(1, min(limit, 500))
        rows = [f"{f} ({len(self.lines(f))} lines)" for f in hits[:limit]]
        more = f"\n... and {len(hits) - limit} more" if len(hits) > limit else ""
        return _clip(f"{len(hits)} file(s):\n" + "\n".join(rows) + more)

    def read_file(self, path: str, start_line: int = 1, end_line: Optional[int] = None) -> str:
        resolved = self.resolve_path(path)
        if resolved is None:
            return self._not_found(path)
        lines = self.lines(resolved)
        total = len(lines)
        if total == 0:
            return f"{resolved} is empty."
        start = min(max(1, int(start_line or 1)), total)
        end = total if end_line is None else max(start, min(int(end_line), total))
        if end - start + 1 > MAX_READ_LINES:
            end = start + MAX_READ_LINES - 1
            note = f"\n... [showing {MAX_READ_LINES} lines; call again with start_line={end + 1} for more]"
        else:
            note = ""
        body = "\n".join(f"{n:>5}| {_short(lines[n - 1])}" for n in range(start, end + 1))
        return _clip(f"{resolved} lines {start}-{end} of {total}:\n{body}{note}")

    def grep(self, pattern: str, path_glob: str = "*", ignore_case: bool = True, max_results: int = 40) -> str:
        if not pattern:
            return "Empty pattern."
        if len(pattern) > 200:
            return "Pattern too long (max 200 chars)."
        flags = re.IGNORECASE if ignore_case else 0
        note = ""
        try:
            rx = re.compile(pattern, flags)
        except re.error as e:
            rx = re.compile(re.escape(pattern), flags)
            note = f"(invalid regex: {e}; searched as plain text)\n"
        glob = (path_glob or "*").replace("\\", "/")
        max_results = max(1, min(max_results, 200))
        hits, total = [], 0
        # One streaming pass (a FileStore yields in path order) instead of one read per file
        files = self.code_files.items() if isinstance(self.code_files, FileStore) else sorted(self.code_files.items())
        for path, content in files:
            if not (fnmatch.fnmatch(path, glob) or fnmatch.fnmatch(path, "*/" + glob)):
                continue
            for n, line in enumerate(content.splitlines(), 1):
                if rx.search(line):
                    total += 1
                    if len(hits) < max_results:
                        hits.append(f"{path}:{n}: {_short(line.strip())}")
        if not hits:
            return note + f"No matches for '{pattern}'."
        more = f"\n... {total - len(hits)} more matches (use a narrower pattern or path_glob)" if total > len(hits) else ""
        return _clip(note + f"{total} match(es):\n" + "\n".join(hits) + more)

    def search_code(self, query: str, k: int = 5) -> str:
        if not query or not query.strip():
            return "Empty query."
        if self.vector_store is None or self.chunker is None:
            return "Semantic search is unavailable; use grep or get_symbol instead."
        self.vector_store.ensure_index(self.code_files, self.chunker, self.detect_language)
        docs = self.vector_store.similarity_search(query, k=max(1, min(k, 10)))
        if not docs:
            return "No relevant code found."
        parts = []
        for d in docs:
            m = d.metadata
            loc = f"{m.get('file_path')}:{m.get('start_line')}-{m.get('end_line')}" if m.get("start_line") \
                else m.get("file_path")
            snippet = "\n".join(_short(l) for l in d.page_content.splitlines()[:25])
            parts.append(f"--- {loc}\n{snippet}")
        return _clip("\n".join(parts))

    def get_symbol(self, name: str) -> str:
        name = (name or "").strip().strip("()`")
        if not name:
            return "Empty symbol name."
        syms = list(self.symbols())
        found = self._match_symbols(syms, name)
        if not found:
            close = difflib.get_close_matches(name, sorted({s[0] for s in syms}), n=6, cutoff=0.5)
            hint = f" Similar: {', '.join(close)}." if close else " Try grep instead."
            return f"No function, class or method named '{name}'.{hint}"
        parts = [self._describe_symbol(*s) for s in found[:5]]
        if len(found) > 5:
            parts.append(f"... {len(found) - 5} more definitions with this name")
        return _clip("\n\n".join(parts))

    @staticmethod
    def _match_symbols(syms, name: str):
        """Exact qualified or short name first, then case-insensitive."""
        def short(q):
            return q.split(".")[-1]
        exact = [s for s in syms if name in (s[0], short(s[0]))]
        return exact or [s for s in syms if name.lower() in (s[0].lower(), short(s[0]).lower())]

    def _describe_symbol(self, qual: str, kind: str, path: str, info: Dict[str, Any]) -> str:
        start = info.get("line_start") or info.get("line")
        end = info.get("line_end") or start
        lines = [f"{kind} {qual} in {path}" + (f" lines {start}-{end}" if start else "")]
        if info.get("args") is not None:
            lines.append(f"args: ({', '.join(info.get('args') or [])})")
        if info.get("docstring"):
            lines.append(f"docstring: {info['docstring'][:300]}")
        if kind == "class" and info.get("methods"):
            lines.append("methods: " + ", ".join(m.get("name", "") for m in info["methods"]))
        if start and path in self.code_files:
            lines.append(self._numbered(path, start, end, max_lines=60))
        return "\n".join(lines)

    def _numbered(self, path: str, start: int, end: int, max_lines: int) -> str:
        src = self.lines(path)
        stop = min(end, start + max_lines - 1, len(src))
        code = "\n".join(f"{n:>5}| {_short(src[n - 1])}" for n in range(start, stop + 1))
        return code + (f"\n... [{end - stop} more lines; use read_file]" if stop < end else "")

    def find_usages(self, name: str, max_results: int = 40) -> str:
        name = (name or "").strip().strip("()`")
        if not re.fullmatch(r"[A-Za-z_][\w.]*", name):
            return "find_usages needs an identifier like 'parse_files' or 'MyClass.method'."
        short = name.split(".")[-1]
        defs = {(path, info.get("line_start") or info.get("line"))
                for qual, _, path, info in self.symbols() if qual == name or qual.split(".")[-1] == short}
        rx = re.compile(rf"\b{re.escape(short)}\b")
        hits, total = [], 0
        files = self.code_files.items() if isinstance(self.code_files, FileStore) else sorted(self.code_files.items())
        for path, content in files:
            for n, line in enumerate(content.splitlines(), 1):
                if rx.search(line):
                    total += 1
                    if len(hits) < max(1, min(max_results, 200)):
                        tag = " [definition]" if (path, n) in defs else ""
                        hits.append(f"{path}:{n}:{tag} {_short(line.strip())}")
        if not hits:
            return f"'{short}' is not referenced anywhere."
        more = f"\n... {total - len(hits)} more" if total > len(hits) else ""
        return _clip(f"{total} reference(s) to '{short}':\n" + "\n".join(hits) + more)


def build_tools(index: RepoIndex) -> List[StructuredTool]:
    """LangChain tools bound to one repository."""
    specs = [
        (index.list_files, "list_files",
         "List repository files matching a glob (e.g. '*.py', 'api/*', 'config'). Shows line counts."),
        (index.read_file, "read_file",
         f"Read a file with line numbers. Optionally pass start_line/end_line (max {MAX_READ_LINES} lines per call)."),
        (index.grep, "grep",
         "Regex search across files; returns 'path:line: text'. Optional path_glob like '*.py' to narrow it."),
        (index.search_code, "search_code",
         "Semantic search: find code related to a natural-language description. Returns snippets with line ranges."),
        (index.get_symbol, "get_symbol",
         "Look up a function, class or method by name (e.g. 'parse_files' or 'ParserAgent.parse_files'): "
         "location, args, docstring and source."),
        (index.find_usages, "find_usages",
         "Find every line that references an identifier (calls, imports, definitions)."),
    ]
    return [StructuredTool.from_function(fn, name=name, description=desc) for fn, name, desc in specs]
