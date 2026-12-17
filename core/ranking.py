"""Pick what to show an LLM when a repo is too big to show everything.

Prompts stay a fixed size however many files there are, so the choice of *which* files, classes and
functions go in matters: the most central code first (most symbols, entry points), tests and vendored
code last, and always a note of how much was left out.
"""
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Tuple, TypeVar

from core.graph_workflow import is_test_path

T = TypeVar("T")
ENTRY_NAMES = ("main", "app", "server", "cli", "__main__", "index", "manage", "launcher")


def file_score(path: str, data: Dict[str, Any]) -> float:
    if not isinstance(data, dict) or data.get("error"):
        return -1
    stem = path.replace("\\", "/").rsplit("/", 1)[-1].split(".")[0].lower()
    score = len(data.get("functions", [])) + 2 * len(data.get("classes", [])) \
        + sum(len(c.get("methods", [])) for c in data.get("classes", []))
    if stem in ENTRY_NAMES or any(f.get("name") == "main" for f in data.get("functions", [])):
        score += 10
    if is_test_path(path):
        score /= 4
    return score - path.count("/") * 0.1  # shallower files are usually more central


def ranked_files(parsed: Dict[str, Any]) -> List[str]:
    return sorted(parsed, key=lambda p: (-file_score(p, parsed[p]), p))


def top(items: Iterable[T], n: int, key: Callable[[T], Any] = None) -> Tuple[List[T], int]:
    """The n best items (by key, descending, if given) and how many were left out."""
    items = list(items)
    if key:
        items = sorted(items, key=key, reverse=True)
    return items[:n], max(0, len(items) - n)


def more(left_out: int, what: str) -> str:
    return f"\n(... and {left_out} more {what} not shown)" if left_out else ""


def folder_overview(paths: Iterable[str], depth: int = 2, n: int = 25) -> str:
    """'agents/ (12 files)' style lines: the shape of a big repo in a few lines."""
    def folder(path: str) -> str:
        parts = path.replace("\\", "/").split("/")
        return "/".join(parts[:min(depth, len(parts) - 1)]) or "(root)"
    counts = Counter(folder(p) for p in paths)
    shown, left = top(counts.items(), n, key=lambda kv: kv[1])
    return "\n".join(f"- {d}{'' if d == '(root)' else '/'} ({c} files)" for d, c in shown) \
        + more(left, "folders")


def top_dependencies(parsed: Dict[str, Any], n: int = 15) -> List[str]:
    """Most-imported modules across the repo (by number of files importing them)."""
    counts = Counter()
    for data in parsed.values():
        if isinstance(data, dict):
            counts.update({(i.get("module") or "").split(".")[0] for i in data.get("imports", []) if i.get("module")})
    return [m for m, _ in counts.most_common(n) if m]
