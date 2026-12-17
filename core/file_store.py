"""A repository's files on disk, read on demand: what lets a repo be bigger than RAM.

One SQLite file per analyzed repo holds every source file and, once parsed, its parser output. `FileStore`
is a read-only `Mapping[str, str]` (path -> content), so agents written against a plain dict work unchanged,
but a file is only read when someone asks for it, and iterating `items()` streams. Code-search engines
(Sourcegraph's zoekt, GitHub's Blackbird) keep repos in on-disk shards for the same reason.
"""
import hashlib
import json
import os
import sqlite3
import tempfile
import threading
import uuid
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_FILES = 64          # recently read files kept in memory
STREAM_BATCH = 500        # rows per query when streaming

# Fixed statements per column (no SQL built from strings)
STREAM_SQL = {col: f"SELECT path, {col} FROM files WHERE path > ? ORDER BY path LIMIT ?"  # nosec B608
              for col in ("content", "parsed")}
SCHEMA = "CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, content TEXT NOT NULL, parsed TEXT)"


def store_dir() -> Path:
    """Where stores live: next to the memory DB, or a temp folder when memory is off (nothing to prune them)."""
    if os.getenv("CODECOMPASS_MEMORY", "on").lower() in ("off", "0", "false", "no"):
        return Path(tempfile.gettempdir()) / "codecompass-repos"
    db = os.getenv("CODECOMPASS_DB")
    base = Path(db).parent if db and db != ":memory:" else PROJECT_ROOT / "data"
    return Path(os.getenv("CODECOMPASS_STORE_DIR") or base / "repos")


def repo_id(items: Iterable[Tuple[str, str]]) -> str:
    """Same files -> same id. Takes (path, content) pairs sorted by path, so a store can stream them."""
    h = hashlib.sha256()
    for path, content in items:
        h.update(path.encode("utf-8", "replace") + b"\0" + content.encode("utf-8", "replace") + b"\0")
    return h.hexdigest()[:16]


class _Db:
    """One connection per store file, shared by its views; sqlite3 objects aren't safe across threads alone."""

    def __init__(self, path: str):
        self.path = path
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self.conn.execute(SCHEMA)
        self.lock = threading.Lock()

    def query(self, sql: str, args: tuple = ()) -> List[tuple]:
        with self.lock:
            return self.conn.execute(sql, args).fetchall()

    def write(self, sql: str, rows) -> None:
        with self.lock:
            self.conn.executemany(sql, rows)
            self.conn.commit()


_dbs: Dict[str, _Db] = {}   # one connection per store file, so deleting it can close that connection first
_dbs_lock = threading.Lock()


def _db_for(path: str) -> _Db:
    key = os.path.abspath(path)
    with _dbs_lock:
        if key not in _dbs:
            _dbs[key] = _Db(path)
        return _dbs[key]


def delete_store(path: str) -> bool:
    """Close a store's connection and delete its file. False if it couldn't be deleted (in use)."""
    with _dbs_lock:
        db = _dbs.pop(os.path.abspath(path), None)
    if db:
        with db.lock:
            db.conn.close()
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError:
        return False
    for extra in (path + "-journal", path + "-wal", path + "-shm"):
        try:
            os.remove(extra)
        except OSError:
            pass
    return True


class FileStore(Mapping):
    """path -> content, on disk. `view(paths)` gives a filtered store over the same file without copying."""

    def __init__(self, path: str, paths: Optional[Iterable[str]] = None, _db: Optional[_Db] = None):
        self._db = _db or _db_for(path)
        self.path = path
        self._paths = sorted(paths) if paths is not None else [r[0] for r in self._db.query(
            "SELECT path FROM files ORDER BY path")]
        self._set = set(self._paths)
        self._cache: "OrderedDict[str, str]" = OrderedDict()
        self._repo_id: Optional[str] = None

    @classmethod
    def create(cls, files: Optional[Dict[str, str]] = None) -> "FileStore":
        """A new, empty store file (filled with `files` if given)."""
        folder = store_dir()
        folder.mkdir(parents=True, exist_ok=True)
        store = cls(str(folder / f"{uuid.uuid4().hex}.sqlite"), paths=[])
        if files:
            store.add_many(files.items())
        return store

    # ---------- writing ----------

    def add_many(self, items: Iterable[Tuple[str, str]]) -> None:
        batch = []
        for path, content in items:
            batch.append((path, content))
            if len(batch) >= STREAM_BATCH:
                self._insert(batch)
                batch = []
        if batch:
            self._insert(batch)

    def _insert(self, rows: List[Tuple[str, str]]) -> None:
        self._db.write("INSERT INTO files(path, content) VALUES (?, ?) "
                       "ON CONFLICT(path) DO UPDATE SET content=excluded.content, parsed=NULL", rows)
        new = [p for p, _ in rows if p not in self._set]
        if new:
            self._set.update(new)
            self._paths = sorted(self._set)
        for p, _ in rows:
            self._cache.pop(p, None)
        self._repo_id = None

    def put(self, path: str, content: str, parsed: Optional[Dict[str, Any]] = None) -> None:
        """Replace one file (an applied fix); its parse result goes with it."""
        self._insert([(path, content)])
        if parsed is not None:
            self.set_parsed({path: parsed})

    def set_parsed(self, parsed: Dict[str, Any]) -> None:
        self._db.write("UPDATE files SET parsed=? WHERE path=?",
                       [(json.dumps(v), k) for k, v in parsed.items()])

    # ---------- reading ----------

    def __getitem__(self, path: str) -> str:
        if path not in self._set:
            raise KeyError(path)
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        rows = self._db.query("SELECT content FROM files WHERE path=?", (path,))
        if not rows:
            raise KeyError(path)
        self._cache[path] = rows[0][0]
        if len(self._cache) > CACHE_FILES:
            self._cache.popitem(last=False)
        return rows[0][0]

    def __iter__(self) -> Iterator[str]:
        return iter(self._paths)

    def __len__(self) -> int:
        return len(self._paths)

    def __contains__(self, path) -> bool:
        return path in self._set

    def items(self) -> Iterator[Tuple[str, str]]:  # type: ignore[override]
        """Streams in path order, a batch at a time, instead of one query per file."""
        return self._stream("content")

    def values(self) -> Iterator[str]:  # type: ignore[override]
        return (content for _, content in self.items())

    def _stream(self, column: str) -> Iterator[Tuple[str, Any]]:
        """Rows in path order from `column` ('content' or 'parsed'), a batch per query."""
        last = ""
        while True:
            rows = self._db.query(STREAM_SQL[column],
                                  (last, STREAM_BATCH))
            if not rows:
                return
            for path, value in rows:
                if path in self._set:
                    yield path, value
            last = rows[-1][0]

    def view(self, paths: Iterable[str]) -> "FileStore":
        """The same store, limited to `paths` (filters such as max_files or include_tests)."""
        return FileStore(self.path, [p for p in paths if p in self._set], _db=self._db)

    def is_whole(self) -> bool:
        """True unless this is a filtered view."""
        return len(self) == self._db.query("SELECT COUNT(*) FROM files")[0][0]

    @property
    def parsed(self) -> "ParsedView":
        return ParsedView(self)

    @property
    def repo_id(self) -> str:
        if self._repo_id is None:
            self._repo_id = repo_id(self.items())
        return self._repo_id

    def size_bytes(self) -> int:
        return sum(r[0] for r in self._db.query("SELECT COALESCE(SUM(LENGTH(content)), 0) FROM files"))

    def __repr__(self) -> str:
        return f"FileStore({self.path!r}, {len(self)} files)"


class ParsedView(Mapping):
    """path -> parser output for the parsed files of a store, read on demand like the files."""

    def __init__(self, store: FileStore):
        self._store = store

    def __getitem__(self, path: str) -> Dict[str, Any]:
        if path not in self._store:
            raise KeyError(path)
        rows = self._store._db.query("SELECT parsed FROM files WHERE path=?", (path,))
        if not rows or rows[0][0] is None:
            raise KeyError(path)
        return json.loads(rows[0][0])

    def _parsed_paths(self) -> List[str]:
        done = {r[0] for r in self._store._db.query("SELECT path FROM files WHERE parsed IS NOT NULL")}
        return [p for p in self._store if p in done]

    def __iter__(self) -> Iterator[str]:
        return iter(self._parsed_paths())

    def __len__(self) -> int:
        return len(self._parsed_paths())

    def items(self) -> Iterator[Tuple[str, Dict[str, Any]]]:  # type: ignore[override]
        return ((p, json.loads(v)) for p, v in self._store._stream("parsed") if v is not None)

    def values(self) -> Iterator[Dict[str, Any]]:  # type: ignore[override]
        return (v for _, v in self.items())

    def missing(self) -> List[str]:
        """Files of the store not parsed yet."""
        done = set(self._parsed_paths())
        return [p for p in self._store if p not in done]
