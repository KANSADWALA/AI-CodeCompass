"""Long-term memory in a local SQLite file: analyzed repos, Q&A conversations and per-repo run history.

What it buys:
- follow-up questions keep the conversation ("and where is it called?" knows what "it" is);
- /question still works after the API restarts;
- a refactor run reports what changed since the previous run of the same repo (fixed / new findings).

Everything stays on this machine (the code you analyze is stored in the file). Set CODECOMPASS_MEMORY=off to
disable it. A broken or locked database disables memory instead of breaking the app.
"""
import json
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from core.file_store import FileStore, delete_store, store_dir
from core.file_store import repo_id as _repo_id

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_REPOS = 20                 # oldest repos (and their conversations/runs) are pruned beyond this
MAX_RUNS_PER_REPO = 50
HISTORY_TURNS = 3              # question/answer pairs sent back to the agent as context
HISTORY_ANSWER_CHARS = 800

SCHEMA = """
CREATE TABLE IF NOT EXISTS repos (
    id TEXT PRIMARY KEY, label TEXT, files TEXT NOT NULL, parsed TEXT NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY, repo_id TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
    conversation_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, meta TEXT, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
    repo_id TEXT NOT NULL, task_type TEXT NOT NULL, findings TEXT, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS messages_conv ON messages(conversation_id, created);
CREATE INDEX IF NOT EXISTS runs_repo ON runs(repo_id, task_type, created);
"""


def repo_id(code_files: Mapping[str, str]) -> str:
    """Same files -> same id, so re-analyzing a repo reuses its memory. A FileStore hashes itself, streaming."""
    if isinstance(code_files, FileStore):
        return code_files.repo_id
    return _repo_id((p, code_files[p]) for p in sorted(code_files))


def _remove_store(path: str) -> bool:
    return delete_store(path)  # False if still open elsewhere (Windows): the next sweep gets it


def finding_key(f: Dict[str, Any]) -> str:
    # Lines move when code above changes, and numbers in messages change too ("complexity 22" -> "23"),
    # so a finding is identified by tool, rule, file and its message without digits
    return f"{f.get('tool')}|{f.get('rule')}|{f.get('file')}|{re.sub(r'[0-9]+', '#', str(f.get('message')))}"


class MemoryStore:
    def __init__(self, path: Optional[str] = None):
        self.enabled = os.getenv("CODECOMPASS_MEMORY", "on").lower() not in ("off", "0", "false", "no")
        # Default next to the project, not the current directory, so every launch finds the same file
        self.path = path or os.getenv("CODECOMPASS_DB") or str(PROJECT_ROOT / "data" / "codecompass.db")
        self._lock = threading.Lock()
        if not self.enabled:
            return
        try:
            if self.path != ":memory:":
                Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=10)
            self._conn.executescript(SCHEMA)
            if "store" not in {r[1] for r in self._conn.execute("PRAGMA table_info(repos)")}:
                self._conn.execute("ALTER TABLE repos ADD COLUMN store TEXT")  # DBs made before file stores
            self._conn.commit()
            self._sweep_stores()
        except sqlite3.Error as e:
            logger.error(f"Memory disabled: cannot open {self.path} ({e})")
            self.enabled = False

    def _exec(self, sql: str, args: tuple = (), many: bool = False):
        """Run one statement under the lock; on database errors log and disable memory instead of raising."""
        if not self.enabled:
            return []
        try:
            with self._lock:
                cur = self._conn.executemany(sql, args) if many else self._conn.execute(sql, args)
                rows = cur.fetchall()
                self._conn.commit()
                return rows
        except sqlite3.Error as e:
            logger.error(f"Memory error, disabling memory: {e}")
            self.enabled = False
            return []

    # ---------- repos ----------

    def save_repo(self, code_files: Mapping[str, str], parsed_code: Mapping[str, Any],
                  label: Optional[str] = None) -> str:
        """Remember a repo. A FileStore is referenced by its file (nothing is copied); a dict is stored inline."""
        rid = repo_id(code_files)
        if isinstance(code_files, FileStore):
            # A filtered view (max_files, no tests...) keeps its path list so it reloads as the same view
            store, parsed = code_files.path, ""
            files = "" if code_files.is_whole() else json.dumps(list(code_files))
            old = self._exec("SELECT store FROM repos WHERE id=?", (rid,))
        else:
            store, files, parsed, old = None, json.dumps(code_files), json.dumps(dict(parsed_code)), []
        # MAX(...): Windows' clock ticks every ~15 ms, so keep "updated" strictly increasing or "latest" is a coin flip
        self._exec("INSERT INTO repos(id, label, files, parsed, store, updated) "
                   "VALUES (?,?,?,?,?, MAX(?, COALESCE((SELECT MAX(updated) FROM repos), 0) + 1e-6)) "
                   "ON CONFLICT(id) DO UPDATE SET label=COALESCE(excluded.label, repos.label), files=excluded.files, "
                   "parsed=excluded.parsed, store=excluded.store, updated=excluded.updated",
                   (rid, label, files, parsed, store, time.time()))
        if old and old[0][0] and old[0][0] != store:   # same repo analyzed again: the older copy is redundant
            self.drop_store(old[0][0])
        self._prune()
        return rid

    def load_repo(self, rid: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """A repo by id, or the most recently analyzed one."""
        rows = self._exec("SELECT id, label, files, parsed, store FROM repos WHERE id=?", (rid,)) if rid else \
            self._exec("SELECT id, label, files, parsed, store FROM repos ORDER BY updated DESC LIMIT 1")
        if not rows:
            return None
        rid, label, files, parsed, store = rows[0]
        try:
            if store:
                if not Path(store).exists():
                    logger.warning(f"Files of stored repo {rid} are gone ({store}); ignoring it")
                    return None
                fs = FileStore(store)
                fs = fs.view(json.loads(files)) if files else fs
                return {"repo_id": rid, "label": label, "code_files": fs, "parsed_code": fs.parsed}
            return {"repo_id": rid, "label": label, "code_files": json.loads(files), "parsed_code": json.loads(parsed)}
        except (ValueError, sqlite3.Error):
            logger.warning(f"Stored repo {rid} is corrupt; ignoring it")
            return None

    def list_repos(self) -> List[Dict[str, Any]]:
        rows = self._exec("SELECT r.id, r.label, r.updated, "
                          "(SELECT COUNT(*) FROM conversations c WHERE c.repo_id = r.id) "
                          "FROM repos r ORDER BY r.updated DESC")
        return [{"repo_id": r[0], "label": r[1], "updated": r[2], "conversations": r[3]} for r in rows]

    def update_file(self, rid: str, path: str, content: str, parsed: Dict[str, Any]) -> Optional[str]:
        """After an applied fix: store the new version as the current state; returns the new repo id.

        A disk-backed repo is edited in place (one row), not copied."""
        repo = self.load_repo(rid)
        if not repo:
            return None
        files = repo["code_files"]
        if isinstance(files, FileStore):
            files.put(path, content, parsed.get(path))
            new_id = files.repo_id
            self.rekey(rid, new_id, files.path)
        else:
            files[path] = content
            repo["parsed_code"].update(parsed)
            new_id = self.save_repo(files, repo["parsed_code"], repo["label"])
        if new_id != rid:  # keep the conversations and run history with the edited repo
            self._exec("UPDATE conversations SET repo_id=? WHERE repo_id=?", (new_id, rid))
            self._exec("UPDATE runs SET repo_id=? WHERE repo_id=?", (new_id, rid))
            self._exec("DELETE FROM repos WHERE id=?", (rid,))
        return new_id

    def rekey(self, rid: str, new_id: str, store_path: str) -> None:
        """A disk-backed repo was edited in place: move its row, conversations and runs to the new id."""
        if new_id == rid:
            return
        # The edit can make it identical to another remembered repo: this one wins
        other = self._exec("SELECT store FROM repos WHERE id=?", (new_id,))
        self._exec("DELETE FROM repos WHERE id=?", (new_id,))
        if other and other[0][0] and other[0][0] != store_path:
            self.drop_store(other[0][0])
        self._exec("UPDATE repos SET id=? WHERE id=?", (new_id, rid))
        self._exec("UPDATE conversations SET repo_id=? WHERE repo_id=?", (new_id, rid))
        self._exec("UPDATE runs SET repo_id=? WHERE repo_id=?", (new_id, rid))

    def _prune(self):
        # Only the old row: a newer view of the same copy keeps the file (drop_store checks)
        for rid, store in self._exec("SELECT id, store FROM repos ORDER BY updated DESC LIMIT -1 OFFSET ?",
                                     (MAX_REPOS,)):
            self._forget_rows(rid)
            if store:
                self.drop_store(store)

    def delete_repo(self, rid: str) -> bool:
        """Forget a repo: its stored files, conversations and run history. False if it wasn't remembered.

        Filtered views of the same copy (another max_files / include_tests) go with it: they share its files."""
        row = self._exec("SELECT store FROM repos WHERE id=?", (rid,))
        if not row:
            return False
        if row[0][0]:
            for (other,) in self._exec("SELECT id FROM repos WHERE store=? AND id<>?", (row[0][0], rid)):
                self._forget_rows(other)
        self._forget_rows(rid)
        if row[0][0]:
            self.drop_store(row[0][0])
        return True

    def _forget_rows(self, rid: str) -> None:
        self._exec("DELETE FROM messages WHERE conversation_id IN (SELECT id FROM conversations WHERE repo_id=?)",
                   (rid,))
        self._exec("DELETE FROM conversations WHERE repo_id=?", (rid,))
        self._exec("DELETE FROM runs WHERE repo_id=?", (rid,))
        self._exec("DELETE FROM repos WHERE id=?", (rid,))

    def delete_all(self) -> Dict[str, Any]:
        """Forget every repo and delete every store file, then shrink the database file."""
        before = self.storage()
        for repo in before["repos"]:
            self.delete_repo(repo["repo_id"])
        self._exec("DELETE FROM messages")  # conversations whose repo was already gone
        self._exec("DELETE FROM conversations")
        self._exec("DELETE FROM runs")
        left = [f["path"] for f in self.storage()["unused_files"] if not _remove_store(f["path"])]
        self._exec("VACUUM")
        return {"repos_deleted": len(before["repos"]), "bytes_freed": before["total_bytes"] - self.storage()["total_bytes"],
                "not_deleted": left}

    def storage(self) -> Dict[str, Any]:
        """What is kept on disk: each remembered repo (size, conversations, runs), unused store files, the DB."""
        repos, live = [], set()
        for rid, label, updated, store, inline, convs, runs in self._exec(
                "SELECT r.id, r.label, r.updated, r.store, LENGTH(r.files) + LENGTH(r.parsed), "
                "(SELECT COUNT(*) FROM conversations c WHERE c.repo_id = r.id), "
                "(SELECT COUNT(*) FROM runs u WHERE u.repo_id = r.id) FROM repos r ORDER BY r.updated DESC"):
            size = inline or 0
            if store:
                live.add(os.path.abspath(store))
                size = os.path.getsize(store) if os.path.exists(store) else 0
            repos.append({"repo_id": rid, "label": label, "updated": updated, "path": store or self.path,
                          "bytes": size, "conversations": convs, "runs": runs})
        folder = store_dir()
        unused = [{"path": str(f), "bytes": f.stat().st_size} for f in (folder.glob("*.sqlite") if folder.exists()
                  else []) if os.path.abspath(f) not in live]
        db_bytes = os.path.getsize(self.path) if self.enabled and self.path != ":memory:" and os.path.exists(
            self.path) else 0
        total = db_bytes + sum(r["bytes"] for r in repos if r["path"] != self.path) + sum(f["bytes"] for f in unused)
        return {"memory_enabled": self.enabled, "db_path": self.path, "db_bytes": db_bytes,
                "store_dir": str(folder), "repos": repos, "unused_files": unused, "total_bytes": total}

    def drop_store(self, path: str) -> bool:
        """Delete a store file unless a remembered repo (another view of it) still uses it."""
        if self._exec("SELECT 1 FROM repos WHERE store=? LIMIT 1", (path,)):
            return False
        return _remove_store(path)

    def _sweep_stores(self, min_age_s: float = 3600):
        """Delete store files no repo points to (failed runs, pruned repos whose file was still open)."""
        if self.path == ":memory:":
            return
        live = {Path(r[0]).resolve() for r in self._conn.execute("SELECT store FROM repos WHERE store IS NOT NULL")}
        folder = store_dir()
        for f in folder.glob("*.sqlite") if folder.exists() else []:
            if f.resolve() not in live and time.time() - f.stat().st_mtime >= min_age_s:
                _remove_store(str(f))

    # ---------- conversations ----------

    def conversation(self, conversation_id: Optional[str], rid: str) -> Optional[str]:
        """An existing conversation for this repo, or a new one. None if memory is off."""
        if not self.enabled:
            return None
        if conversation_id and self._exec("SELECT 1 FROM conversations WHERE id=? AND repo_id=?",
                                          (conversation_id, rid)):
            return conversation_id
        cid = uuid.uuid4().hex
        self._exec("INSERT INTO conversations(id, repo_id, created) VALUES (?,?,?)", (cid, rid, time.time()))
        return cid

    def conversation_repo(self, conversation_id: str) -> Optional[str]:
        rows = self._exec("SELECT repo_id FROM conversations WHERE id=?", (conversation_id,))
        return rows[0][0] if rows else None

    def add_turn(self, conversation_id: Optional[str], question: str, answer: str, meta: Dict[str, Any]):
        if not conversation_id:
            return
        now = time.time()
        self._exec("INSERT INTO messages(conversation_id, role, content, meta, created) VALUES (?,?,?,?,?)",
                   [(conversation_id, "user", question, None, now),
                    (conversation_id, "assistant", answer, json.dumps(meta), now)], many=True)

    def messages(self, conversation_id: str) -> List[Dict[str, Any]]:
        rows = self._exec("SELECT role, content, meta, created FROM messages WHERE conversation_id=? "
                          "ORDER BY rowid", (conversation_id,))
        return [{"role": r[0], "content": r[1], "meta": json.loads(r[2]) if r[2] else {}, "created": r[3]}
                for r in rows]

    def history_context(self, conversation_id: Optional[str]) -> Optional[str]:
        """The last few turns as plain text for the agent, so follow-ups can refer back."""
        if not conversation_id:
            return None
        msgs = self.messages(conversation_id)[-2 * HISTORY_TURNS:]
        if not msgs:
            return None
        lines = []
        for m in msgs:
            text = m["content"] if m["role"] == "user" else m["content"][:HISTORY_ANSWER_CHARS]
            lines.append(f"{'User' if m['role'] == 'user' else 'You'}: {text}")
        return ("Earlier in this conversation (use it to resolve references like 'it' or 'that function'; "
                "re-check code facts with the tools):\n" + "\n".join(lines))

    # ---------- run history ----------

    def record_run(self, rid: str, task_type: str, findings: Optional[List[Dict[str, Any]]] = None):
        self._exec("INSERT INTO runs(repo_id, task_type, findings, created) VALUES (?,?,?,?)",
                   (rid, task_type, json.dumps(findings) if findings is not None else None, time.time()))
        self._exec("DELETE FROM runs WHERE rowid IN (SELECT rowid FROM runs WHERE repo_id=? "
                   "ORDER BY created DESC, rowid DESC LIMIT -1 OFFSET ?)", (rid, MAX_RUNS_PER_REPO))

    def findings_trend(self, label: Optional[str], rid: str, findings: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Compare with the previous refactor run of the same repo (same label, e.g. URL), before recording this one.

        Matching is by label because editing the code changes the repo id."""
        rows = self._exec("SELECT r.findings, r.created FROM runs r JOIN repos p ON p.id = r.repo_id "
                          "WHERE r.task_type='refactor' AND r.findings IS NOT NULL AND (p.label=? OR p.id=?) "
                          "ORDER BY r.created DESC, r.rowid DESC LIMIT 1", (label, rid))
        if not rows:
            return None
        try:
            previous = json.loads(rows[0][0])
        except ValueError:
            return None
        before, now = {finding_key(f) for f in previous}, {finding_key(f) for f in findings}
        return {"previous_run": rows[0][1], "previous_total": len(previous), "total": len(findings),
                "fixed": [f for f in previous if finding_key(f) not in now][:50],
                "new": [f for f in findings if finding_key(f) not in before][:50],
                "fixed_count": len(before - now), "new_count": len(now - before)}
