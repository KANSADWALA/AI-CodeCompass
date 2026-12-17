"""Long-term memory in a local SQLite file: analyzed repos, Q&A conversations and per-repo run history.

What it buys:
- follow-up questions keep the conversation ("and where is it called?" knows what "it" is);
- /question still works after the API restarts;
- a refactor run reports what changed since the previous run of the same repo (fixed / new findings).

Everything stays on this machine (the code you analyze is stored in the file). Set CODECOMPASS_MEMORY=off to
disable it. A broken or locked database disables memory instead of breaking the app.
"""
import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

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


def repo_id(code_files: Dict[str, str]) -> str:
    """Same files -> same id, so re-analyzing a repo reuses its memory."""
    h = hashlib.sha256()
    for path in sorted(code_files):
        h.update(path.encode("utf-8", "replace") + b"\0" + code_files[path].encode("utf-8", "replace") + b"\0")
    return h.hexdigest()[:16]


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
            self._conn.commit()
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

    def save_repo(self, code_files: Dict[str, str], parsed_code: Dict[str, Any], label: Optional[str] = None) -> str:
        rid = repo_id(code_files)
        # MAX(...): Windows' clock ticks every ~15 ms, so keep "updated" strictly increasing or "latest" is a coin flip
        self._exec("INSERT INTO repos(id, label, files, parsed, updated) "
                   "VALUES (?,?,?,?, MAX(?, COALESCE((SELECT MAX(updated) FROM repos), 0) + 1e-6)) "
                   "ON CONFLICT(id) DO UPDATE SET label=COALESCE(excluded.label, repos.label), "
                   "parsed=excluded.parsed, updated=excluded.updated",
                   (rid, label, json.dumps(code_files), json.dumps(parsed_code), time.time()))
        self._prune()
        return rid

    def load_repo(self, rid: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """A repo by id, or the most recently analyzed one."""
        rows = self._exec("SELECT id, label, files, parsed FROM repos WHERE id=?", (rid,)) if rid else \
            self._exec("SELECT id, label, files, parsed FROM repos ORDER BY updated DESC LIMIT 1")
        if not rows:
            return None
        rid, label, files, parsed = rows[0]
        try:
            return {"repo_id": rid, "label": label, "code_files": json.loads(files), "parsed_code": json.loads(parsed)}
        except ValueError:
            logger.warning(f"Stored repo {rid} is corrupt; ignoring it")
            return None

    def list_repos(self) -> List[Dict[str, Any]]:
        rows = self._exec("SELECT r.id, r.label, r.updated, "
                          "(SELECT COUNT(*) FROM conversations c WHERE c.repo_id = r.id) "
                          "FROM repos r ORDER BY r.updated DESC")
        return [{"repo_id": r[0], "label": r[1], "updated": r[2], "conversations": r[3]} for r in rows]

    def update_file(self, rid: str, path: str, content: str, parsed: Dict[str, Any]) -> Optional[str]:
        """After an applied fix: store the new version as the current state; returns the new repo id."""
        repo = self.load_repo(rid)
        if not repo:
            return None
        repo["code_files"][path] = content
        repo["parsed_code"].update(parsed)
        new_id = self.save_repo(repo["code_files"], repo["parsed_code"], repo["label"])
        if new_id != rid:  # keep the conversations and run history with the edited repo
            self._exec("UPDATE conversations SET repo_id=? WHERE repo_id=?", (new_id, rid))
            self._exec("UPDATE runs SET repo_id=? WHERE repo_id=?", (new_id, rid))
            self._exec("DELETE FROM repos WHERE id=?", (rid,))
        return new_id

    def _prune(self):
        old = [r[0] for r in self._exec("SELECT id FROM repos ORDER BY updated DESC LIMIT -1 OFFSET ?", (MAX_REPOS,))]
        for rid in old:
            self._exec("DELETE FROM messages WHERE conversation_id IN (SELECT id FROM conversations WHERE repo_id=?)",
                       (rid,))
            self._exec("DELETE FROM conversations WHERE repo_id=?", (rid,))
            self._exec("DELETE FROM runs WHERE repo_id=?", (rid,))
            self._exec("DELETE FROM repos WHERE id=?", (rid,))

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
