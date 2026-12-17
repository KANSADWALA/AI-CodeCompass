import sqlite3

from core.memory import MAX_REPOS, MemoryStore, repo_id


def store(tmp_path):
    return MemoryStore(str(tmp_path / "m.db"))


def test_repo_roundtrip_and_latest(tmp_path):
    m = store(tmp_path)
    a = m.save_repo({"a.py": "x"}, {"a.py": {}}, "A")
    b = m.save_repo({"b.py": "y"}, {}, "B")
    assert m.load_repo()["repo_id"] == b and m.load_repo(a)["code_files"] == {"a.py": "x"}
    assert m.save_repo({"a.py": "x"}, {}, None) == a and m.load_repo(a)["label"] == "A"   # label kept
    assert repo_id({"a.py": "x"}) != repo_id({"a.py": "x "})


def test_prune_keeps_recent(tmp_path):
    m = store(tmp_path)
    ids = [m.save_repo({f"{i}.py": str(i)}, {}, str(i)) for i in range(MAX_REPOS + 3)]
    kept = {r["repo_id"] for r in m.list_repos()}
    assert len(kept) == MAX_REPOS and ids[0] not in kept and ids[-1] in kept


def test_history_is_bounded(tmp_path):
    m = store(tmp_path)
    rid = m.save_repo({"a.py": "x"}, {})
    cid = m.conversation(None, rid)
    for i in range(10):
        m.add_turn(cid, f"q{i}", "a" * 5000, {})
    ctx = m.history_context(cid)
    assert "q9" in ctx and "q6" not in ctx and len(ctx) < 4000
    assert m.conversation(cid, rid) == cid and m.conversation(cid, "other-repo") != cid   # scoped to repo


def test_update_file_moves_history(tmp_path):
    m = store(tmp_path)
    rid = m.save_repo({"a.py": "x"}, {}, "A")
    cid = m.conversation(None, rid)
    new = m.update_file(rid, "a.py", "x = 2", {"a.py": {"functions": []}})
    assert new != rid and m.conversation_repo(cid) == new and m.load_repo(rid) is None
    assert m.load_repo(new)["code_files"]["a.py"] == "x = 2"


def test_disabled_by_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CODECOMPASS_MEMORY", "off")
    m = store(tmp_path)
    assert not m.enabled and m.save_repo({"a.py": "x"}, {}) and m.load_repo() is None
    assert m.conversation(None, "r") is None and m.history_context(None) is None


def test_broken_database_disables_memory(tmp_path):
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"this is not sqlite" * 100)
    m = MemoryStore(str(bad))
    assert not m.enabled and m.load_repo() is None and m.list_repos() == []


def test_corrupt_row_is_ignored(tmp_path):
    m = store(tmp_path)
    rid = m.save_repo({"a.py": "x"}, {})
    with sqlite3.connect(tmp_path / "m.db") as c:
        c.execute("UPDATE repos SET files='{broken' WHERE id=?", (rid,))
    assert m.load_repo(rid) is None


def test_trend(tmp_path):
    m = store(tmp_path)
    f1 = [{"tool": "ruff", "rule": "F401", "file": "a.py", "line": 1, "message": "os unused"}]
    f2 = [{"tool": "ruff", "rule": "F821", "file": "a.py", "line": 3, "message": "y undefined"}]
    r1 = m.save_repo({"a.py": "1"}, {}, "L")
    assert m.findings_trend("L", r1, f1) is None
    m.record_run(r1, "refactor", f1)
    r2 = m.save_repo({"a.py": "2"}, {}, "L")
    t = m.findings_trend("L", r2, f2 + [dict(f1[0], line=9)])   # same finding on a moved line is not "new"
    assert t["fixed_count"] == 0 and t["new_count"] == 1 and t["new"][0]["rule"] == "F821"


def test_finding_key_ignores_numbers():
    from core.memory import finding_key
    a = {"tool": "radon", "rule": "CC-D", "file": "a.py", "line": 3, "message": "f has complexity 22 (line 3)"}
    assert finding_key(a) == finding_key(dict(a, line=9, message="f has complexity 23 (line 9)"))
    assert finding_key(a) != finding_key(dict(a, message="g has complexity 22 (line 3)"))


def test_default_path_is_in_project(monkeypatch):
    from core import memory
    monkeypatch.delenv("CODECOMPASS_DB", raising=False)
    monkeypatch.setenv("CODECOMPASS_MEMORY", "off")   # don't create the file
    assert MemoryStore().path == str(memory.PROJECT_ROOT / "data" / "codecompass.db")


def test_turn_order_with_same_timestamp(tmp_path, monkeypatch):
    m = store(tmp_path)
    cid = m.conversation(None, m.save_repo({"a.py": "x"}, {}))
    monkeypatch.setattr("core.memory.time.time", lambda: 1000.0)
    for i in range(3):
        m.add_turn(cid, f"q{i}", f"a{i}", {})
    assert [x["content"] for x in m.messages(cid)] == ["q0", "a0", "q1", "a1", "q2", "a2"]


def test_pruned_repo_drops_its_conversations(tmp_path):
    m = store(tmp_path)
    first = m.save_repo({"0.py": "0"}, {})
    cid = m.conversation(None, first)
    m.add_turn(cid, "q", "a", {})
    for i in range(1, MAX_REPOS + 1):
        m.save_repo({f"{i}.py": str(i)}, {})
    assert m.conversation_repo(cid) is None and m.messages(cid) == []


def test_latest_repo_with_frozen_clock(tmp_path, monkeypatch):
    import core.memory as mem
    monkeypatch.setattr(mem.time, "time", lambda: 1000.0)   # same tick for every save, like Windows' coarse clock
    m = store(tmp_path)
    m.save_repo({"a.py": "x"}, {}, "A")
    b = m.save_repo({"b.py": "y"}, {}, "B")
    assert m.load_repo()["repo_id"] == b
    a = m.save_repo({"a.py": "x"}, {}, None)                # re-saving makes it the latest again
    assert m.load_repo()["repo_id"] == a
