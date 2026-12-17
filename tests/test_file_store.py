import json

from core.file_store import FileStore, repo_id
from core.graph_workflow import filter_files
from core.memory import MemoryStore
from core.memory import repo_id as memory_repo_id

FILES = {"b.py": "y = 2\n", "a.py": "x = 1\n", "tests/test_a.py": "def test(): pass\n"}


def test_store_is_a_read_only_mapping():
    s = FileStore.create(FILES)
    assert s == FILES and FILES == s and list(s) == sorted(FILES) and len(s) == 3
    assert s["a.py"] == "x = 1\n" and "zz.py" not in s and s.get("zz.py") is None
    assert list(s.items()) == sorted(FILES.items())
    assert s.repo_id == memory_repo_id(FILES) == repo_id(sorted(FILES.items()))   # same id as the dict


def test_views_filter_without_copying():
    s = FileStore.create(FILES)
    v = filter_files(s, None, include_tests=False, max_files=None)
    assert isinstance(v, FileStore) and list(v) == ["a.py", "b.py"] and v.path == s.path
    assert not v.is_whole() and s.is_whole()
    assert filter_files(s, [".py"], True, 1) == {"a.py": "x = 1\n"}


def test_parsed_results_live_with_the_files():
    s = FileStore.create(FILES)
    assert s.parsed.missing() == sorted(FILES) and dict(s.parsed) == {}
    s.set_parsed({"a.py": {"functions": [], "lines": 1}})
    assert dict(s.parsed) == {"a.py": {"functions": [], "lines": 1}} and "b.py" in s.parsed.missing()
    old = s.repo_id
    s.put("a.py", "x = 3\n")                      # a fix: content changes, its stale parse is dropped
    assert s["a.py"] == "x = 3\n" and "a.py" in s.parsed.missing() and s.repo_id != old


def test_streaming_crosses_batches(monkeypatch):
    import core.file_store as fs
    monkeypatch.setattr(fs, "STREAM_BATCH", 3)
    files = {f"f{i:02}.py": str(i) for i in range(10)}
    s = FileStore.create(files)
    assert dict(s.items()) == files and dict(s.view(["f01.py", "f09.py"]).items()) == {"f01.py": "1", "f09.py": "9"}


def test_memory_references_store_and_reloads_views(tmp_path):
    m = MemoryStore(str(tmp_path / "m.db"))
    s = FileStore.create(FILES)
    s.set_parsed({"a.py": {"lines": 1}})
    view = s.view(["a.py", "b.py"])
    rid = m.save_repo(view, view.parsed, "repo")
    row = m._exec("SELECT files, store FROM repos WHERE id=?", (rid,))[0]
    assert json.loads(row[0]) == ["a.py", "b.py"] and row[1] == s.path      # paths only, no contents
    back = m.load_repo(rid)
    assert isinstance(back["code_files"], FileStore) and list(back["code_files"]) == ["a.py", "b.py"]
    assert dict(back["parsed_code"]) == {"a.py": {"lines": 1}}


def test_fix_on_store_rekeys_memory(tmp_path):
    m = MemoryStore(str(tmp_path / "m.db"))
    s = FileStore.create(FILES)
    rid = m.save_repo(s, s.parsed, "repo")
    cid = m.conversation(None, rid)
    new = m.update_file(rid, "a.py", "x = 9\n", {"a.py": {"lines": 1}})
    assert new != rid and m.load_repo(rid) is None and m.load_repo(new)["code_files"]["a.py"] == "x = 9\n"
    assert m.conversation_repo(cid) == new


def test_store_files_are_cleaned_up(tmp_path, monkeypatch):
    import os
    import core.memory as mem
    m = MemoryStore(str(tmp_path / "m.db"))
    first = FileStore.create(FILES)
    m.save_repo(first, first.parsed, "repo")
    second = FileStore.create(FILES)                  # same repo fetched again: the old copy goes
    first._db.conn.close()
    m.save_repo(second, second.parsed, "repo")
    assert not os.path.exists(first.path) and os.path.exists(second.path)
    monkeypatch.setattr(mem, "MAX_REPOS", 1)
    other = FileStore.create({"z.py": "z"})
    second._db.conn.close()
    m.save_repo(other, other.parsed, "other")          # pruned repo: its store goes too
    assert not os.path.exists(second.path)
    orphan = FileStore.create({"o.py": "o"})
    orphan._db.conn.close()
    MemoryStore(str(tmp_path / "m.db"))._sweep_stores(min_age_s=0)   # unreferenced files swept at startup
    assert not os.path.exists(orphan.path) and os.path.exists(other.path)
