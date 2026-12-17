import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv
from streamlit_option_menu import option_menu

load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"   # run summaries written by this UI
REQUEST_TIMEOUT = 3600  # seconds; a refactor of a very big repo on a local model can take tens of minutes

TASKS = {
    "auto": ("🗺️", "Auto", "Describe what you want; a planner picks and runs the steps"),
    "summary": ("📝", "Summary", "What the project is, how it's organized, its stack"),
    "qa": ("❓", "Q&A", "Ask a question; an agent searches and reads the code to answer, then checks its answer"),
    "docs": ("📄", "Docs", "README and API documentation drafted from the code"),
    "refactor": ("🛠️", "Refactor", "Static analysis (ruff, radon, bandit, vulture) plus a prioritized plan; "
                                  "fix findings one by one"),
}
SOURCES = {"url": "🌐 GitHub URL", "zip": "🗜️ Zip upload", "path": "📁 Local folder"}

st.set_page_config(page_title="AI CodeCompass", page_icon="🧭", layout="wide")


@st.cache_data(ttl=15, show_spinner=False)
def backend_health():
    """/health, cached briefly so every rerun doesn't hit the API. None if it's unreachable."""
    try:
        res = requests.get(f"{API_URL}/health", timeout=3)
        return res.json() if res.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None


def error_detail(res) -> str:
    if res.headers.get("content-type", "").startswith("application/json"):
        body = res.json()
        return str(body.get("detail") or body.get("result") or body)
    return res.text[:500]


def fmt_bytes(n) -> str:
    n = float(n or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:,.0f} {unit}" if unit == "B" else f"{n:,.1f} {unit}"
        n /= 1024


def get_storage():
    """/storage from the API, or None if it can't be reached."""
    try:
        res = requests.get(f"{API_URL}/storage", timeout=5)
        return res.json() if res.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None


def log_files():
    """Run summaries this UI wrote (logs/analysis_summary_*.json, logs/skipped_files_*.csv)."""
    if not LOG_DIR.exists():
        return []
    return sorted([*LOG_DIR.glob("analysis_summary_*.json"), *LOG_DIR.glob("skipped_files_*.csv")])


def remove_files(paths) -> int:
    removed = 0
    for p in paths:
        try:
            Path(p).unlink()
            removed += 1
        except OSError:
            pass
    return removed


def reset_results():
    st.session_state.update(results_cache={}, last_result=None, last_source=None, run_logs=[])
    st.session_state.pop("fix", None)


@st.dialog("Remove this repo's data?")
def confirm_remove_repo(rid, label, size, logs):
    st.markdown(f"This deletes what CodeCompass stored for **{label}** on this PC:")
    st.markdown(f"- its copy of the files and parse results ({size})\n- its Q&A conversations and run history")
    also_logs = st.checkbox(f"Also delete the {len(logs)} run summary file(s) in `{LOG_DIR}`", value=True,
                            disabled=not logs) if logs else False
    st.caption("The original repo or folder is never touched. You can analyze it again any time.")
    yes, no = st.columns(2)
    if yes.button("Delete", type="primary", use_container_width=True):
        try:
            res = requests.delete(f"{API_URL}/repos/{rid}", timeout=30)
        except requests.RequestException as e:
            st.error(f"Request failed: {e}")
            return
        if res.status_code not in (200, 404):
            st.error(f"Error {res.status_code}: {error_detail(res)}")
            return
        removed = remove_files(logs) if also_logs else 0
        reset_results()
        st.session_state["flash"] = f"Removed the stored data of {label}" + (
            f" and {removed} log file(s)." if removed else ".")
        st.rerun()
    if no.button("Cancel", use_container_width=True):
        st.rerun()


@st.dialog("Delete everything CodeCompass stored?")
def confirm_remove_all(info, logs):
    st.markdown(f"- **{len(info['repos'])}** remembered repo(s), their conversations and run history\n"
                f"- **{len(info['unused_files'])}** leftover repo copies\n"
                f"- **{len(logs)}** run summary file(s) in `{LOG_DIR}`")
    st.caption("Total about " + fmt_bytes(info["total_bytes"] + sum(Path(p).stat().st_size for p in logs))
               + ". Original repos and folders are never touched. This can't be undone.")
    yes, no = st.columns(2)
    if yes.button("Delete everything", type="primary", use_container_width=True):
        try:
            res = requests.delete(f"{API_URL}/storage", timeout=120)
        except requests.RequestException as e:
            st.error(f"Request failed: {e}")
            return
        if res.status_code != 200:
            st.error(f"Error {res.status_code}: {error_detail(res)}")
            return
        out = res.json()
        removed = remove_files(logs)
        reset_results()
        left = out.get("not_deleted") or []
        st.session_state["flash"] = (f"Deleted {out.get('repos_deleted', 0)} repo(s), freed "
                                     f"{fmt_bytes(out.get('bytes_freed', 0))}, removed {removed} log file(s)."
                                     + (f" {len(left)} file(s) were in use; they'll be removed on the next start."
                                        if left else ""))
        st.rerun()
    if no.button("Cancel", use_container_width=True):
        st.rerun()


for key, default in (("last_result", None), ("last_source", None), ("results_cache", {}), ("run_logs", [])):
    st.session_state.setdefault(key, default)


with st.sidebar:
    st.title("🧭 AI CodeCompass")
    st.caption("Agentic codebase assistant, running on local models")
    selected = option_menu(
        menu_title=None,
        options=["Analyze Repo", "Dashboard", "Storage", "About"],
        icons=["code-slash", "bar-chart", "hdd", "info-circle"],
        default_index=0,
    )
    health = backend_health()
    if health is None:
        st.error(f"Backend not reachable at {API_URL}. Start it with `python launcher.py`.")
    else:
        models = health.get("models") or {}
        if models.get("ollama") is False:
            st.warning("Backend is up, but Ollama isn't answering. Start Ollama.")
        elif models.get("llm_installed") is False or models.get("agent_installed") is False:
            missing = {models[k] for k in ("llm", "agent") if models.get(f"{k}_installed") is False}
            st.warning(f"Model not installed in Ollama: {', '.join(sorted(missing))}. Run `ollama pull "
                       f"{sorted(missing)[0]}` or set OLLAMA_MODEL in .env.")
        else:
            st.success("Backend connected")
        if models.get("llm"):
            agent = f" · Q&A agent: `{models['agent']}`" if models.get("agent") != models.get("llm") else ""
            st.caption(f"Model: `{models['llm']}`{agent}")
    last = st.session_state.last_result
    if isinstance(last, dict):
        st.markdown("---")
        st.caption(f"Current repo: **{last.get('_repo_label', '?')}** · {last.get('files_processed', 0):,} files")


def file_md5(file_obj) -> str:
    """MD5 of an uploaded file, to detect the same zip being reused."""
    return hashlib.md5(file_obj.getvalue(), usedforsecurity=False).hexdigest()


def render_result(data, key):
    """Render one analysis result. `key` keeps widget keys unique when several results are on screen."""
    meta = data.get("metadata") or {}
    stats = data.get("statistics") or {}
    icon, name, _ = TASKS.get(data.get("task_type"), ("📦", data.get("task_type", "Task"), ""))
    st.markdown(f"### {icon} {name}")
    when = data.get("_finished", "")
    st.caption(f"{data.get('_repo_label', '')} · {data.get('files_processed', 0):,} files · "
               f"{stats.get('total_functions', 0):,} functions · {stats.get('total_classes', 0):,} classes · "
               f"took {data.get('processing_time', 0):.0f}s" + (f" · {when}" if when else ""))

    plan = meta.get("plan") or {}
    if plan.get("steps"):
        results = dict(enumerate(meta.get("step_results", [])))
        with st.expander(f"🗺️ Plan: {' → '.join(s['task'] for s in plan['steps'])}"
                         + (" (keyword fallback)" if plan.get("source") == "fallback" else "")):
            for i, step in enumerate(plan["steps"]):
                r = results.get(i, {})
                mark = {"ok": "✅", "error": "❌"}.get(r.get("status"), "⏳")
                st.write(f"{mark} **{step['task']}**" + (f": {step['question']}" if step.get("question") else "")
                         + (f" ({r['seconds']}s)" if "seconds" in r else "")
                         + (f" — {r['error']}" if r.get("error") else ""))
            if plan.get("note"):
                st.caption(plan["note"])

    with st.container(border=True):
        st.markdown(data["result"])

    check = data.get("verification") or {}
    if check.get("status") in ("passed", "revised"):
        note = " after a revision" if check["status"] == "revised" else ""
        st.success(f"Self-check passed{note}: {check.get('checked', 0)} file, line and symbol references "
                   f"match the code.")
    elif check.get("status") == "failed":
        st.warning("Self-check found references that don't match the code. Treat these parts with care:\n\n"
                   + "\n".join(f"- {e}" for e in check.get("errors", [])))
    if check.get("warnings"):
        with st.expander(f"🔎 Self-check notes ({len(check['warnings'])})"):
            for w in check["warnings"]:
                st.write(f"• {w}")

    if data.get("sources"):
        with st.expander(f"📚 Sources ({len(data['sources'])})"):
            for src in data["sources"]:
                lines = f":{src['start_line']}" if src.get("start_line") else ""
                lines += f"-{src['end_line']}" if src.get("end_line") and src.get("end_line") != src.get(
                    "start_line") else ""
                st.write(f"• `{src.get('file_path')}{lines}`")

    if data.get("steps"):
        with st.expander(f"🤖 Agent steps ({len(data['steps'])} tool calls)"):
            for i, step in enumerate(data["steps"], 1):
                args = ", ".join(f"{k}={v!r}" for k, v in step.get("args", {}).items())
                st.markdown(f"**{i}. `{step['tool']}({args})`**")
                st.code(step.get("result_preview", ""), language="text")

    trend = (meta.get("memory") or {}).get("trend")
    if trend:
        when = datetime.fromtimestamp(trend["previous_run"]).strftime("%d %b %H:%M")
        st.info(f"📈 Since the last refactor run of this repo ({when}): {trend['previous_total']} → {trend['total']} "
                f"findings, {trend['fixed_count']} fixed, {trend['new_count']} new.")
        if trend["new"]:
            with st.expander(f"🆕 New findings ({trend['new_count']})"):
                for f in trend["new"]:
                    st.write(f"• [{f['severity']}] {f['file']}:{f['line']} {f['rule']}: {f['message']}")

    if data.get("findings") or meta.get("analyzers"):
        render_findings(data.get("findings") or [], meta.get("analyzers") or {}, key)

    cid = (meta.get("memory") or {}).get("conversation_id")
    if cid:
        render_followups(cid)

    skipped = meta.get("skipped_large_files") or []
    if skipped:
        with st.expander(f"📄 Skipped files ({len(skipped)})"):
            st.caption("Left out on purpose: too large, lock files, minified bundles or generated code.")
            st.dataframe(pd.DataFrame(skipped).rename(columns={"path": "File", "size_kb": "KB", "reason": "Reason"}),
                         use_container_width=True, hide_index=True)


def render_followups(cid):
    """Follow-up questions in the same conversation; the agent sees the earlier turns."""
    st.markdown("#### 💬 Follow-up questions")
    history = st.session_state.setdefault("followups", {}).setdefault(cid, [])
    for turn in history:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            st.markdown(turn["answer"])
    with st.form(f"followup_{cid}", clear_on_submit=True):
        question = st.text_input("Ask about this answer or the repo",
                                 placeholder="e.g. Where is that function called from?")
        asked = st.form_submit_button("Ask")
    if asked and question.strip():
        answer = stream_question(question.strip(), cid)
        if answer is not None:
            history.append({"question": question.strip(), "answer": answer})
            st.rerun()


STEP_LABELS = {
    "thinking": lambda e: f"🧠 Thinking (round {e['round']})",
    "tool_call": lambda e: f"🔧 `{e['tool']}({', '.join(f'{k}={v!r}' for k, v in e['args'].items())})`",
    "tool_result": lambda e: None,
    "check": lambda e: "✅ Self-check passed" if e["ok"] else
    f"⚠️ Self-check found {len(e['errors'])} problem(s)" + (", revising..." if e["revising"] else ""),
    "fallback": lambda e: f"↩️ Falling back to retrieval-only answer ({e['reason']})",
}


def stream_question(question, cid):
    """Ask via /question/stream and show each agent step as it happens. Returns the answer, or None on error."""
    with st.status("Working on it...", expanded=True) as status:
        try:
            with requests.post(f"{API_URL}/question/stream", timeout=REQUEST_TIMEOUT, stream=True,
                               json={"question": question, "conversation_id": cid}) as res:
                if res.status_code != 200:
                    status.update(label="Failed", state="error")
                    st.error(error_detail(res))
                    return None
                for line in res.iter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    if event["type"] == "answer":
                        status.update(label=f"Done: {len(event['steps'])} tool calls, "
                                            f"self-check {event['verification'].get('status', 'skipped')}",
                                      state="complete", expanded=False)
                        return event["answer"]
                    if event["type"] == "error":
                        status.update(label="Failed", state="error")
                        st.error(event["detail"])
                        return None
                    label = STEP_LABELS.get(event["type"], lambda e: None)(event)
                    if label:
                        st.markdown(label)
        except (requests.RequestException, ValueError) as e:
            status.update(label="Failed", state="error")
            st.error(f"Request failed: {e}")
            return None
    st.error("The answer stream ended early.")
    return None


def render_findings(findings, analyzers, key):
    """Static-analysis findings table with severity / tool filters."""
    with st.expander(f"🔬 Analyzer findings ({len(findings)})", expanded=bool(findings)):
        cols = st.columns(max(1, len(analyzers)))
        for col, (name, info) in zip(cols, analyzers.items(), strict=False):
            if info["status"] == "ok":
                col.metric(name, info.get("findings", 0))
            else:
                col.metric(name, info["status"], help=info.get("reason"))
        if not findings:
            st.write("No issues found by the analyzers.")
            return
        df = pd.DataFrame(findings)[["severity", "tool", "rule", "file", "line", "message"]]
        df["line"] = df["line"].astype("Int64")  # whole numbers, blank when a finding has no line
        col1, col2 = st.columns(2)
        sev = col1.multiselect("Severity", ["high", "medium", "low"], default=["high", "medium", "low"],
                               key=f"{key}_severity")
        tools = col2.multiselect("Tool", sorted(df["tool"].unique()), default=sorted(df["tool"].unique()),
                                 key=f"{key}_tool")
        view = df[df["severity"].isin(sev) & df["tool"].isin(tools)]
        st.dataframe(view, use_container_width=True, hide_index=True,
                     column_config={"line": st.column_config.NumberColumn(format="%d")})
        st.download_button("📥 Download findings (CSV)", view.to_csv(index=False).encode("utf-8"),
                           "findings.csv", key=f"{key}_download")
        # The original dicts, not DataFrame rows: pandas turns line numbers into floats (63.0) and None into NaN
        render_fix_panel([findings[i] for i in view.index], key)


def render_fix_panel(findings, key):
    """Fix-it agent: propose a patch for one finding, review the diff, then apply or reject it."""
    st.markdown("#### 🩹 Fix a finding")
    if not findings:
        st.caption("No findings match the filters.")
        return
    labels = [f"[{f['severity']}] {f['file']}" + (f":{f['line']}" if f.get("line") else "")
              + f" {f['rule']}: {str(f['message'])[:80]}" for f in findings]
    choice = st.selectbox("Finding", range(len(findings)), format_func=labels.__getitem__, key=f"{key}_fix_choice")
    note = st.text_input("Extra instructions (optional)", key=f"{key}_fix_note")
    state = st.session_state.setdefault("fix", {}).setdefault(key, {})
    if st.button("Propose fix", key=f"{key}_fix_propose"):
        state.pop("applied", None)
        with st.spinner("Writing and checking a patch..."):
            try:
                res = requests.post(f"{API_URL}/fix", timeout=REQUEST_TIMEOUT,
                                    json={"finding": findings[choice], "instruction": note})
            except requests.RequestException as e:
                st.error(f"Request failed: {e}")
                return
        state["proposal"] = res.json() if res.status_code == 200 else None
        if res.status_code != 200:
            st.error(error_detail(res))

    applied = state.get("applied")
    if applied:
        st.success(f"Applied to {applied['file']} in the analyzed copy (your files are unchanged). Download the "
                   f"patch and run `git apply codecompass_fix.patch` to apply it to your files. Re-run refactor "
                   f"to refresh the findings.")
        st.download_button("📥 Download patch", applied["patch"].encode("utf-8"), "codecompass_fix.patch",
                           key=f"{key}_fix_patch")
    proposal = state.get("proposal")
    if not proposal:
        return
    checks = proposal.get("checks") or {}
    st.caption(f"Proposed for {proposal['file']} (lines {proposal['region'][0]}-{proposal['region'][1]}) · "
               f"syntax {checks.get('syntax')} · {checks.get('changed_lines')} lines changed"
               + {True: " · finding resolved ✅", False: " · finding still reported ⚠️"}.get(
                   checks.get("finding_resolved"), ""))
    st.code(proposal["diff"], language="diff")
    st.caption("The checks confirm the code parses and adds no new analyzer findings. They can't prove behaviour "
               "is unchanged, so read the diff before applying.")
    col1, col2 = st.columns(2)
    if col1.button("✅ Apply", key=f"{key}_fix_apply"):
        res = requests.post(f"{API_URL}/fix/{proposal['id']}/apply", timeout=60)
        state["proposal"] = None
        if res.status_code == 200:
            body = res.json()
            state["applied"] = body
            last = st.session_state.get("last_result")
            if isinstance(last, dict) and body.get("repo_id"):  # re-runs use the fixed repo on the server
                last.setdefault("metadata", {})["repo_id"] = body["repo_id"]
            if isinstance(last, dict) and last.get("code_files"):  # small repos travel inline; keep the fix
                last["code_files"][body["file"]] = body["new_content"]
                (last.get("parsed_code") or {}).pop(body["file"], None)  # re-parsed on the next run
            st.rerun()
        else:
            st.error(error_detail(res))
    if col2.button("✖ Reject", key=f"{key}_fix_reject"):
        requests.delete(f"{API_URL}/fix/{proposal['id']}", timeout=60)
        state["proposal"] = None
        st.rerun()


def save_logs(data, task_type, repo_label):
    """Write a JSON summary (and skipped-file CSV) of the run to logs/; returns the files written."""
    now_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    LOG_DIR.mkdir(exist_ok=True)
    written = []
    metadata = data.get("metadata", {})
    skipped = metadata.get("skipped_large_files", [])
    if skipped:
        written.append(LOG_DIR / f"skipped_files_{now_str}.csv")
        pd.DataFrame(skipped).to_csv(written[-1], index=False)
    summary = {
        "task_type": task_type,
        "timestamp": datetime.now().isoformat(),
        "repo": repo_label,
        "files_processed": data.get("files_processed", 0),
        "statistics": data.get("statistics", {}),
        "metadata": {k: v for k, v in metadata.items() if k != "file_lines"},
    }
    written.append(LOG_DIR / f"analysis_summary_{task_type}_{now_str}.json")
    with open(written[-1], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return [str(p) for p in written]


def run_analysis(source, label, task_type, user_query, max_files, include_tests, repo_zip):
    """Call the API; returns the response or None (errors are shown)."""
    last = st.session_state.last_result
    options = {"task_type": task_type, "user_query": user_query if task_type in ("qa", "auto") else None,
               "max_files": max_files or None, "include_tests": include_tests}
    # Re-use the files already on the server only for the same source AND the same filters: a re-run on a
    # stored repo can only narrow it, so changed filters must fetch again
    same = isinstance(last, dict) and st.session_state.last_source == (source, max_files, include_tests)
    rid = (last.get("metadata") or {}).get("repo_id") if same else None
    try:
        if same and (rid or last.get("code_files")):
            repo = {"repo_id": rid} if rid else {"code_files": last["code_files"],
                                                 "parsed_code": last.get("parsed_code")}
            res = requests.post(f"{API_URL}/analyze", timeout=REQUEST_TIMEOUT,
                                json={**options, **repo, "label": label})
            if res.status_code == 200 and not res.json().get("success") and "analyze it again" in res.json().get(
                    "result", ""):
                same = False  # the server forgot it (pruned or restarted without memory): fetch again
        if not same or not (rid or last.get("code_files")):
            if source[0] == "zip":
                form = {k: str(v).lower() if isinstance(v, bool) else str(v)
                        for k, v in options.items() if v is not None}
                res = requests.post(f"{API_URL}/analyze-zip", timeout=REQUEST_TIMEOUT, data=form,
                                    files={"file": (repo_zip.name, repo_zip.getvalue(), "application/zip")})
            else:
                res = requests.post(f"{API_URL}/analyze", timeout=REQUEST_TIMEOUT,
                                    json={**options, ("repo_url" if source[0] == "url" else "repo_path"): source[1]})
    except requests.RequestException as e:
        st.error(f"Request failed: {e}")
        return None
    if res.status_code != 200:
        st.error(f"Error {res.status_code}: {error_detail(res)}")
        return None
    data = res.json()
    if not data.get("success"):
        st.error(data.get("result") or "Analysis failed")
        return None
    return data


def render_cleanup_prompt():
    """After results: offer to delete what was stored for this repo, so nothing piles up unnoticed."""
    last = st.session_state.last_result
    rid = (last.get("metadata") or {}).get("repo_id") if isinstance(last, dict) else None
    if not rid or rid in st.session_state.setdefault("kept_repos", set()):
        return
    info = get_storage()
    repo = next((r for r in (info or {}).get("repos", []) if r["repo_id"] == rid), None)
    if info is None or (repo is None and info.get("memory_enabled")):
        return  # nothing stored for it (or the API can't say)
    label = last.get("_repo_label", "this repo")
    size = fmt_bytes(repo["bytes"]) if repo else "a temporary copy"
    logs = [p for p in st.session_state.run_logs if Path(p).exists()]
    with st.container(border=True):
        st.markdown(f"**🗑️ Done with this repo?** A copy of its files and its history ({size}) is kept on this PC"
                    + (f", plus {len(logs)} run summary file(s)" if logs else "")
                    + " so follow-ups and re-runs are fast.")
        remove, keep, _ = st.columns([1, 1, 3])
        if remove.button("Remove its data", key="cleanup_remove", use_container_width=True):
            confirm_remove_repo(rid, label, size, logs)
        if keep.button("Keep it", key="cleanup_keep", use_container_width=True,
                       help="You can remove it later on the Storage page"):
            st.session_state.kept_repos.add(rid)
            st.rerun()


if "flash" in st.session_state:
    st.success(st.session_state.pop("flash"))

if selected == "Analyze Repo":
    st.title("🔍 Analyze a codebase")

    with st.container(border=True):
        kind = st.radio("Source", list(SOURCES), format_func=SOURCES.get, horizontal=True,
                        label_visibility="collapsed")
        repo_zip = None
        if kind == "url":
            value = st.text_input("GitHub repository URL", placeholder="https://github.com/owner/repo")
        elif kind == "zip":
            repo_zip = st.file_uploader("Zipped repository", type=["zip"])
            value = repo_zip.name if repo_zip else ""
        else:
            value = st.text_input("Folder on this computer", placeholder=r"D:\My Projects\some-repo",
                                  help="Read in place, nothing is uploaded. Fastest for big repos.")

        task_type = st.radio("Task", list(TASKS), horizontal=True,
                             format_func=lambda t: f"{TASKS[t][0]} {TASKS[t][1]}")
        st.caption(TASKS[task_type][2])
        user_query = ""
        if task_type in ("qa", "auto"):
            user_query = st.text_area("Your question" if task_type == "qa" else "What do you want?", height=90,
                                      placeholder="e.g. How is a request routed to its handler?" if task_type == "qa"
                                      else "e.g. Explain this repo and tell me what to fix first")
        with st.expander("Options"):
            col1, col2 = st.columns(2)
            max_files = col1.number_input("Max files (0 = all)", min_value=0, value=0,
                                          help="0 analyzes every file. A number gives a quick look at a huge repo.")
            include_tests = col2.checkbox("Include test files", value=True)
        submit = st.button("🚀 Run analysis", type="primary", use_container_width=True)

    if submit:
        value = (value or "").strip().strip('"')
        if not value:
            st.error({"url": "Enter a GitHub URL.", "zip": "Upload a zip.", "path": "Enter a folder."}[kind])
        elif task_type in ("qa", "auto") and not user_query.strip():
            st.error(f"Enter a {'question' if task_type == 'qa' else 'request'} first.")
        elif backend_health() is None and (backend_health.clear() or backend_health() is None):
            st.error(f"Backend not reachable at {API_URL}. Start it with `python launcher.py`.")
        else:
            source = (kind, file_md5(repo_zip) if repo_zip else value)
            if st.session_state.last_source and st.session_state.last_source[0] != source:
                st.session_state.results_cache = {}  # results of another repo would sit next to this one's
                st.session_state.pop("fix", None)
                st.session_state.run_logs = []
            with st.spinner(f"Running {TASKS[task_type][1].lower()}... big repos and local models can take "
                            f"several minutes"):
                data = run_analysis(source, value, task_type, user_query.strip(), int(max_files), include_tests,
                                    repo_zip)
            if data:
                data.update(task_type=task_type, _repo_label=value,
                            _finished=datetime.now().strftime("%d %b %H:%M"))
                st.session_state.results_cache.pop(task_type, None)
                st.session_state.results_cache[task_type] = data  # re-inserted: newest last
                st.session_state.last_result = data
                st.session_state.last_source = (source, int(max_files), include_tests)
                st.session_state.run_logs += save_logs(data, task_type, value)
                st.rerun()

    cache = st.session_state.results_cache
    if cache:
        head, clear = st.columns([5, 1])
        head.markdown(f"## Results for {next(iter(cache.values())).get('_repo_label', 'this repo')}")
        if clear.button("🧹 Clear results", use_container_width=True,
                        help="Clears this page only; stored repo data stays (see Storage)"):
            reset_results()
            st.rerun()
        order = list(reversed(cache))  # newest result first, so it's the tab that opens
        tabs = st.tabs([f"{TASKS.get(t, ('📦', t))[0]} {TASKS.get(t, ('', t))[1]}" for t in order])
        for tab, task in zip(tabs, order, strict=True):
            with tab:
                render_result(cache[task], key=task)
        render_cleanup_prompt()

elif selected == "Dashboard":
    st.title("📊 Repository dashboard")

    last_result = st.session_state.get("last_result")
    if not isinstance(last_result, dict):
        st.info("Run an analysis first: go to **Analyze Repo**, pick a source and a task, and come back here.")
        st.stop()

    metadata = last_result.get("metadata", {})
    statistics = last_result.get("statistics") or {}
    skipped_files = metadata.get("skipped_large_files", [])
    st.caption(f"{last_result.get('_repo_label', '')} · last run: {TASKS.get(last_result.get('task_type'), ('', ''))[1]}"
               f" · {last_result.get('_finished', '')}")

    # Languages as the parser detected them (file contents), not guessed from extensions
    languages = statistics.get("languages") or {}
    lang_df = pd.DataFrame([{"Language": k, "Files": v["files"], "Lines": v["lines"]}
                            for k, v in languages.items()])
    if not lang_df.empty:
        lang_df = lang_df.sort_values("Lines", ascending=False)

    c = st.columns(5)
    c[0].metric("Files analyzed", f"{last_result.get('files_processed', 0):,}")
    c[1].metric("Lines", f"{statistics.get('total_lines', 0):,}")
    c[2].metric("Functions", f"{statistics.get('total_functions', 0):,}", help="Top-level functions")
    c[3].metric("Classes", f"{statistics.get('total_classes', 0):,}")
    c[4].metric("Methods", f"{statistics.get('total_methods', 0):,}" if "total_methods" in statistics else "–")
    c = st.columns(5)
    c[0].metric("Languages", len(languages))
    c[1].metric("Skipped files", len(skipped_files))
    c[2].metric("Parse errors", statistics.get("files_with_errors", 0))
    files_n = last_result.get("files_processed", 0) or 1
    c[3].metric("Avg lines per file", f"{statistics.get('total_lines', 0) / files_n:,.0f}")
    c[4].metric("Last run took", f"{last_result.get('processing_time', 0):.0f}s")

    if not lang_df.empty:
        st.markdown("### Languages")
        col1, col2 = st.columns(2)
        top = lang_df.head(12)
        col1.altair_chart(alt.Chart(top).mark_bar().encode(
            x=alt.X("Lines:Q", title="Lines"), y=alt.Y("Language:N", sort="-x", title=None),
            tooltip=["Language", "Files", "Lines"]).properties(height=320, title="Lines by language"),
            use_container_width=True)
        col2.altair_chart(alt.Chart(top).mark_bar(color="#f58518").encode(
            x=alt.X("Files:Q", title="Files"), y=alt.Y("Language:N", sort="-x", title=None),
            tooltip=["Language", "Files", "Lines"]).properties(height=320, title="Files by language"),
            use_container_width=True)

    file_lines = metadata.get("file_lines") or {}
    if file_lines:
        st.markdown("### Largest files")
        biggest = sorted(file_lines.items(), key=lambda kv: -kv[1])[:15]
        st.dataframe(pd.DataFrame(biggest, columns=["File", "Lines"]), use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2)
    if skipped_files:
        with col1:
            st.markdown("### Skipped files")
            st.dataframe(pd.DataFrame(skipped_files).rename(columns={"path": "File", "size_kb": "KB",
                                                                     "reason": "Reason"}),
                         use_container_width=True, hide_index=True)
    if statistics.get("error_files"):
        with col2:
            st.markdown("### Files that failed to parse")
            st.dataframe(pd.DataFrame({"File": statistics["error_files"]}), use_container_width=True,
                         hide_index=True)

    st.markdown("### Export")
    col1, col2 = st.columns(2)
    if not lang_df.empty:
        col1.download_button("📊 Language stats (CSV)", lang_df.to_csv(index=False), "language_stats.csv",
                             "text/csv", use_container_width=True)
    col2.download_button("📋 Summary (JSON)", json.dumps({
        "repo": last_result.get("_repo_label"),
        "analysis_type": last_result.get("task_type"),
        "analyzed_at": last_result.get("_finished"),
        "files_processed": last_result.get("files_processed", 0),
        "statistics": {k: v for k, v in statistics.items() if k != "error_files"},
        "skipped_files": skipped_files,
    }, indent=2), "analysis_summary.json", "application/json", use_container_width=True)

elif selected == "Storage":
    st.title("💾 Stored data")
    st.caption("What CodeCompass keeps on this PC. Original repos and folders are never changed or deleted here.")
    info = get_storage()
    logs = log_files()
    if info is None:
        st.error(f"Backend not reachable at {API_URL}; start it to see and remove stored repos.")
        st.stop()
    current = info.get("current")
    repos = info["repos"]
    total = info["total_bytes"] + sum(p.stat().st_size for p in logs)
    c = st.columns(4)
    c[0].metric("Total on disk", fmt_bytes(total))
    c[1].metric("Remembered repos", len(repos))
    c[2].metric("Leftover copies", len(info["unused_files"]))
    c[3].metric("Run summaries", len(logs))

    st.markdown("### Remembered repos")
    if not info.get("memory_enabled"):
        st.info("Memory is off (CODECOMPASS_MEMORY=off): repos aren't remembered; their copies sit in a temp "
                "folder until removed here or on the next start.")
    if repos:
        df = pd.DataFrame([{"Repo": r["label"] or r["repo_id"][:12], "Size": fmt_bytes(r["bytes"]),
                            "Q&A conversations": r["conversations"], "Runs": r["runs"],
                            "Last used": datetime.fromtimestamp(r["updated"]).strftime("%d %b %H:%M"),
                            "Current": "✓" if r["repo_id"] == current else ""} for r in repos])
        st.dataframe(df, use_container_width=True, hide_index=True)
        picked = st.multiselect("Repos to remove", range(len(repos)),
                                format_func=lambda i: f"{repos[i]['label'] or repos[i]['repo_id'][:12]} "
                                                      f"({fmt_bytes(repos[i]['bytes'])})")
        if st.button("🗑️ Remove selected", disabled=not picked):
            for i in picked:
                requests.delete(f"{API_URL}/repos/{repos[i]['repo_id']}", timeout=30)
                if repos[i]["repo_id"] == current:
                    reset_results()
            st.session_state["flash"] = f"Removed {len(picked)} repo(s)."
            st.rerun()
    else:
        st.caption("No repos stored.")

    st.markdown("### Run summaries")
    if logs:
        st.caption(f"Written to `{LOG_DIR}` after each run ({fmt_bytes(sum(p.stat().st_size for p in logs))}).")
        if st.button(f"🗑️ Remove {len(logs)} run summary file(s)"):
            st.session_state["flash"] = f"Removed {remove_files(logs)} file(s)."
            st.rerun()
    else:
        st.caption("None.")

    st.markdown("### Everything")
    if st.button("🗑️ Delete all stored data", type="primary", disabled=not (repos or info["unused_files"] or logs)):
        confirm_remove_all(info, logs)
    with st.expander("Where things are, and what isn't removed here"):
        st.markdown(f"""
- **Memory database** (repos list, conversations, run history): `{info['db_path']}` ({fmt_bytes(info['db_bytes'])})
- **Repo copies:** `{info['store_dir']}`
- **Run summaries:** `{LOG_DIR}`
- **Temporary files** (git clones, uploaded zips, analyzer work folders) are deleted automatically after each run.
- **Not removed here** (shared tools, not results): Ollama models (`ollama list`, remove with `ollama rm <name>`)
  and the embedding model cache (`%USERPROFILE%\\.cache\\huggingface\\hub`).
""")

elif selected == "About":
    st.title("ℹ️ About AI CodeCompass")
    st.markdown("""
An agentic assistant for understanding and improving codebases, running entirely on local models (Ollama).

- **Sources:** any GitHub repo (shallow partial clone), a zip, or a folder on this computer. Big repos stay on
  disk, not in memory.
- **Q&A agent:** searches, reads and greps the code with tools, then checks its answer's file, line and symbol
  references against the code and revises if they're wrong. Follow-up questions keep the conversation.
- **Auto mode:** a planner turns a request into steps (summary, docs, refactor, Q&A) and combines the results.
- **Refactor:** ruff, radon, bandit and vulture findings, prioritized by the model; the fix-it agent proposes a
  checked patch for a finding that you review, apply and download.
- **Memory:** remembers analyzed repos, conversations, and how findings change between runs.

Built with Ollama, LangChain, LangGraph, FAISS, tree-sitter and Streamlit.
""")
