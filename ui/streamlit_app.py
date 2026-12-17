import hashlib
import json
import os
from datetime import datetime

import altair as alt
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv
from streamlit_option_menu import option_menu

load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
REQUEST_TIMEOUT = 900  # seconds; local LLMs can be slow on big repos


def backend_is_ready() -> bool:
    try:
        return requests.get(f"{API_URL}/health", timeout=2).status_code == 200
    except requests.RequestException:
        return False


st.set_page_config(page_title="AI CodeCompass", layout="wide")

with st.sidebar:
    st.title("🧭 AI CodeCompass")
    st.markdown("### Your Autonomous Codebase Assistant")
    selected = option_menu(
        menu_title="Main Menu",
        options=["Analyze Repo", "Dashboard", "About"],
        icons=["code-slash", "bar-chart", "info-circle"],
        default_index=0
    )
    st.markdown("---")
    st.markdown("your AI-powered codebase navigator")

if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_source" not in st.session_state:
    st.session_state.last_source = None  # ("url", url) or ("zip", md5)
if "results_cache" not in st.session_state:
    st.session_state.results_cache = {}


def file_md5(file_obj) -> str:
    """MD5 of an uploaded file, to detect the same zip being reused."""
    return hashlib.md5(file_obj.getvalue(), usedforsecurity=False).hexdigest()


def render_result(data):
    """Render one analysis result."""
    st.markdown(f"### 🧠 {data.get('task_type', 'Task').capitalize()} Result")
    plan = (data.get("metadata") or {}).get("plan") or {}
    if plan.get("steps"):
        results = {i: r for i, r in enumerate(data["metadata"].get("step_results", []))}
        with st.expander(f"🗺️ Plan: {' → '.join(s['task'] for s in plan['steps'])}"
                         + (" (keyword fallback)" if plan.get("source") == "fallback" else "")):
            for i, step in enumerate(plan["steps"]):
                r = results.get(i, {})
                icon = {"ok": "✅", "error": "❌"}.get(r.get("status"), "⏳")
                st.write(f"{icon} **{step['task']}**" + (f": {step['question']}" if step.get("question") else "")
                         + (f" ({r['seconds']}s)" if "seconds" in r else ""))
            if plan.get("note"):
                st.caption(plan["note"])
    st.markdown(data["result"])

    check = data.get("verification") or {}
    if check.get("status") in ("passed", "revised"):
        note = " after a revision" if check["status"] == "revised" else ""
        st.success(f"✅ Self-check passed{note}: {check.get('checked', 0)} file, line and symbol references "
                   f"verified against the code.")
    elif check.get("status") == "failed":
        st.warning("⚠️ Self-check found references that don't match the code. Treat these parts with care:\n\n"
                   + "\n".join(f"- {e}" for e in check.get("errors", [])))
    if check.get("warnings"):
        with st.expander(f"🔎 Self-check notes ({len(check['warnings'])})"):
            for w in check["warnings"]:
                st.write(f"• {w}")

    if data.get("sources"):
        with st.expander("📚 Sources used"):
            for src in data["sources"]:
                lines = f":{src['start_line']}" if src.get("start_line") else ""
                lines += f"-{src['end_line']}" if src.get("end_line") and src.get("end_line") != src.get("start_line") else ""
                st.write(f"• `{src.get('file_path')}{lines}`")

    if data.get("steps"):
        with st.expander(f"🤖 Agent steps ({len(data['steps'])} tool calls)"):
            for i, step in enumerate(data["steps"], 1):
                args = ", ".join(f"{k}={v!r}" for k, v in step.get("args", {}).items())
                st.markdown(f"**{i}. `{step['tool']}({args})`**")
                st.code(step.get("result_preview", ""), language="text")

    trend = (data.get("metadata", {}).get("memory") or {}).get("trend")
    if trend:
        when = datetime.fromtimestamp(trend["previous_run"]).strftime("%d %b %H:%M")
        st.info(f"📈 Since the last refactor run of this repo ({when}): {trend['previous_total']} → {trend['total']} "
                f"findings, {trend['fixed_count']} fixed, {trend['new_count']} new.")
        if trend["new"]:
            with st.expander(f"🆕 New findings ({trend['new_count']})"):
                for f in trend["new"]:
                    st.write(f"• [{f['severity']}] {f['file']}:{f['line']} {f['rule']}: {f['message']}")

    if data.get("findings") or data.get("metadata", {}).get("analyzers"):
        render_findings(data["findings"], data.get("metadata", {}).get("analyzers", {}))

    cid = (data.get("metadata", {}).get("memory") or {}).get("conversation_id")
    if cid:
        render_followups(cid)

    statistics = data.get("statistics") or {}
    skipped = data.get("metadata", {}).get("skipped_large_files", [])
    st.markdown(f"**📊 {data.get('files_processed', 0):,} files analyzed, "
                f"{statistics.get('total_functions', 0):,} functions, {statistics.get('total_classes', 0):,} classes**")

    if skipped:
        with st.expander(f"📄 Skipped files ({len(skipped)}): too large, lock files, minified or generated"):
            for file in skipped:
                st.write(f"{file['path']} — {file['size_kb']:,} KB ({file.get('reason', 'too large')})")
            csv = pd.DataFrame(skipped).to_csv(index=False).encode("utf-8")
            st.download_button("📥 Download Skipped Files (CSV)", csv, "skipped_files.csv")


def render_followups(cid):
    """Follow-up questions in the same conversation; the agent sees the earlier turns."""
    st.markdown("#### 💬 Follow-up")
    history = st.session_state.setdefault("followups", {}).setdefault(cid, [])
    for turn in history:
        st.markdown(f"**You:** {turn['question']}")
        st.markdown(turn["answer"])
    with st.form(f"followup_{cid}", clear_on_submit=True):
        question = st.text_input("Ask a follow-up about this answer or the repo")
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
                    st.error(res.json().get("detail", res.text) if res.headers.get("content-type", "").startswith(
                        "application/json") else res.text)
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


def render_findings(findings, analyzers):
    """Static-analysis findings table with severity / tool filters."""
    status = " · ".join(f"{name}: {info['status']}" + (f" ({info['findings']})" if "findings" in info else "")
                        for name, info in analyzers.items())
    with st.expander(f"🔬 Analyzer findings ({len(findings)})", expanded=bool(findings)):
        st.caption(status)
        for name, info in analyzers.items():
            if info["status"] != "ok":
                st.caption(f"⚠️ {name} {info['status']}: {info.get('reason')}")
        if not findings:
            st.write("No issues found by the analyzers.")
            return
        df = pd.DataFrame(findings)[["severity", "tool", "rule", "file", "line", "message"]]
        col1, col2 = st.columns(2)
        sev = col1.multiselect("Severity", ["high", "medium", "low"], default=["high", "medium", "low"],
                               key="findings_severity")
        tools = col2.multiselect("Tool", sorted(df["tool"].unique()), default=sorted(df["tool"].unique()),
                                 key="findings_tool")
        view = df[df["severity"].isin(sev) & df["tool"].isin(tools)]
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.download_button("📥 Download findings (CSV)", view.to_csv(index=False).encode("utf-8"),
                           "findings.csv", key="findings_download")
        render_fix_panel(view.to_dict("records"))


def render_fix_panel(findings):
    """Fix-it agent: propose a patch for one finding, review the diff, then apply or reject it."""
    st.markdown("#### 🩹 Fix a finding")
    if not findings:
        return
    labels = [f"[{f['severity']}] {f['file']}:{f['line']} {f['rule']}: {str(f['message'])[:80]}" for f in findings]
    choice = st.selectbox("Finding", range(len(findings)), format_func=labels.__getitem__, key="fix_choice")
    note = st.text_input("Extra instructions (optional)", key="fix_note")
    if st.button("Propose fix", key="fix_propose"):
        with st.spinner("Writing and checking a patch..."):
            try:
                res = requests.post(f"{API_URL}/fix", timeout=REQUEST_TIMEOUT,
                                    json={"finding": findings[choice], "instruction": note})
            except requests.RequestException as e:
                st.error(f"Request failed: {e}")
                return
        if res.status_code == 200:
            st.session_state.fix_proposal = res.json()
        else:
            st.session_state.fix_proposal = None
            st.error(res.json().get("detail", res.text) if res.headers.get("content-type", "").startswith(
                "application/json") else res.text)

    applied = st.session_state.get("fix_applied")
    if applied:
        st.success(f"Applied to {applied['file']} in the analyzed copy. Download the patch and run "
                   f"`git apply codecompass_fix.patch` to change your files.")
        st.download_button("📥 Download patch", applied["patch"].encode("utf-8"), "codecompass_fix.patch",
                           key="fix_patch")
    proposal = st.session_state.get("fix_proposal")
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
    if col1.button("✅ Apply", key="fix_apply"):
        res = requests.post(f"{API_URL}/fix/{proposal['id']}/apply", timeout=60)
        st.session_state.fix_proposal = None
        if res.status_code == 200:
            body = res.json()
            st.session_state.fix_applied = body
            last = st.session_state.get("last_result")
            if isinstance(last, dict) and body.get("repo_id"):  # re-runs use the fixed repo on the server
                last.setdefault("metadata", {})["repo_id"] = body["repo_id"]
            if isinstance(last, dict) and last.get("code_files"):  # small repos travel inline; keep the fix
                last["code_files"][body["file"]] = body["new_content"]
                (last.get("parsed_code") or {}).pop(body["file"], None)  # re-parsed on the next run
            st.rerun()
        else:
            st.error(res.json().get("detail", res.text))
    if col2.button("✖ Reject", key="fix_reject"):
        requests.delete(f"{API_URL}/fix/{proposal['id']}", timeout=60)
        st.session_state.fix_proposal = None
        st.rerun()


def save_logs(data, task_type, repo_label):
    """Write a JSON summary (and skipped-file CSV) of the run to logs/."""
    now_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    os.makedirs("logs", exist_ok=True)
    metadata = data.get("metadata", {})
    skipped = metadata.get("skipped_large_files", [])
    if skipped:
        pd.DataFrame(skipped).to_csv(os.path.join("logs", f"skipped_files_{now_str}.csv"), index=False)
    summary = {
        "task_type": task_type,
        "timestamp": datetime.now().isoformat(),
        "repo": repo_label,
        "files_processed": data.get("files_processed", 0),
        "statistics": data.get("statistics", {}),
        "metadata": metadata,
    }
    with open(os.path.join("logs", f"analysis_summary_{task_type}_{now_str}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if selected == "Analyze Repo":
    st.title("🔍 Analyze Codebase")

    if st.session_state.results_cache:
        if st.button("🧹 Clear All Results"):
            st.session_state.results_cache.clear()
            st.session_state.last_result = None
            st.session_state.last_source = None
            st.rerun()

        task_icons = {"summary": "📝", "qa": "❓", "docs": "📄", "refactor": "🛠️"}
        tabs = st.tabs([f"{task_icons.get(t, '📦')} {t.capitalize()}" for t in st.session_state.results_cache])
        for tab, result in zip(tabs, st.session_state.results_cache.values(), strict=True):
            with tab:
                render_result(result)

    with st.form("analyze_form"):
        col1, col2 = st.columns(2)
        with col1:
            repo_url = st.text_input("GitHub Repo URL")
        with col2:
            repo_zip = st.file_uploader("Or upload zipped repo", type=["zip"])
        repo_path = st.text_input("Or a folder on this computer (nothing is uploaded; best for very big repos)",
                                  placeholder=r"e.g. D:\My Projects\some-repo")

        task_type = st.selectbox("Select Task", ["auto", "summary", "qa", "docs", "refactor"],
                                 format_func=lambda t: "auto (describe what you want)" if t == "auto" else t)
        user_query = st.text_area("Your request or question (for auto and QA)", height=100,
                                  placeholder="e.g. Explain this repo and tell me what to fix first")
        with st.expander("Options"):
            max_files = st.number_input("Max files (0 = all)", min_value=0, value=0,
                                        help="Leave at 0 to analyze every file; set a number for a quick look")
            include_tests = st.checkbox("Include test files", value=True)
        submit = st.form_submit_button("🚀 Run Analysis")

    if submit:
        # An uploaded zip wins over the URL field
        if repo_zip:
            source = ("zip", file_md5(repo_zip))
        elif repo_url.strip():
            source = ("url", repo_url.strip())
        elif repo_path.strip():
            source = ("path", repo_path.strip().strip('"'))
        else:
            st.error("Enter a GitHub URL, upload a zip or give a folder first.")
            st.stop()
        if task_type in ("qa", "auto") and not user_query.strip():
            st.error(f"Enter a {'question' if task_type == 'qa' else 'request'} for the {task_type} task.")
            st.stop()
        if not backend_is_ready():
            st.error(f"🚫 AI CodeCompass backend not reachable at {API_URL}. Please start the API.")
            st.stop()

        last = st.session_state.last_result
        reuse = isinstance(last, dict) and st.session_state.last_source == source and (
            (last.get("metadata") or {}).get("repo_id") or last.get("code_files"))
        options = {"task_type": task_type, "user_query": user_query.strip() if task_type in ("qa", "auto") else None,
                   "max_files": int(max_files) or None, "include_tests": include_tests}

        with st.spinner(f"Running {task_type} analysis..."):
            try:
                if reuse:
                    st.info("🔁 Reusing the files from the previous analysis of this repo.")
                    # By repo id: the files are already on the server (sending them back would mean the whole repo)
                    rid = (last.get("metadata") or {}).get("repo_id")
                    repo = {"repo_id": rid} if rid else {"code_files": last["code_files"],
                                                         "parsed_code": last.get("parsed_code")}
                    res = requests.post(f"{API_URL}/analyze", timeout=REQUEST_TIMEOUT, json={
                        **options, **repo, "label": repo_zip.name if source[0] == "zip" else source[1]})
                elif source[0] == "zip":
                    form = {k: str(v).lower() if isinstance(v, bool) else str(v)
                            for k, v in options.items() if v is not None}
                    res = requests.post(f"{API_URL}/analyze-zip", timeout=REQUEST_TIMEOUT, data=form,
                                        files={"file": (repo_zip.name, repo_zip.getvalue(), "application/zip")})
                else:
                    res = requests.post(f"{API_URL}/analyze", timeout=REQUEST_TIMEOUT,
                                        json={**options, ("repo_url" if source[0] == "url" else "repo_path"): source[1]})
            except requests.RequestException as e:
                st.error(f"❗ Request failed: {e}")
                st.stop()

        if res.status_code != 200:
            detail = res.json().get("detail", res.text) if res.headers.get("content-type", "").startswith(
                "application/json") else res.text
            st.error(f"❌ Error {res.status_code}: {detail}")
        else:
            data = res.json()
            if not data.get("success"):
                st.error(f"❌ {data.get('result')}")
            else:
                data["task_type"] = task_type
                st.session_state.results_cache[task_type] = data
                st.session_state.last_result = data
                st.session_state.last_source = source
                save_logs(data, task_type, repo_zip.name if source[0] == "zip" else source[1])
                st.rerun()

elif selected == "Dashboard":
    st.title("📊 Project Dashboard")

    last_result = st.session_state.get("last_result")
    if not isinstance(last_result, dict):
        st.info("🔍 Run an analysis first to see dashboard data!")
        st.markdown("### 🚀 Get Started")
        st.markdown("1. Go to **Analyze Repo** tab")
        st.markdown("2. Enter a GitHub URL or upload a zip file")
        st.markdown("3. Select your analysis type")
        st.markdown("4. Come back here to see detailed insights!")
        st.stop()

    metadata = last_result.get("metadata", {})
    statistics = last_result.get("statistics") or {}
    # Big repos stay on the server: the response carries line counts per file instead of the files
    file_lines = metadata.get("file_lines") or {p: len(c.split("\n")) for p, c in
                                                (last_result.get("code_files") or {}).items()}
    skipped_files = metadata.get("skipped_large_files", [])
    repo_info = metadata.get("repo_info", {})
    files_processed = last_result.get("files_processed", 0)
    total_functions = statistics.get("total_functions", 0)
    total_classes = statistics.get("total_classes", 0)

    lang_map = {
        '.py': 'Python', '.js': 'JavaScript', '.jsx': 'JavaScript', '.ts': 'TypeScript', '.tsx': 'TypeScript',
        '.java': 'Java', '.cpp': 'C++', '.cc': 'C++', '.c': 'C', '.h': 'C/C++ Header', '.cs': 'C#',
        '.php': 'PHP', '.rb': 'Ruby', '.go': 'Go', '.rs': 'Rust',
        '.html': 'HTML', '.css': 'CSS', '.scss': 'SCSS',
        '.json': 'JSON', '.xml': 'XML', '.yaml': 'YAML', '.yml': 'YAML',
        '.md': 'Markdown', '.txt': 'Text', '.sh': 'Shell', '.r': 'R', '.m': 'MATLAB'
    }
    language_stats = {}
    total_lines = 0
    for file_path, lines in file_lines.items():
        language = lang_map.get(os.path.splitext(file_path)[1].lower(), 'Other')
        stats = language_stats.setdefault(language, {'files': 0, 'lines': 0})
        stats['files'] += 1
        stats['lines'] += lines
        total_lines += lines

    st.markdown("### 📈 Repository Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Files Processed", f"{files_processed:,}")
    col2.metric("Languages Detected", len(language_stats))
    col3.metric("Total Lines", f"{total_lines:,}")
    col4.metric("Code Entities", f"{total_functions + total_classes:,}")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Functions", f"{total_functions:,}")
    col2.metric("Classes", f"{total_classes:,}")
    col3.metric("Skipped Files", len(skipped_files))
    col4.metric("Processing Time", f"{last_result.get('processing_time', 0):.1f}s")

    st.markdown("---")

    if language_stats:
        st.markdown("### 🌐 Language Distribution")
        lang_df = pd.DataFrame([
            {'Language': lang, 'Files': s['files'], 'Lines': s['lines']} for lang, s in language_stats.items()
        ]).sort_values('Files', ascending=False)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Files by Language**")
            st.altair_chart(alt.Chart(lang_df.head(10)).mark_bar(color='#1f77b4').encode(
                x=alt.X('Files:Q', title='Number of Files'),
                y=alt.Y('Language:N', sort='-x', title='Language'),
                tooltip=['Language', 'Files', 'Lines']
            ).properties(height=300), use_container_width=True)
        with col2:
            st.markdown("**Lines by Language**")
            st.altair_chart(alt.Chart(lang_df.head(10)).mark_bar(color='#ff7f0e').encode(
                x=alt.X('Lines:Q', title='Lines of Code'),
                y=alt.Y('Language:N', sort='-x', title='Language'),
                tooltip=['Language', 'Files', 'Lines']
            ).properties(height=300), use_container_width=True)

    st.markdown("### 🔍 Repository Insights")
    col1, col2 = st.columns(2)
    task_type = last_result.get("task_type", "unknown")
    with col1:
        st.markdown("**Analysis Summary**")
        st.info(f"📋 Last Analysis: **{task_type.upper()}**")
        if repo_info:
            st.markdown("**Repository Info:**")
            for key, value in repo_info.items():
                if isinstance(value, (str, int, float)):
                    st.write(f"• {key.replace('_', ' ').title()}: {value}")
        if skipped_files:
            st.markdown("**Large Files Skipped:**")
            for file in skipped_files[:5]:
                st.write(f"• {os.path.basename(file['path'])}: {file['size_kb']:,} KB")
            if len(skipped_files) > 5:
                st.write(f"• ... and {len(skipped_files) - 5} more")

    with col2:
        st.markdown("**Quick Stats**")
        if language_stats:
            most_used = max(language_stats.items(), key=lambda x: x[1]['files'])
            st.write(f"🏆 Most used language: **{most_used[0]}** ({most_used[1]['files']} files)")
            largest = max(language_stats.items(), key=lambda x: x[1]['lines'])
            st.write(f"📏 Largest codebase: **{largest[0]}** ({largest[1]['lines']:,} lines)")
        if statistics.get("files_with_errors"):
            st.write(f"⚠️ Files that failed to parse: **{statistics['files_with_errors']}**")
        if total_lines > 0:
            density = (total_functions + total_classes) / total_lines * 1000
            level = "Low" if density < 5 else "Medium" if density < 15 else "High"
            st.write(f"🧮 Code entity density: **{level}** ({density:.1f} per 1k lines)")

    st.markdown("---")
    st.markdown("### 📤 Export Data")
    col1, col2 = st.columns(2)
    with col1:
        if language_stats:
            st.download_button("📊 Download Language Stats", lang_df.to_csv(index=False),
                               "language_stats.csv", "text/csv")
    with col2:
        summary_json = json.dumps({
            "analysis_type": task_type,
            "timestamp": datetime.now().isoformat(),
            "files_processed": files_processed,
            "languages_detected": len(language_stats),
            "total_lines": total_lines,
            "total_functions": total_functions,
            "total_classes": total_classes,
            "language_breakdown": language_stats
        }, indent=2)
        st.download_button("📋 Download Full Summary", summary_json, "analysis_summary.json", "application/json")

elif selected == "About":
    st.title("ℹ️ About  AI CodeCompass")
    st.markdown("""
    **AI CodeCompass** is your autonomous programming assistant that can:

    - Ingest any GitHub repo or zipped source code
    - Summarize the entire project architecture
    - Answer intelligent questions about the codebase
    - Generate full module documentation
    - Suggest refactor and optimization tips

    Built with ❤️ using local Ollama models, LangChain, LangGraph, FAISS, and Streamlit.
    """)