# 🤖 AI-CodeCompass

## 📋 Overview

AI-CodeCompass is an agentic codebase assistant that runs entirely on your machine with local models (Ollama). Point it at a GitHub repo, a zip or a folder, and it summarizes the code, answers questions with `path:line` citations, drafts documentation, and finds and fixes issues. Q&A is a tool-using agent that checks its own answers. Refactor is grounded in real static analyzers. A planner runs several tasks from one request, and a fix-it agent proposes patches you approve. Repos of any size are kept on disk, not in memory, and memory carries conversations and run history across sessions.

## 📦 Features

<ul>
<li><strong>🔍 Any source: </strong>a GitHub URL (public or private), an uploaded zip (up to 2 GB), or a folder on this computer. No limit on the number of files.</li>

<li><strong>❓ Q&A agent: </strong>searches, greps and reads the code with tools, answers with <code>path:line</code> citations, then verifies every reference and revises a wrong answer. Follow-up questions keep the conversation, and the agent's steps stream live.</li>

<li><strong>🗺️ Auto mode: </strong>describe what you want; a planner picks the steps (summary, docs, refactor, Q&A) and a supervisor runs and combines them.</li>

<li><strong>🛠️ Refactor: </strong>ruff, radon, bandit and vulture findings, prioritized and explained by the model, shown as a filterable table with CSV export.</li>

<li><strong>🩹 Fix-it agent: </strong>proposes a checked patch for a finding; nothing changes until you review the diff and approve it.</li>

<li><strong>🧠 Summary and 📄 docs: </strong>project overviews and README/API drafts, built from the most central files of the repo.</li>

<li><strong>💾 Memory and storage control: </strong>remembers repos, conversations and how findings change between runs; the UI asks before keeping a repo's data and has a Storage page to remove anything.</li>

<li><strong>📦 Big repos: </strong>partial git clones, generated and minified files skipped, everything kept on disk. PyTorch's 10,863 files load in about a minute using around 100 MB of RAM.</li>

<li><strong>🖥️ Streamlit UI: </strong>Analyze, Dashboard (languages, largest files, skipped files), Storage and About pages, with backend and model status in the sidebar.</li>

<li><strong>📏 Evals: </strong>a fixed question set to compare models and prompt changes.</li>
</ul>

## 🧠 Technology Stack

### 💻 Frontend (User Interface)

<ul>
  <li><strong>Streamlit: </strong>Rapid development of data apps with built-in UI components (buttons, charts, forms).</li>
  
  <li><strong>Altair: </strong>Declarative charting library for generating interactive visualizations.</li>
  
  <li><strong>Streamlit Option Menu & Extras: </strong>For elegant sidebar navigation and UI enhancements.</li>

</ul>

### 🧠 Backend (Server & Processing)

<ul>
  <li><strong>FastAPI: </strong>High-performance async web framework to expose backend API endpoints.</li>
  
  <li><strong>Uvicorn: </strong>ASGI server to run FastAPI app efficiently.</li>
    
  <li><strong>Pydantic: </strong>For request/response data validation and modeling.</li>
</ul>

### 🤖 Agents & LLM Integration

<ul>
  <li><strong>LangChain: </strong>Framework for chaining LLM calls, agents, and workflows.</li>
  
  <li><strong>Ollama: </strong>Local LLM backend (code default <code>llama3.1</code>; see <a href="#choosing-a-model">Choosing a model</a> for small GPUs) for summaries, answers, documentation and refactoring.</li>
  
  <li><strong>LangGraph: </strong>The workflow graph and the tool-calling Q&A agent loop (plan, act, verify, revise).</li>

  <li><strong>Static analyzers: </strong>ruff, radon, bandit and vulture ground the Refactor agent in measured findings.</li>

  <li><strong>SQLite (stdlib): </strong>long-term memory and the on-disk file stores.</li>
</ul>


### 🧾 Code Parsing & Understanding

<ul>
  <li><strong>AST (Python standard library): </strong>For extracting structure from Python files.</li>
  
  <li><strong>Tree-sitter (tree-sitter-language-pack): </strong>Syntax-aware parser used for multi-language support (JS, Java, C++, Go etc.). Optional.</li>
  
  <li><strong>Regex & Heuristics: </strong>For fallback parsing in unsupported or malformed files.</li>
</ul>


### 🧠 Embeddings & Vector Store

<ul>
  <li><strong>Sentence Transformers: </strong>For generating embeddings from code chunks (default <code>all-MiniLM-L6-v2</code>, configurable with <code>EMBEDDING_MODEL</code>).</li>
  
  <li><strong>FAISS (Facebook AI Similarity Search): </strong>High-performance vector store for semantic search (used in Q&A).</li>

  <li><strong>LangChain text splitters: </strong>Language-aware chunking that splits on classes and functions.</li>
</ul>


### 🔄 Code Fetching & Processing

<ul>
  <li><strong>git partial clone: </strong>shallow clone that never downloads big blobs; the GitHub zipball is the fallback when git isn't installed.</li>

  <li><strong>Zipfile: </strong>reads source files straight out of uploaded or downloaded zips, from disk.</li>

  <li><strong>FileStore: </strong>one SQLite file per repo, read on demand, so a repo can be bigger than RAM.</li>
</ul>

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or newer
- [git](https://git-scm.com) (for fast GitHub fetching; without it the GitHub zip is used)
- [Ollama](https://ollama.com), with models pulled. For a 4 GB GPU (what `.env.example` recommends):

```bash
ollama pull qwen2.5:3b
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

With 8 GB of VRAM or more, `ollama pull llama3.1` (the code default) or a 7-8B coder model works better. See [Choosing a model](#choosing-a-model).

### Install

```bash
git clone https://github.com/KANSADWALA/AI-CodeCompass.git
cd AI-CodeCompass
# Use any Python environment you like, e.g. an existing conda env (`conda activate <env>`)
# or a new one: python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # then set the models (and GITHUB_TOKEN for private repos)
```

For a GPU, install the matching PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/) before the requirements.

### Run

```bash
python launcher.py
```

`launcher.py`:
- starts the API on http://127.0.0.1:8000 (`API_PORT`; interactive docs at `/docs`) and points the UI at it;
- allows the **Local folder** source (safe, because the API only listens on 127.0.0.1);
- raises Streamlit's upload limit to `MAX_UPLOAD_MB`;
- with `PROJECT_OLLAMA=on`, starts a private Ollama tuned for small GPUs and stops it on exit (see [Choosing a model](#choosing-a-model)).

You can also run them separately:

```bash
uvicorn api.main:app --port 8000
streamlit run ui/streamlit_app.py
```

The first Q&A run downloads the embedding model (about 90 MB).

### Using the UI

- **Analyze Repo:** pick a source (GitHub URL, zip or local folder) and a task. Results open in tabs, newest first. Refactor results have a findings table and a fix panel; Q&A answers have a follow-up box with live agent steps. When you're done, the "Done with this repo?" box removes what was stored for it.
- **Dashboard:** files, lines, functions, classes and methods, languages as the parser detected them, largest files, skipped files with the reason, and parse errors. Exports to CSV and JSON.
- **Storage:** everything CodeCompass keeps on disk, with sizes, and buttons to remove single repos, the run summaries, or everything.
- **Sidebar:** whether the backend and Ollama are reachable, the models in use, and a warning if a model isn't pulled.

### Configuration

All settings live in `.env` (see [.env.example](.env.example)):

| Variable | Default | Purpose |
|---|---|---|
| `GITHUB_TOKEN` | empty | Needed only for private repos |
| `OLLAMA_MODEL` | `llama3.1` | Model for summary, docs, refactor and the planner |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `PROJECT_OLLAMA` | `off` | `on`: `launcher.py` starts a private Ollama on `OLLAMA_BASE_URL`'s port (1 request slot, 8-bit KV cache) |
| `OLLAMA_NUM_PREDICT` | `2048` | Max tokens per LLM answer |
| `OLLAMA_AGENT_MODEL` | `OLLAMA_MODEL` | Model for the Q&A agent (must support tool calling) |
| `OLLAMA_NUM_CTX` | `8192` | Context window for the Q&A agent |
| `AGENT_MAX_STEPS` | `8` | Max tool-calling rounds per question |
| `AGENT_MAX_REVISIONS` | `1` | Times the Q&A agent may revise an answer that fails its self-check |
| `CODECOMPASS_MEMORY` | `on` | Long-term memory; `off` disables it |
| `CODECOMPASS_DB` | `data/codecompass.db` | Where memory is stored |
| `ANALYZER_TIMEOUT` | `120` | Per-tool timeout for the Refactor analyzers, in seconds |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embeddings for Q&A |
| `API_PORT` | `8000` | Port `launcher.py` starts the API on |
| `API_URL` | `http://127.0.0.1:<API_PORT>` | Where the UI finds the API (set only if the API runs elsewhere) |
| `MAX_UPLOAD_MB` | `2048` | Max zip upload (and GitHub zip fallback) size |
| `MAX_FILE_KB` | `5120` | Largest single source file kept |
| `CODECOMPASS_STORE_DIR` | `data/repos` | Where analyzed repos are kept on disk (one SQLite file each) |
| `GIT_CLONE_TIMEOUT` | `600` | Seconds allowed for fetching a GitHub repo with git |
| `ALLOW_LOCAL_REPO_PATH` | `false` (`true` via `launcher.py`) | Let the API read local folders via `repo_path` |

## 🤖 How the Q&A agent works

Q&A is a tool-calling agent built with LangGraph, not a single prompt. It explores the repository the way a developer would, then answers with `path:line` citations:

| Tool | What it does |
|---|---|
| `search_code` | Semantic search over code chunks (FAISS + sentence-transformers) |
| `grep` | Regex search, returns `path:line: text` |
| `find_usages` | Every reference to an identifier, definitions marked |
| `get_symbol` | Jump to a function / class / method: location, args, docstring, source |
| `list_files` / `read_file` | Browse and read code with line numbers |

Safeguards: tools are read-only and work on the analyzed files only (no disk or network access), outputs are size-capped, older tool results are shortened to fit small context windows, repeated calls are flagged, bad calls come back as errors the model can correct, and a step budget (`AGENT_MAX_STEPS`) forces a final answer. The response lists the agent's steps and the files it looked at. Models without tool support (e.g. llama2) automatically fall back to one-shot retrieval. Small models explore less carefully: on this repo's evals `qwen3:4b-instruct-2507` passed 6/10 and `qwen2.5:3b` 3/10. With more VRAM, `qwen2.5-coder:7b` or `llama3.1:8b` give better answers.

**Self-check.** Before an answer is returned, a deterministic verifier (no LLM, so it can't hallucinate) checks every reference in it against the repository: cited `path:line` locations must exist and be inside the file, mentioned files must exist, and backticked function / class names must appear in the code. If something doesn't match, the agent gets the list of problems (with "did you mean" suggestions) and revises its answer using the tools, up to `AGENT_MAX_REVISIONS` times. If a revision is worse, the better attempt is kept. The response carries `verification.status` (`passed`, `revised` or `failed`) plus the problems found, and the UI shows a warning when an answer could not be verified. Softer signals, like citing lines the agent never looked at or a code block that doesn't match the repo, are reported as notes.

After any analysis, `POST /question` asks follow-up questions about the same repo.

## Choosing a model

Any Ollama model works for summary, docs and refactor. Q&A and auto mode need a model with tool calling (Qwen 2.5/3, Llama 3.1+, Mistral Nemo...). `OLLAMA_AGENT_MODEL` lets Q&A use a different model from the rest.

Measured on an RTX 3050 laptop GPU (4 GB VRAM) with this repo's 10 eval questions:

| Model | Q&A evals passed | Time per question | Speed | Fits in 4 GB |
|---|---|---|---|---|
| `qwen3:4b-instruct-2507-q4_K_M` | 6/10 | 62 s | 10 tokens/s | almost (3.6 GB, about 1/3 on the CPU) |
| `qwen2.5:3b` | 3/10 | 12 s | 63 tokens/s | yes (2.2 GB) |

So `.env.example` uses Qwen3 for Q&A, where accuracy matters most, and qwen2.5 for the long texts (summaries, docs, refactor reports), which would take minutes with Qwen3. Use the `-instruct-2507` build of Qwen3: the default `qwen3` tags write their "thinking" into the output.

**Why Ollama's settings matter on a small GPU.** Ollama reserves memory for 4 parallel requests by default, and each request needs its own memory for the text the model is reading (the KV cache). Qwen3 4B needs four times as much of it per token as qwen2.5:3b, so with the default settings it needs 7.9 GB and runs mostly on the CPU. CodeCompass sends one request at a time, so set `PROJECT_OLLAMA=on`: `launcher.py` then starts its own Ollama on `OLLAMA_BASE_URL`'s port (`http://127.0.0.1:11435` in `.env.example`) with `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`, and stops it on exit. Your normal Ollama and its settings are not changed. Override a value with `PROJECT_OLLAMA_NUM_PARALLEL` and so on.

## 📦 Large repositories

Every file is analyzed by default (`max_files` is optional; in the UI, 0 means all). Prompts stay the same size however big the repo is, so what goes into them is ranked: the most central files (most functions and classes, entry points) first, tests and vendored code last. Big repos also get a folder overview, the most-imported dependencies, and a note of how much was left out. Q&A doesn't depend on any of that, because the agent searches and reads the whole repo with its tools.

Measured on FastAPI (3,011 files) with `qwen2.5:3b`: summary 38 s, Q&A answered correctly, refactor 707 findings in 146 s. The refactor run took 8 minutes before two fixes: the analyzers now run in parallel, and radon's maintainability score skips files over 50 KB, which are flagged as "very large file" instead. A single 395 KB test file had taken 326 s on its own. Analyzer timeouts also grow with the number of Python files.

**Getting big repos in.** The approach is the one code-search engines use (GitHub code search, Sourcegraph's zoekt):
- **GitHub URLs** are fetched with a shallow partial clone (`git clone --depth 1 --filter=blob:limit=5m --no-checkout`). Only the latest commit comes down, and blobs over the per-file limit are never downloaded at all, so history, images and binaries don't count against anything. Source blobs are read straight from git's object store in one `cat-file --batch` call. PyTorch is 1.75 GB on GitHub; fetching its 10,863 source files took 21–73 s. Without git installed, the GitHub zip is used instead, streamed to a temp file.
- **Local folders** need no upload at all. The launcher enables them because it binds the API to `127.0.0.1`. This is the fastest way in for a big repo already on disk.
- **Zip uploads** are read from disk, not memory, up to `MAX_UPLOAD_MB` (2 GB). The launcher raises Streamlit's own 200 MB upload limit to match.
- **Big files:** lock files, minified bundles and generated code (`@generated`, "Code generated by ... DO NOT EDIT") are skipped whatever their size and listed with the reason. That covers almost every big file in real repos. Hand-written source is kept up to `MAX_FILE_KB` (5 MB).
- **No in-memory copy of the repo.** Fetched files go straight into one SQLite file per repo in `data/repos/`, and are read on demand: `FileStore` is a read-only path → content mapping, so the agents didn't change. Parse results are stored next to the files. API responses carry a `repo_id` instead of the files: send it back to re-run, and fixes edit one row on disk. The search index keeps vectors and line ranges, not a second copy of the chunk text. PyTorch went from 301 MB of RAM after fetching to 75 MB, and from 525 MB to about 96 MB after parsing. A summary response went from carrying the whole 173 MB repo to 0.5 MB. Repo size is now bounded by disk space. What still grows with the repo is the search index (about 1.5 KB of vectors per chunk) and the time each step takes.
- Stores are deleted when their repo is pruned from memory (20 repos kept), re-fetched, or removed from the UI. Unreferenced ones are swept at startup.

## 🗺️ Auto mode: planner and supervisor

Pick **auto** and describe what you want, e.g. *"Explain this repo and tell me what to fix first"*. A planner turns the request into steps (`summary`, `docs`, `refactor`, and `qa` with a specific question), up to 4 of them. A supervisor runs them in order, and each Q&A step gets the earlier steps' results as context. The answer is a short combined opening followed by every step's full output.

The plan is validated: unknown tasks and duplicates are dropped, and a `qa` step without a question gets the request itself. If the LLM returns no usable JSON, a keyword plan is used instead. Small models tend to under-plan, so tasks the request clearly names (fix, docs, overview, ...) are added if the LLM left them out. A failing step is reported and the others still run. The combined opening goes through the same self-check as Q&A answers, and it is dropped if it cites files or names that don't exist.

## 📡 Live agent steps

`POST /question/stream` answers like `/question` but sends one JSON object per line while the agent works: `thinking`, each `tool_call` with its arguments, `tool_result`, the self-check result (and whether it is revising), then one final `answer` (the full `/question` response) or `error`. In the UI, follow-up questions show these steps live. A disconnected client doesn't stop the agent (an LLM call can't be cancelled), and a broken listener never breaks the answer.

## 📏 Evals

`evals/qa_cases.json` holds questions about this repo with the files the answer should come from and the facts it must mention (each fact lists accepted spellings). Run them against a real model:

```bash
python evals/run_evals.py --model qwen2.5:3b          # or --limit 3, --repo <folder> --cases <file>
```

Each case reports pass/fail, missing facts, whether an expected file was read or cited, the self-check status, tool calls and time. The summary (pass rate, file-hit rate, fact recall, average time) and every answer are saved to `evals/results/` (gitignored), so you can compare models or prompt changes. The unit tests check the case file still points at real files, so the evals don't silently rot when code moves.

Run more than once before trusting a difference: with `qwen2.5:3b` the same code scored 6/10 and then 5/10 on back-to-back runs (and 3/10 later, after the repo grew and the questions got harder to find). See [Choosing a model](#choosing-a-model) for a model comparison. The evals also settled a design question. A nudge that sent back answers ending in "Let's check X..." looked helpful, but it scored 4/10 and 3/10 against 6/10 and 5/10 without it, so it was dropped.

## 🧠 Memory across sessions

CodeCompass remembers in a local SQLite file (`data/codecompass.db`, gitignored; stdlib `sqlite3`, no extra dependency):

- **Repos**: the last 20 analyzed repos. After an API restart, `/question` still works on the most recent one, and `GET /repos` plus `repo_id` on `/question` let you switch back to an older one.
- **Conversations**: a Q&A run returns `metadata.memory.conversation_id`. Pass it to `/question` and the agent sees the last 3 turns, so "where is *it* called?" works. `GET /conversations/{id}` returns the history. The UI shows a follow-up box under Q&A answers.
- **Run history**: a refactor run compares itself with the previous run of the same repo (by URL or zip name) and reports how many findings were fixed or are new. Findings are matched without line numbers, so code moving around doesn't count as new.

**Removing stored data.** After results, the UI asks "Done with this repo?" and can delete its copy, conversations, run history and run summaries. The **Storage** page lists everything kept on disk (repo copies in `data/repos/`, the memory database, run summaries in `logs/`) with sizes, and removes single repos or everything. Original repos and folders are never touched. API: `GET /storage`, `DELETE /repos/{repo_id}`, `DELETE /storage`.

The analyzed code is stored in that file, on this machine only. Set `CODECOMPASS_MEMORY=off` to disable memory. A corrupt or locked database turns memory off and logs an error; the app keeps working.

## 🩹 Fix-it agent (human approval required)

In the findings table, pick a finding and press **Propose fix** (or call `POST /fix` with a `finding`, or a `file` + `line` + `instruction`). Nothing changes until you approve:

1. The model rewrites only a bounded region: the enclosing function, or a few lines around the finding. The diff is computed by the app, not written by the model, and echoed context lines are removed.
2. Before you see it, the patch must: actually change something, change at most 80 lines, call no function that exists nowhere in the repo, and for Python, parse and add no new ruff/bandit findings, with the original finding gone. A failing attempt gets one retry with the problem explained; otherwise the fix is refused with the reason.
3. You review the diff and **Apply** (`POST /fix/{id}/apply`) or **Reject** (`DELETE /fix/{id}`). Applying updates the analyzed copy, so later questions see the change, and gives you a patch to `git apply`. A proposal can only be applied once, and it is refused if the file changed since it was proposed.

The checks can't prove behaviour is unchanged (a live run caught a "fix" that made a loop variable a tuple), so read the diff before applying. Large refactors, like splitting a complexity-22 function, are usually refused as too big for one focused fix.

## 🛠️ How the Refactor agent works

Refactor runs real static analyzers on the Python files first, then the LLM ranks and explains what they measured (it is told not to invent issues):

| Tool | Finds |
|---|---|
| `ruff` | Real bugs (undefined names, redefinitions), bugbear pitfalls, unused imports, simplifications |
| `radon` | Cyclomatic complexity per function and file maintainability index |
| `bandit` | Security issues: `shell=True`, `eval`, weak hashes, missing request timeouts, ... |
| `vulture` | Unused functions, classes and unreachable code |

Findings come back as structured data (`severity`, `tool`, `rule`, `file`, `line`, `message`) next to the written plan, and the UI shows them as a filterable table with CSV export. The files are written to a private temp folder (paths that would escape it are refused), no analyzer executes the analyzed code, ruff runs `--isolated` so repo config can't change it, and a missing, slow or crashing tool is skipped without failing the run. Common false positives are filtered: FastAPI `File()`/`Form()` defaults, test `assert`s, and framework-registered functions and pydantic fields in vulture. Non-Python repos fall back to the structural checks only.

## 🔌 API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Status, loaded agents, configured models and whether Ollama has them |
| POST | `/analyze` | Analyze a GitHub URL (`repo_url`), a local folder (`repo_path`, if allowed), a remembered repo (`repo_id`) or inline `code_files` |
| POST | `/analyze-zip` | Analyze an uploaded zip (multipart form: `file`, `task_type`, `user_query`, ...) |
| POST | `/question` | Ask a follow-up question about the repo indexed by the last `qa` run |
| POST | `/question/stream` | Same as `/question`, streaming the agent's steps as NDJSON (`thinking`, `tool_call`, `tool_result`, `check`, then `answer` or `error`) |
| GET | `/repos` | Remembered repos, newest first |
| GET | `/conversations/{id}` | A Q&A conversation's history |
| GET | `/storage` | Everything stored on disk: remembered repos with sizes, leftover copies, the memory database |
| DELETE | `/repos/{repo_id}` | Delete a repo's stored copy, conversations and run history |
| DELETE | `/storage` | Delete every stored repo, conversation and run |
| POST | `/fix` | Propose a patch for a finding or instruction (nothing is changed yet) |
| POST | `/fix/{id}/apply` | Apply an approved proposal to the analyzed copy; returns the patch |
| DELETE | `/fix/{id}` | Reject a proposal |
| POST | `/parse-files` | Parse `{path: content}` files without the LLM |
| GET | `/supported-languages` | Parser languages and extensions |

`task_type` is one of `auto`, `summary`, `qa`, `docs`, `refactor`. With `auto`, put the free-text request in `user_query`; the response's `metadata.plan` and `metadata.step_results` show what ran.

## 🧪 Tests

```bash
python -m pytest
```

The tests replace the LLM with a fake, so they don't need Ollama running. They cover the agents, the API, memory and storage, fetching, ranking and the analyzers, and the UI pages through Streamlit's `AppTest`. They ignore your `.env`, so local settings can't change them.

## 🗂️ Project structure

```
launcher.py          starts the API, the UI and (optionally) a private Ollama
api/main.py          FastAPI endpoints
ui/streamlit_app.py  Streamlit UI
agents/              fetcher, parser, summary, docs, refactor, Q&A, planner, fixer
core/                LangGraph workflow, LLM setup, memory, file stores, ranking, repo tools,
                     static analysis, answer verifier, vector store
evals/               Q&A eval cases and runner
tests/               pytest suite
data/                memory database and repo copies (gitignored; see the Storage page)
logs/                run summaries written by the UI (removable from the Storage page)
```

## ⚠️ Notes

- The API is meant to run on your own machine. It binds to `127.0.0.1` and has no authentication, so don't expose it publicly as is.
- One repository is indexed for Q&A at a time; analyzing another repo replaces the index.
- Everything (code, answers, memory) stays on this machine. Only GitHub fetching and the one-time embedding model download use the network.
