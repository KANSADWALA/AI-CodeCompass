# Starts the FastAPI backend, waits until it is healthy, then runs the Streamlit UI.
import os
import subprocess
import sys
import time

import requests
from dotenv import load_dotenv

load_dotenv()

API_PORT = os.getenv("API_PORT", "8000")
# The UI must talk to the port the API was started on
os.environ.setdefault("API_URL", f"http://127.0.0.1:{API_PORT}")
# The launcher binds the API to 127.0.0.1 only, so letting it read local folders is safe here (and the
# fastest way to analyze a big repo). Set ALLOW_LOCAL_REPO_PATH=false in .env to turn it off.
os.environ.setdefault("ALLOW_LOCAL_REPO_PATH", "true")


def start_project_ollama():
    """Start a private Ollama server for this project if PROJECT_OLLAMA=on and none is listening yet.

    It listens on OLLAMA_BASE_URL's port with settings for a small GPU: 1 request slot (Ollama's default
    reserves memory for 4) and 8-bit KV cache. The user's normal Ollama and its settings stay untouched.
    """
    if os.getenv("PROJECT_OLLAMA", "off").lower() != "on":
        return None
    url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11435")
    try:
        requests.get(url, timeout=2)
        return None  # already running
    except requests.RequestException:
        pass
    env = dict(os.environ, OLLAMA_HOST=url.split("://")[-1])
    for key, value in {"OLLAMA_NUM_PARALLEL": "1", "OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}.items():
        env[key] = os.getenv("PROJECT_" + key, value)
    print(f"Starting project Ollama on {url}...")
    proc = subprocess.Popen(["ollama", "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(30):
        try:
            requests.get(url, timeout=2)
            return proc
        except requests.RequestException:
            time.sleep(1)
    print("Project Ollama did not start; is Ollama installed?")
    return proc


def wait_for_backend(url, timeout=60):
    print("⏳ Waiting for FastAPI backend to be ready...")
    for _ in range(timeout):
        try:
            if requests.get(url, timeout=2).status_code == 200:
                print("✅ FastAPI backend is live!")
                return True
        except requests.RequestException:
            pass
        time.sleep(1)
    print("❌ Backend not responding after timeout.")
    return False


def main():
    cwd = os.path.dirname(os.path.abspath(__file__))
    # `python -m` uses this interpreter's packages, so it works inside a venv without PATH tweaks
    uvicorn_cmd = [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", API_PORT]
    # Streamlit refuses uploads over 200 MB unless told otherwise; match the API's limit
    streamlit_cmd = [sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py",
                     "--server.maxUploadSize", os.getenv("MAX_UPLOAD_MB", "2048")]

    ollama_proc = start_project_ollama()
    print("🚀 Starting FastAPI backend...")
    fastapi_proc = subprocess.Popen(uvicorn_cmd, cwd=cwd)
    try:
        if not wait_for_backend(f"http://127.0.0.1:{API_PORT}/health"):
            sys.exit(1)
        print("🖥️ Launching Streamlit UI...")
        subprocess.run(streamlit_cmd, cwd=cwd)
    except KeyboardInterrupt:
        print("🛑 Stopping...")
    finally:
        fastapi_proc.terminate()
        fastapi_proc.wait()
        if ollama_proc:
            ollama_proc.terminate()
        print("✅ Shutdown complete.")


if __name__ == "__main__":
    main()
