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
        print("✅ Shutdown complete.")


if __name__ == "__main__":
    main()
