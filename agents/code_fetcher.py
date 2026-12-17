import io
import logging
import os
import zipfile
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

SKIP_DIRS = {"node_modules", "__pycache__", "venv", "env", "build", "dist", "target"}

SUPPORTED_EXTENSIONS = {
    '.py', '.js', '.ts', '.jsx', '.tsx', '.java', '.cpp', '.cc', '.cxx', '.c',
    '.h', '.hpp', '.go', '.rs', '.php', '.rb', '.cs', '.swift',
    '.kt', '.scala', '.clj', '.hs', '.ml', '.r', '.m', '.vb',
    '.pl', '.sh', '.bat', '.ps1', '.yaml', '.yml', '.json',
    '.xml', '.html', '.css', '.scss', '.less', '.md', '.txt'
}

# (files, skipped) where skipped is a list of {"path", "size_kb"} for files over the size limit
FetchResult = Tuple[Dict[str, str], List[Dict]]


class CodeFetcherAgent:
    def __init__(self, github_token: Optional[str] = None, max_file_kb: int = 1024,
                 max_download_mb: int = 200, max_total_mb: int = 200):
        self.github_token = github_token or os.getenv("GITHUB_TOKEN")
        self.max_file_bytes = max_file_kb * 1024
        self.max_download_bytes = max_download_mb * 1024 * 1024
        self.max_total_bytes = max_total_mb * 1024 * 1024
        self.supported_extensions = SUPPORTED_EXTENSIONS

    # ---------- public entry points ----------

    def fetch_from_url(self, repo_url: str) -> FetchResult:
        """Fetch a GitHub repository (public, or private with GITHUB_TOKEN) as one zipball download."""
        owner, repo, ref = parse_github_url(repo_url)
        api_url = f"https://api.github.com/repos/{owner}/{repo}/zipball" + (f"/{ref}" if ref else "")
        headers = {"Accept": "application/vnd.github+json"}
        if self.github_token:
            headers["Authorization"] = f"Bearer {self.github_token}"

        with requests.get(api_url, headers=headers, stream=True, timeout=60) as resp:
            if resp.status_code == 404:
                raise ValueError(f"Repository {owner}/{repo} not found (private repos need GITHUB_TOKEN)")
            resp.raise_for_status()
            buf = io.BytesIO()
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                buf.write(chunk)
                if buf.tell() > self.max_download_bytes:
                    raise ValueError(f"Repository archive exceeds {self.max_download_bytes // (1024 * 1024)} MB limit")
        return self.fetch_from_zip_bytes(buf.getvalue())

    def fetch_from_zip_bytes(self, data: bytes) -> FetchResult:
        """Read supported source files straight out of a zip archive (nothing is extracted to disk)."""
        if len(data) > self.max_download_bytes:
            raise ValueError(f"Zip exceeds {self.max_download_bytes // (1024 * 1024)} MB limit")
        try:
            zf = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile as e:
            raise ValueError(f"Not a valid zip file: {e}") from e

        with zf:
            members = [i for i in zf.infolist() if not i.is_dir()]
            prefix = _common_top_dir([m.filename for m in members])
            files, skipped, total = {}, [], 0
            for info in members:
                rel = info.filename[len(prefix):]
                if not self._should_include_file(rel):
                    continue
                if info.file_size > self.max_file_bytes:
                    skipped.append({"path": rel, "size_kb": info.file_size // 1024})
                    continue
                total += info.file_size
                if total > self.max_total_bytes:
                    raise ValueError(f"Uncompressed source exceeds {self.max_total_bytes // (1024 * 1024)} MB limit")
                # ZipExtFile never returns more than the header's file_size, so this read is bounded
                files[rel] = zf.read(info).decode("utf-8", errors="replace")

        logger.info(f"Read {len(files)} files from zip ({len(skipped)} skipped as too large)")
        return files, skipped

    def fetch_from_path(self, repo_path: str) -> FetchResult:
        """Fetch code from a local directory"""
        files, skipped = {}, []
        for root, dirs, names in os.walk(repo_path):
            dirs[:] = [d for d in dirs if not d.startswith('.') and d not in SKIP_DIRS]
            for name in names:
                full = os.path.join(root, name)
                rel = os.path.relpath(full, repo_path).replace(os.sep, "/")
                if not self._should_include_file(rel):
                    continue
                size = os.path.getsize(full)
                if size > self.max_file_bytes:
                    skipped.append({"path": rel, "size_kb": size // 1024})
                    continue
                try:
                    with open(full, 'r', encoding='utf-8', errors='replace') as f:
                        files[rel] = f.read()
                except OSError as e:
                    logger.warning(f"Could not read file {full}: {e}")
        logger.info(f"Fetched {len(files)} files from {repo_path}")
        return files, skipped

    # ---------- helpers ----------

    def _should_include_file(self, rel_path: str) -> bool:
        """Supported extension and not inside a hidden or vendored directory"""
        parts = rel_path.split("/")
        if any(p.startswith('.') or p in SKIP_DIRS for p in parts[:-1]):
            return False
        return os.path.splitext(parts[-1])[1].lower() in self.supported_extensions


def parse_github_url(repo_url: str) -> Tuple[str, str, Optional[str]]:
    """'https://github.com/owner/repo[.git][/tree/<ref>]' -> (owner, repo, ref). Only github.com is accepted."""
    url = repo_url.strip()
    if "://" not in url:
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or parsed.hostname not in ("github.com", "www.github.com"):
        raise ValueError("Only GitHub repository URLs (https://github.com/owner/repo) are supported")
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        raise ValueError("Invalid GitHub URL format, expected https://github.com/owner/repo")
    owner, repo = parts[0], parts[1].removesuffix(".git")
    ref = parts[3] if len(parts) > 3 and parts[2] == "tree" else None
    return owner, repo, ref


def _common_top_dir(names: List[str]) -> str:
    """'repo-main/' if every entry lives under one top-level folder (GitHub zipballs do), else ''."""
    tops = {n.split("/", 1)[0] for n in names}
    if len(tops) == 1 and all("/" in n for n in names):
        return tops.pop() + "/"
    return ""
