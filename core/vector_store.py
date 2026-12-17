import hashlib
import logging
import os
import threading
from typing import List, Mapping, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from core.file_store import FileStore

logger = logging.getLogger(__name__)
EMBED_BATCH = 2000   # chunks embedded per batch while indexing


def repo_fingerprint(code_files: Mapping[str, str]) -> str:
    """Stable hash of a repo's contents, used to tell whether the index belongs to this repo."""
    if isinstance(code_files, FileStore):
        return code_files.repo_id  # cached by the store; re-hashing a big repo on every search would be slow
    h = hashlib.sha256()
    for path in sorted(code_files):
        h.update(path.encode("utf-8", "replace"))
        h.update(b"\0")
        h.update(code_files[path].encode("utf-8", "replace"))
        h.update(b"\0")
    return h.hexdigest()


class CodeVectorStore:
    """FAISS index over the chunks of ONE repository at a time.

    ponytail: single index + lock, so analyzing repo B replaces repo A's index.
    Fine for a local single-user tool; keep a dict of indexes keyed by fingerprint if it ever serves many users.
    """

    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.device = device
        self._embeddings = None  # loaded on first use so the API starts fast
        self.vector_store = None
        self.count = 0
        self.files: Optional[Mapping[str, str]] = None  # chunk text is read back from here, not kept in RAM
        self.repo_key: Optional[str] = None
        self._lock = threading.Lock()

    @property
    def embeddings(self):
        if self._embeddings is None:
            self._embeddings = HuggingFaceEmbeddingWrapper(self.model_name, self.device)
        return self._embeddings

    def ensure_index(self, code_files: Mapping[str, str], chunker, detect_language) -> int:
        """Build the index for this repo unless it is already the one loaded. Returns the chunk count.

        Files are streamed and embedded a batch at a time. Chunks with line numbers are stored without their
        text (it is read back from the files on a hit), so memory holds the vectors, not a second copy of
        the repo."""
        key = repo_fingerprint(code_files)
        with self._lock:
            if key == self.repo_key and self.has_embeddings():
                return self.count
            self.clear()
            batch, count, store = [], 0, None
            for path, content in code_files.items():
                batch.extend(chunker.create_code_chunks(content, path, detect_language(path)))
                if len(batch) >= EMBED_BATCH:
                    store, count, batch = self._add(store, batch), count + len(batch), []
            if batch:
                store, count = self._add(store, batch), count + len(batch)
            if store is not None:
                self.vector_store, self.count, self.files, self.repo_key = store, count, code_files, key
            logger.info(f"Indexed {count} chunks")
            return count

    def _add(self, store, docs: List[Document]):
        """Embed one batch, then drop the chunk text from the docstore (read back from the files on a hit)."""
        texts = [d.page_content for d in docs]
        pairs = list(zip(texts, self.embeddings.embed_documents(texts), strict=True))
        metas = [d.metadata for d in docs]
        if store is None:
            store = FAISS.from_embeddings(pairs, self.embeddings, metadatas=metas)
        else:
            store.add_embeddings(pairs, metadatas=metas)
        for doc_id in list(store.index_to_docstore_id.values())[-len(docs):]:
            doc = store.docstore.search(doc_id)
            if doc.metadata.get("start_line"):
                doc.page_content = ""
        return store

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        if self.vector_store is None:
            return []
        docs = self.vector_store.similarity_search(query, k=k)
        out = []
        for d in docs:
            m = d.metadata
            text = d.page_content
            if not text and self.files is not None and m.get("file_path") in self.files:
                lines = self.files[m["file_path"]].splitlines()
                text = "\n".join(lines[m["start_line"] - 1: m.get("end_line") or m["start_line"]])
            out.append(Document(page_content=text, metadata=dict(m)))
        return out

    def has_embeddings(self) -> bool:
        return self.vector_store is not None and self.count > 0

    def clear(self):
        self.vector_store = None
        self.count = 0
        self.files = None
        self.repo_key = None


class HuggingFaceEmbeddingWrapper(Embeddings):
    """Adapter so sentence-transformers works with LangChain's embeddings interface"""

    def __init__(self, model_name: str, device: Optional[str] = None):
        import torch
        from sentence_transformers import SentenceTransformer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_name, device=self.device)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, convert_to_numpy=True).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode([text], convert_to_numpy=True)[0].tolist()
