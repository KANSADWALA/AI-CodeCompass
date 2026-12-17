import hashlib
import logging
import os
import threading
from typing import Dict, List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


def repo_fingerprint(code_files: Dict[str, str]) -> str:
    """Stable hash of a repo's contents, used to tell whether the index belongs to this repo."""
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
        self.documents: List[Document] = []
        self.repo_key: Optional[str] = None
        self._lock = threading.Lock()

    @property
    def embeddings(self):
        if self._embeddings is None:
            self._embeddings = HuggingFaceEmbeddingWrapper(self.model_name, self.device)
        return self._embeddings

    def ensure_index(self, code_files: Dict[str, str], chunker, detect_language) -> int:
        """Build the index for this repo unless it is already the one loaded. Returns the chunk count."""
        key = repo_fingerprint(code_files)
        with self._lock:
            if key == self.repo_key and self.has_embeddings():
                return len(self.documents)
            documents = []
            for path, content in code_files.items():
                documents.extend(chunker.create_code_chunks(content, path, detect_language(path)))
            self.clear()
            if documents:
                self.vector_store = FAISS.from_documents(documents, self.embeddings)
                self.documents = documents
                self.repo_key = key
            logger.info(f"Indexed {len(documents)} chunks")
            return len(documents)

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        if self.vector_store is None:
            return []
        return self.vector_store.similarity_search(query, k=k)

    def has_embeddings(self) -> bool:
        return self.vector_store is not None and len(self.documents) > 0

    def clear(self):
        self.vector_store = None
        self.documents = []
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
