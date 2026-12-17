import logging
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

# Languages langchain's splitter understands; everything else uses plain splitting
_SPLITTER_LANGUAGES = {
    "python": Language.PYTHON,
    "javascript": Language.JS,
    "typescript": Language.TS,
    "java": Language.JAVA,
    "go": Language.GO,
    "rust": Language.RUST,
    "cpp": Language.CPP,
    "c": Language.C,
    "php": Language.PHP,
    "ruby": Language.RUBY,
}


class CodeEmbeddingProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._default = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self._splitters = {}

    def _splitter(self, language: str) -> RecursiveCharacterTextSplitter:
        lang = _SPLITTER_LANGUAGES.get(language)
        if lang is None:
            return self._default
        if lang not in self._splitters:
            self._splitters[lang] = RecursiveCharacterTextSplitter.from_language(
                lang, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
            )
        return self._splitters[lang]

    def create_code_chunks(self, file_content: str, file_path: str, language: str) -> List[Document]:
        """Split a file on language boundaries (classes, functions, ...) into Documents"""
        docs, pos = [], 0
        for i, chunk in enumerate(self._splitter(language).split_text(file_content)):
            # Chunks come in order and overlap the previous one by at most chunk_overlap chars
            found = file_content.find(chunk, max(0, pos - self.chunk_overlap))
            if found == -1:
                found = file_content.find(chunk)
            start_line = file_content.count("\n", 0, found) + 1 if found != -1 else None
            if found != -1:
                pos = found + len(chunk)
            if len(chunk.strip()) <= 50:  # skip trivial fragments
                continue
            docs.append(Document(
                page_content=chunk,
                metadata={
                    "file_path": file_path, "language": language, "chunk_id": i,
                    "start_line": start_line,
                    "end_line": start_line + chunk.count("\n") if start_line else None,
                },
            ))
        return docs
