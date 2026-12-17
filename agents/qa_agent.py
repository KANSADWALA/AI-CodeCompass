import logging
from typing import Any, Dict, List, Optional

from core.llm import make_llm

logger = logging.getLogger(__name__)


class QAAgent:
    def __init__(self, model_name: Optional[str] = None):
        self.llm = make_llm(model_name)

    def answer_question(self, question: str, vector_store, extra_context: Optional[str] = None) -> Dict[str, Any]:
        """Answer a question about the indexed codebase using RAG. Returns {"answer", "sources"}."""
        relevant_docs = vector_store.similarity_search(question, k=5)
        logger.info(f"Retrieved {len(relevant_docs)} chunks for question: {question!r}")

        if not relevant_docs:
            return {"answer": "I couldn't find relevant information in the codebase to answer your question.",
                    "sources": []}

        prompt = self._create_qa_prompt(question, self._create_context(relevant_docs), extra_context)
        answer = self.llm.invoke(prompt)
        sources = [
            {"file_path": d.metadata.get("file_path", "unknown"), "chunk_id": d.metadata.get("chunk_id")}
            for d in relevant_docs
        ]
        return {"answer": answer, "sources": sources}

    def _create_context(self, documents: List) -> str:
        parts = []
        for i, doc in enumerate(documents, 1):
            path = doc.metadata.get("file_path", "unknown")
            language = doc.metadata.get("language") or "text"
            parts.append(f"**Code Chunk {i}** (from {path}, {language}):\n```{language}\n{doc.page_content}\n```")
        return "\n\n".join(parts)

    def _create_qa_prompt(self, question: str, context: str, extra_context: Optional[str] = None) -> str:
        extra = f"\n**Additional context from the user:**\n{extra_context}\n" if extra_context else ""
        return f"""You are an expert code analyst. Answer questions about codebases based on the provided context. Be precise and reference specific code when relevant.

Based on the following code context, please answer the user's question:

**User Question:** {question}
{extra}
**Relevant Code Context:**
{context}

**Instructions:**
- Answer the question based on the provided code context
- If the context doesn't contain enough information, say so
- Reference specific files, functions, or code patterns when relevant
- Provide code examples from the context when helpful
- Be concise but thorough

**Answer:**
"""
