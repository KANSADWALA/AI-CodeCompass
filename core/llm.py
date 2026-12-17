import os

from langchain_ollama import OllamaLLM


def make_llm(model_name: str | None = None) -> OllamaLLM:
    """Shared Ollama LLM factory. Model comes from OLLAMA_MODEL (see .env.example)."""
    return OllamaLLM(
        model=model_name or os.getenv("OLLAMA_MODEL", "llama3.1"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.1,
        # Cap output so a small model stuck in a repetition loop cannot hang a request forever
        num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", "2048")),
    )
