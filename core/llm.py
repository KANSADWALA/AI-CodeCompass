import os

from langchain_ollama import ChatOllama, OllamaLLM


def _common(model_name):
    return dict(
        model=model_name or os.getenv("OLLAMA_MODEL", "llama3.1"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        # Cap output so a small model stuck in a repetition loop cannot hang a request forever
        num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", "2048")),
    )


def make_llm(model_name: str | None = None) -> OllamaLLM:
    """Plain text-completion LLM used by the single-prompt agents. Model comes from OLLAMA_MODEL."""
    return OllamaLLM(temperature=0.1, **_common(model_name))


def make_chat_llm(model_name: str | None = None) -> ChatOllama:
    """Chat model with tool calling, for the Q&A agent. OLLAMA_AGENT_MODEL overrides OLLAMA_MODEL.

    Tool calling needs a model that supports it (llama3.1, qwen2.5, qwen2.5-coder, mistral-nemo ...).
    The agent's prompt plus tool results need more room than Ollama's 2-4k default, hence num_ctx.
    """
    return ChatOllama(
        temperature=0,
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "8192")),
        **_common(model_name or os.getenv("OLLAMA_AGENT_MODEL")),
    )
