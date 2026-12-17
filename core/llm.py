import os

from langchain_ollama import ChatOllama, OllamaLLM


def _common(model_name):
    return dict(
        model=model_name or os.getenv("OLLAMA_MODEL", "llama3.1"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        # Cap output so a small model stuck in a repetition loop cannot hang a request forever
        num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", "2048")),
    )


def model_status() -> dict:
    """Which models are configured, and whether Ollama has them (None if Ollama can't be reached)."""
    import requests

    llm = _common(None)["model"]
    agent = os.getenv("OLLAMA_AGENT_MODEL") or llm
    try:
        tags = requests.get(_common(None)["base_url"] + "/api/tags", timeout=2).json().get("models", [])
        names = {m.get("name") for m in tags} | {m.get("model") for m in tags}

        def have(name):
            return name in names or f"{name}:latest" in names
        return {"llm": llm, "agent": agent, "ollama": True, "llm_installed": have(llm),
                "agent_installed": have(agent)}
    except (requests.RequestException, ValueError):
        return {"llm": llm, "agent": agent, "ollama": False, "llm_installed": None, "agent_installed": None}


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
