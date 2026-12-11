"""The models: one place that makes them, for every agent and graph.

Claude through the API, or a local model through Ollama, behind LangChain's one
interface. A Bedrock model (step 8) would be one more branch in make_model.
"""
import os
from typing import Any

from langchain_core.language_models import BaseChatModel

from job_assistant.config import DEFAULT_NUM_CTX

# The most an Ollama model may write in one answer. Without a cap, a local model now and
# then never stops (qwen3.8:27b ran one judgement for 7+ minutes, when they take 100-250
# tokens), and with one request at a time that stalls the whole run. Capped, the answer
# is cut off, fails to parse, and only that step reports an error. Reasoning counts
# towards it, so a thinking model gets the same room as Claude's max_tokens.
MAX_TOKENS_NO_THINK = 4096
MAX_TOKENS_THINKING = 16000

DEFAULT_OLLAMA_MODEL = "qwen4:35b-a3b"


def make_model(provider: str, model: str | None, num_ctx: int = DEFAULT_NUM_CTX,
               think: bool | None = None) -> BaseChatModel:
    """The same settings as agent.py's providers, so only the framework differs.

    think=False turns off a thinking model's reasoning (Ollama only); None leaves
    the model's default, which for qwen is to think.

    The Ollama default is qwen4:35b-a3b, the strongest local model in the Dec 2026
    comparison (docs/evals.md), as matcher and as checker (docs/letters-and-cvs.md).
    """
    if provider == "claude":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model or "claude-haiku-5-5",
            max_tokens=16000,
            output_config={"effort": "medium"},  # same effort as agent.py's ClaudeProvider
        )
    from langchain_ollama import ChatOllama

    # num_ctx matters as much here as in agent.py: Ollama silently drops the oldest
    # messages (the system prompt and posting) when the context overflows.
    return ChatOllama(model=model or DEFAULT_OLLAMA_MODEL, base_url=os.environ.get("OLLAMA_HOST"), num_ctx=num_ctx,
                      reasoning=think,
                      num_predict=MAX_TOKENS_NO_THINK if think is False else MAX_TOKENS_THINKING)


def model_name(model: BaseChatModel) -> str:
    return getattr(model, "model", None) or getattr(model, "model_name", "unknown")


def usage(raw: Any) -> tuple[int, int]:
    meta = getattr(raw, "usage_metadata", None) or {}
    return meta.get("input_tokens", 0), meta.get("output_tokens", 0)
