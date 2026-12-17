"""Free-tier LLM router: Groq primary (gpt-oss-20b/120b) with Gemini Flash fallback."""

from collections.abc import AsyncIterator
import logging
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from app.config import settings

logger = logging.getLogger(__name__)


def _build_groq_llm(model_name: str, streaming: bool = False) -> BaseChatModel | None:
    """Create a Groq ChatOpenAI client if a Groq key is configured."""
    groq_key = settings.resolved_groq_key
    if not groq_key:
        return None
    return ChatOpenAI(
        model=model_name,
        api_key=groq_key,
        base_url=settings.groq_base_url,
        temperature=settings.llm_temperature,
        streaming=streaming,
        max_retries=1,
    )


def _build_gemini_llm(streaming: bool = False) -> BaseChatModel | None:
    """Create a Gemini Flash client if GEMINI_API_KEY is configured."""
    if not settings.gemini_api_key.strip():
        return None
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key.strip(),
        temperature=settings.llm_temperature,
        streaming=streaming,
    )


def _get_candidates(
    preferred_model: str | None = None,
    deep: bool = False,
    streaming: bool = False,
) -> list[tuple[str, BaseChatModel]]:
    """Build ordered list of (label, llm_client) candidates."""
    candidates: list[tuple[str, BaseChatModel]] = []
    target_groq = preferred_model or (settings.deep_model if deep else settings.fast_model)

    # If caller explicitly asked for Gemini first
    if preferred_model and preferred_model.lower().startswith("gemini"):
        gem = _build_gemini_llm(streaming=streaming)
        if gem:
            candidates.append((settings.gemini_model, gem))
        groq = _build_groq_llm(settings.fast_model, streaming=streaming)
        if groq:
            candidates.append((settings.fast_model, groq))
        return candidates

    groq = _build_groq_llm(target_groq, streaming=streaming)
    if groq:
        candidates.append((target_groq, groq))

    # Fallback to fast Groq model if deep model failed, then Gemini Flash
    if target_groq != settings.fast_model:
        fast_groq = _build_groq_llm(settings.fast_model, streaming=streaming)
        if fast_groq:
            candidates.append((settings.fast_model, fast_groq))

    gem = _build_gemini_llm(streaming=streaming)
    if gem:
        candidates.append((settings.gemini_model, gem))

    return candidates


def has_any_llm_key() -> bool:
    """Return True if at least one LLM provider key is configured."""
    return bool(settings.resolved_groq_key or settings.gemini_api_key.strip())


async def invoke_text(
    messages: list[BaseMessage],
    preferred_model: str | None = None,
    deep: bool = False,
) -> tuple[str, str]:
    """Invoke LLM and return (text_content, model_name_used) with automatic fallback."""
    candidates = _get_candidates(preferred_model=preferred_model, deep=deep, streaming=False)
    if not candidates:
        raise RuntimeError(
            "No LLM API key found. Add GROQ_API_KEY or GEMINI_API_KEY in .env."
        )

    last_err: Exception | None = None
    for model_label, llm in candidates:
        try:
            resp = await llm.ainvoke(messages)
            content = resp.content
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            return str(content), model_label
        except Exception as exc:
            logger.warning("LLM %s failed (%s); trying fallback.", model_label, exc)
            last_err = exc

    raise RuntimeError(f"All configured LLM providers failed: {last_err}")


async def stream_text(
    messages: list[BaseMessage],
    preferred_model: str | None = None,
    deep: bool = False,
) -> AsyncIterator[tuple[str, str]]:
    """Yield (token_text, model_name_used) chunks with fallback before tokens arrive."""
    candidates = _get_candidates(preferred_model=preferred_model, deep=deep, streaming=True)
    if not candidates:
        raise RuntimeError(
            "No LLM API key found. Add GROQ_API_KEY or GEMINI_API_KEY in .env."
        )

    last_err: Exception | None = None
    for model_label, llm in candidates:
        emitted = False
        try:
            async for chunk in llm.astream(messages):
                text = chunk.content
                if isinstance(text, list):
                    text = "".join(
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in text
                    )
                if text:
                    emitted = True
                    yield str(text), model_label
            return
        except Exception as exc:
            logger.warning("Streaming LLM %s failed (%s).", model_label, exc)
            last_err = exc
            if emitted:
                # Avoid mixing outputs mid-stream from two different models
                raise RuntimeError(f"Stream interrupted on {model_label}: {exc}") from exc

    raise RuntimeError(f"All configured streaming LLMs failed: {last_err}")
