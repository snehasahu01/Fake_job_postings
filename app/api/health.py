"""Health check endpoint."""

from fastapi import APIRouter

from app.config import settings
from app.services.llm_router import has_any_llm_key

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check() -> dict:
    """Report backend readiness and configured free-tier providers."""
    return {
        "status": "ok",
        "llm_configured": has_any_llm_key(),
        "providers": {
            "groq": bool(settings.resolved_groq_key),
            "gemini": bool(settings.gemini_api_key.strip()),
            "tavily": bool(settings.tavily_api_key.strip()),
            "duckduckgo_fallback": True,
            "arxiv_openalex": True,
        },
        "models": {
            "fast": settings.fast_model,
            "deep": settings.deep_model,
            "gemini_fallback": settings.gemini_model,
            "embeddings": settings.embedding_model,
        },
    }
