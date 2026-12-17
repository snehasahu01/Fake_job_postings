"""FastAPI application entrypoint for the Perplexity-inspired AI Search Engine."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.api.actions import router as actions_router
from app.api.documents import router as documents_router
from app.api.health import router as health_router
from app.api.search import limiter, router as search_router
from app.api.threads import router as threads_router
from app.config import settings
from app.db.database import init_db
from app.services.embeddings import get_embeddings
from app.services.vector_store import get_chroma_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize SQLite tables, local embeddings, and ChromaDB once on startup."""
    settings.ensure_dirs()
    await init_db()
    get_embeddings()
    get_chroma_store()
    yield


app = FastAPI(
    title="Perplexity-Inspired AI Search Engine API",
    version="1.0.0",
    description="Real-time Web Search, Cited Answers, PDF/DOCX RAG, Compare & Deep Research.",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router, prefix="/api")
app.include_router(search_router, prefix="/api")
app.include_router(threads_router, prefix="/api")
app.include_router(documents_router, prefix="/api")
app.include_router(actions_router, prefix="/api")
