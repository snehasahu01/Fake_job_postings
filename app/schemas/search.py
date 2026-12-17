"""Schemas for search, compare, deep research, summarization, media, and PDF export."""

from typing import Literal
from pydantic import BaseModel, Field

FocusMode = Literal["all_web", "academic", "my_docs", "code", "news", "compare"]


class SearchRequest(BaseModel):
    """Input payload for POST /api/search/stream."""

    query: str = Field(..., min_length=1, max_length=2000)
    focus_mode: FocusMode = "all_web"
    deep_research: bool = False
    model: str | None = None
    thread_id: str | None = None
    document_ids: list[str] = Field(default_factory=list)


class SummarizeRequest(BaseModel):
    """Input payload for POST /api/summarize."""

    text: str | None = None
    message_id: str | None = None
    document_id: str | None = None
    style: Literal["tldr", "executive", "simple"] = "tldr"


class MediaRequest(BaseModel):
    """Input payload for POST /api/media."""

    query: str = Field(..., min_length=1, max_length=500)


class ExportPdfRequest(BaseModel):
    """Input payload for POST /api/export/pdf."""

    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    sources: list[dict] = Field(default_factory=list)
