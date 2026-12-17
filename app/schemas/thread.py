"""Schemas for conversation threads, messages, and cited sources."""

from datetime import datetime
from pydantic import BaseModel, Field


class SourceOut(BaseModel):
    """A single cited source attached to an AI message."""

    citation_index: int
    title: str
    url: str
    domain: str
    snippet: str
    evidence_quote: str = ""
    source_type: str = "web"


class MessageOut(BaseModel):
    """A stored user or assistant message."""

    id: str
    role: str
    content: str
    entity_card: dict | None = None
    related_questions: list[str] = Field(default_factory=list)
    model_used: str | None = None
    sources: list[SourceOut] = Field(default_factory=list)
    created_at: datetime


class ThreadSummaryOut(BaseModel):
    """Compact thread entry for the sidebar history list."""

    id: str
    title: str
    focus_mode: str
    created_at: datetime
    updated_at: datetime


class ThreadDetailOut(BaseModel):
    """Full thread payload including messages and sources."""

    id: str
    title: str
    focus_mode: str
    created_at: datetime
    updated_at: datetime
    messages: list[MessageOut] = Field(default_factory=list)
