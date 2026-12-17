"""Schemas for uploaded PDF/DOCX documents."""

from datetime import datetime
from pydantic import BaseModel


class DocumentOut(BaseModel):
    """Metadata for an indexed PDF or DOCX document."""

    id: str
    filename: str
    file_type: str
    chunk_count: int
    page_count: int
    created_at: datetime


class UploadResponse(BaseModel):
    """Response returned after indexing a document into ChromaDB."""

    document: DocumentOut
    message: str
