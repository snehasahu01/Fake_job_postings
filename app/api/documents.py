"""PDF & DOCX document upload, listing, and deletion endpoints for RAG."""

import asyncio
from pathlib import Path
import uuid
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import crud
from app.db.database import get_db
from app.schemas.document import DocumentOut, UploadResponse
from app.services.doc_parser import (
    ALLOWED_EXTENSIONS,
    parse_and_chunk_file,
    sanitize_filename,
)
from app.services.vector_store import delete_document_vectors, index_document_chunks

router = APIRouter(tags=["documents"])


@router.post("/documents/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
) -> UploadResponse:
    """Validate, parse, chunk, and index an uploaded PDF or DOCX into ChromaDB."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    safe_name = sanitize_filename(file.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only .pdf and .docx files are supported.",
        )

    max_bytes = settings.max_upload_mb * 1024 * 1024
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {settings.max_upload_mb} MB limit.",
        )

    doc_id = uuid.uuid4().hex
    dest_path = settings.uploads_dir / f"{doc_id}_{safe_name}"
    await asyncio.to_thread(dest_path.write_bytes, raw_bytes)

    try:
        chunks, page_count = await asyncio.to_thread(
            parse_and_chunk_file, dest_path, doc_id, safe_name
        )
        chunk_count = await asyncio.to_thread(index_document_chunks, chunks)
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Failed to parse document: {exc}") from exc

    doc_row = await crud.create_document(
        db=db,
        doc_id=doc_id,
        filename=safe_name,
        file_type=ext.lstrip("."),
        file_path=str(dest_path),
        chunk_count=chunk_count,
        page_count=page_count,
    )

    return UploadResponse(
        document=DocumentOut(
            id=doc_row.id,
            filename=doc_row.filename,
            file_type=doc_row.file_type,
            chunk_count=doc_row.chunk_count,
            page_count=doc_row.page_count,
            created_at=doc_row.created_at,
        ),
        message=f"Indexed {chunk_count} chunks from {safe_name}.",
    )


@router.get("/documents", response_model=list[DocumentOut])
async def list_documents(db: AsyncSession = Depends(get_db)) -> list[DocumentOut]:
    """List all uploaded and indexed documents."""
    docs = await crud.list_documents(db)
    return [
        DocumentOut(
            id=d.id,
            filename=d.filename,
            file_type=d.file_type,
            chunk_count=d.chunk_count,
            page_count=d.page_count,
            created_at=d.created_at,
        )
        for d in docs
    ]


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str, db: AsyncSession = Depends(get_db)) -> dict:
    """Delete a document from SQLite, ChromaDB vectors, and disk."""
    doc = await crud.delete_document(db, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    await asyncio.to_thread(delete_document_vectors, doc_id)
    Path(doc.file_path).unlink(missing_ok=True)
    return {"deleted": True, "document_id": doc_id}
