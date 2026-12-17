"""Utility action endpoints: AI Summarization, Media Search, and PDF Export."""

import asyncio
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import crud
from app.db.database import get_db
from app.schemas.search import ExportPdfRequest, MediaRequest, SummarizeRequest
from app.services.llm_router import invoke_text
from app.services.pdf_exporter import build_answer_pdf
from app.services.vector_store import query_uploaded_docs
from app.services.web_search import search_media

router = APIRouter(tags=["actions"])


@router.post("/summarize")
async def summarize_content(
    payload: SummarizeRequest,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Summarize raw text, a stored assistant message, or an uploaded document."""
    source_text = (payload.text or "").strip()

    if not source_text and payload.message_id:
        msg = await crud.get_message(db, payload.message_id)
        if not msg:
            raise HTTPException(status_code=404, detail="Message not found")
        source_text = msg.content

    if not source_text and payload.document_id:
        chunks = await query_uploaded_docs(
            query="main overview key findings summary",
            document_ids=[payload.document_id],
            k=8,
        )
        source_text = "\n\n".join(c["chunk_text"] for c in chunks)

    if not source_text:
        raise HTTPException(
            status_code=400,
            detail="Provide text, message_id, or document_id to summarize.",
        )

    style_prompts = {
        "tldr": "Summarize into 3 concise bullet points (TL;DR).",
        "executive": "Write a crisp executive summary with key takeaways and implications.",
        "simple": "Explain this in simple, beginner-friendly English (ELI5).",
    }

    summary, model_used = await invoke_text(
        [
            SystemMessage(content=style_prompts[payload.style]),
            HumanMessage(content=source_text[:8000]),
        ],
        deep=False,
    )
    return {"summary": summary, "style": payload.style, "model_used": model_used}


@router.post("/media")
async def get_media_for_query(payload: MediaRequest) -> dict:
    """Return image thumbnails and video links for the right-hand UI rail."""
    return await search_media(payload.query)


@router.post("/export/pdf")
async def export_pdf(payload: ExportPdfRequest) -> Response:
    """Generate and return a downloadable PDF containing the answer and references."""
    pdf_bytes = await asyncio.to_thread(
        build_answer_pdf,
        payload.question,
        payload.answer,
        payload.sources,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="ai_search_answer.pdf"'},
    )
