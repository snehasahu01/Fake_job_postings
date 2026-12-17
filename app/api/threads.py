"""Thread and chat history endpoints."""

import json
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import crud
from app.db.database import get_db
from app.schemas.thread import MessageOut, SourceOut, ThreadDetailOut, ThreadSummaryOut

router = APIRouter(tags=["threads"])


@router.get("/threads", response_model=list[ThreadSummaryOut])
async def list_threads(db: AsyncSession = Depends(get_db)) -> list[ThreadSummaryOut]:
    """Return recent threads for the sidebar history list."""
    threads = await crud.list_threads(db)
    return [
        ThreadSummaryOut(
            id=t.id,
            title=t.title,
            focus_mode=t.focus_mode,
            created_at=t.created_at,
            updated_at=t.updated_at,
        )
        for t in threads
    ]


@router.get("/threads/{thread_id}", response_model=ThreadDetailOut)
async def get_thread(thread_id: str, db: AsyncSession = Depends(get_db)) -> ThreadDetailOut:
    """Return a single thread with all messages, citations, and related questions."""
    thread = await crud.get_thread(db, thread_id)
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")

    messages_out: list[MessageOut] = []
    for msg in thread.messages:
        entity = json.loads(msg.entity_card_json) if msg.entity_card_json else None
        related = (
            json.loads(msg.related_questions_json)
            if msg.related_questions_json
            else []
        )
        sources_out = [
            SourceOut(
                citation_index=s.citation_index,
                title=s.title,
                url=s.url,
                domain=s.domain,
                snippet=s.snippet,
                evidence_quote=s.evidence_quote,
                source_type=s.source_type,
            )
            for s in msg.sources
        ]
        messages_out.append(
            MessageOut(
                id=msg.id,
                role=msg.role,
                content=msg.content,
                entity_card=entity,
                related_questions=related,
                model_used=msg.model_used,
                sources=sources_out,
                created_at=msg.created_at,
            )
        )

    return ThreadDetailOut(
        id=thread.id,
        title=thread.title,
        focus_mode=thread.focus_mode,
        created_at=thread.created_at,
        updated_at=thread.updated_at,
        messages=messages_out,
    )


@router.delete("/threads/{thread_id}")
async def delete_thread(thread_id: str, db: AsyncSession = Depends(get_db)) -> dict:
    """Delete a conversation thread."""
    deleted = await crud.delete_thread(db, thread_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Thread not found")
    return {"deleted": True, "thread_id": thread_id}
