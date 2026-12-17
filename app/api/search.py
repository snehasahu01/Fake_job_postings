"""Streaming AI search endpoint (Server-Sent Events)."""

import logging
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import crud
from app.db.database import get_db
from app.graph.workflow import format_sse, stream_search_events
from app.schemas.search import SearchRequest

logger = logging.getLogger(__name__)
router = APIRouter(tags=["search"])
limiter = Limiter(key_func=get_remote_address)


@router.post("/search/stream")
@limiter.limit(f"{settings.rate_limit_per_minute}/minute")
async def search_stream(
    request: Request,
    payload: SearchRequest,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """Run search/RAG/Deep Research and stream live SSE updates to the client."""
    thread_id = payload.thread_id
    history: list[dict[str, str]] = []

    if thread_id:
        existing_thread = await crud.get_thread(db, thread_id)
        if existing_thread:
            history = await crud.get_recent_history(db, thread_id)
        else:
            thread_id = None

    if not thread_id:
        thread = await crud.create_thread(
            db, title=payload.query, focus_mode=payload.focus_mode
        )
        thread_id = thread.id

    await crud.add_user_message(db, thread_id=thread_id, content=payload.query)

    async def event_generator():
        try:
            async for event_name, data in stream_search_events(
                query=payload.query,
                focus_mode=payload.focus_mode,
                deep_research=payload.deep_research,
                preferred_model=payload.model,
                history=history,
                document_ids=payload.document_ids,
            ):
                if event_name == "internal_complete":
                    msg = await crud.add_assistant_message(
                        db,
                        thread_id=thread_id,
                        content=data["answer"],
                        sources=data["sources"],
                        related_questions=data["related_questions"],
                        model_used=data["model_used"],
                    )
                    yield format_sse(
                        "done",
                        {
                            "thread_id": thread_id,
                            "message_id": msg.id,
                            "model_used": data["model_used"],
                            "standalone_query": data["standalone_query"],
                        },
                    )
                else:
                    yield format_sse(event_name, data)
        except Exception as exc:
            logger.exception("Search stream failed")
            yield format_sse("error", {"message": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
