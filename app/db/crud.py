"""CRUD helpers for threads, messages, cited sources, and uploaded documents."""

from datetime import datetime, timezone
import json
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.models import Document, Message, Source, Thread


async def create_thread(db: AsyncSession, title: str, focus_mode: str) -> Thread:
    """Create and persist a new conversation thread."""
    clean_title = title.strip()[:120] or "New Search"
    thread = Thread(title=clean_title, focus_mode=focus_mode)
    db.add(thread)
    await db.commit()
    await db.refresh(thread)
    return thread


async def get_thread(db: AsyncSession, thread_id: str) -> Thread | None:
    """Fetch a thread along with its messages and sources."""
    stmt = (
        select(Thread)
        .where(Thread.id == thread_id)
        .options(selectinload(Thread.messages).selectinload(Message.sources))
    )
    res = await db.execute(stmt)
    return res.scalar_one_or_none()


async def list_threads(db: AsyncSession, limit: int = 50) -> list[Thread]:
    """List recent conversation threads ordered by most recently updated."""
    stmt = select(Thread).order_by(desc(Thread.updated_at)).limit(limit)
    res = await db.execute(stmt)
    return list(res.scalars().all())


async def delete_thread(db: AsyncSession, thread_id: str) -> bool:
    """Delete a thread and all cascaded messages/sources."""
    thread = await db.get(Thread, thread_id)
    if not thread:
        return False
    await db.delete(thread)
    await db.commit()
    return True


async def add_user_message(db: AsyncSession, thread_id: str, content: str) -> Message:
    """Persist a user message and bump thread updated_at."""
    msg = Message(thread_id=thread_id, role="user", content=content)
    db.add(msg)
    thread = await db.get(Thread, thread_id)
    if thread:
        thread.updated_at = datetime.now(timezone.utc)
    await db.commit()
    await db.refresh(msg)
    return msg


async def add_assistant_message(
    db: AsyncSession,
    thread_id: str,
    content: str,
    sources: list[dict],
    related_questions: list[str],
    model_used: str,
    entity_card: dict | None = None,
) -> Message:
    """Persist an assistant answer along with numbered sources and related questions."""
    msg = Message(
        thread_id=thread_id,
        role="assistant",
        content=content,
        entity_card_json=json.dumps(entity_card) if entity_card else None,
        related_questions_json=json.dumps(related_questions),
        model_used=model_used,
    )
    db.add(msg)
    await db.flush()

    for src in sources:
        db.add(
            Source(
                message_id=msg.id,
                citation_index=int(src.get("citation_index", 1)),
                title=str(src.get("title", "Source"))[:300],
                url=str(src.get("url", ""))[:1000],
                domain=str(src.get("domain", ""))[:200],
                snippet=str(src.get("snippet", "")),
                evidence_quote=str(src.get("evidence_quote", "")),
                source_type=str(src.get("source_type", "web")),
            )
        )

    thread = await db.get(Thread, thread_id)
    if thread:
        thread.updated_at = datetime.now(timezone.utc)

    await db.commit()
    await db.refresh(msg)
    return msg


async def get_recent_history(
    db: AsyncSession, thread_id: str, limit: int = 6
) -> list[dict[str, str]]:
    """Return recent (role, content) turns for query rewriting."""
    stmt = (
        select(Message)
        .where(Message.thread_id == thread_id)
        .order_by(desc(Message.created_at))
        .limit(limit)
    )
    res = await db.execute(stmt)
    rows = list(reversed(res.scalars().all()))
    return [{"role": m.role, "content": m.content} for m in rows]


async def get_message(db: AsyncSession, message_id: str) -> Message | None:
    """Fetch a single message by ID."""
    return await db.get(Message, message_id)


async def create_document(
    db: AsyncSession,
    doc_id: str,
    filename: str,
    file_type: str,
    file_path: str,
    chunk_count: int,
    page_count: int,
) -> Document:
    """Record an uploaded and indexed PDF/DOCX document."""
    doc = Document(
        id=doc_id,
        filename=filename,
        file_type=file_type,
        file_path=file_path,
        chunk_count=chunk_count,
        page_count=page_count,
    )
    db.add(doc)
    await db.commit()
    await db.refresh(doc)
    return doc


async def list_documents(db: AsyncSession) -> list[Document]:
    """List all uploaded documents ordered newest first."""
    stmt = select(Document).order_by(desc(Document.created_at))
    res = await db.execute(stmt)
    return list(res.scalars().all())


async def get_document(db: AsyncSession, doc_id: str) -> Document | None:
    """Fetch document metadata by ID."""
    return await db.get(Document, doc_id)


async def delete_document(db: AsyncSession, doc_id: str) -> Document | None:
    """Delete a document record and return it so caller can remove vectors/file."""
    doc = await db.get(Document, doc_id)
    if not doc:
        return None
    await db.delete(doc)
    await db.commit()
    return doc
