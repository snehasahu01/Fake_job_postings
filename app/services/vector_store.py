"""Vector storage: ChromaDB for persistent PDF/DOCX RAG + FAISS for web chunk ranking."""

import asyncio
from functools import lru_cache
import faiss
from langchain_chroma import Chroma
from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np

from app.config import settings
from app.services.embeddings import get_embeddings


@lru_cache(maxsize=1)
def get_chroma_store() -> Chroma:
    """Return persistent ChromaDB collection for uploaded PDF and DOCX documents."""
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
    )


def index_document_chunks(chunks: list[LCDocument]) -> int:
    """Add parsed document chunks into ChromaDB."""
    if not chunks:
        return 0
    store = get_chroma_store()
    store.add_documents(chunks)
    return len(chunks)


def delete_document_vectors(doc_id: str) -> None:
    """Remove all vector chunks belonging to a specific document ID."""
    store = get_chroma_store()
    store.delete(where={"doc_id": doc_id})


async def query_uploaded_docs(
    query: str, document_ids: list[str] | None = None, k: int = 6
) -> list[dict]:
    """Retrieve top matching document chunks formatted as numbered-ready sources."""

    def _search() -> list[LCDocument]:
        store = get_chroma_store()
        search_kwargs: dict = {"k": k}
        if document_ids:
            if len(document_ids) == 1:
                search_kwargs["filter"] = {"doc_id": document_ids[0]}
            else:
                search_kwargs["filter"] = {"doc_id": {"$in": document_ids}}
        return store.similarity_search(query, **search_kwargs)

    docs = await asyncio.to_thread(_search)
    results: list[dict] = []
    for doc in docs:
        meta = doc.metadata or {}
        filename = meta.get("filename", "document")
        page = meta.get("page", 1)
        results.append(
            {
                "title": f"{filename} (p. {page})",
                "url": f"doc://{meta.get('doc_id', '')}#page={page}",
                "domain": filename,
                "snippet": doc.page_content[:260],
                "evidence_quote": doc.page_content[:600],
                "chunk_text": doc.page_content,
                "source_type": "document",
            }
        )
    return results


async def rank_web_chunks(
    query: str, raw_sources: list[dict], top_k: int | None = None
) -> list[dict]:
    """Split scraped web pages into chunks and rank the best matches using FAISS."""
    limit = top_k or settings.max_context_chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    chunks_data: list[dict] = []
    for src in raw_sources:
        body = (src.get("raw_content") or src.get("snippet") or "").strip()
        if not body:
            continue
        for chunk in splitter.split_text(body)[:12]:
            chunks_data.append(
                {
                    "text": chunk,
                    "title": src.get("title", "Source"),
                    "url": src.get("url", ""),
                    "domain": src.get("domain", ""),
                    "snippet": src.get("snippet", chunk[:220]),
                    "source_type": src.get("source_type", "web"),
                }
            )

    if not chunks_data:
        return []

    def _rank() -> list[dict]:
        embedder = get_embeddings()
        doc_vectors = np.array(
            embedder.embed_documents([c["text"] for c in chunks_data]),
            dtype="float32",
        )
        query_vector = np.array([embedder.embed_query(query)], dtype="float32")
        faiss.normalize_L2(doc_vectors)
        faiss.normalize_L2(query_vector)

        index = faiss.IndexFlatIP(doc_vectors.shape[1])
        index.add(doc_vectors)
        k = min(limit, len(chunks_data))
        _, indices = index.search(query_vector, k)
        return [chunks_data[i] for i in indices[0] if 0 <= i < len(chunks_data)]

    ranked = await asyncio.to_thread(_rank)

    grouped: list[dict] = []
    seen_urls: dict[str, int] = {}
    for item in ranked:
        url = item["url"]
        if url in seen_urls:
            grouped[seen_urls[url]]["chunk_text"] += "\n...\n" + item["text"]
            continue
        seen_urls[url] = len(grouped)
        grouped.append(
            {
                "title": item["title"],
                "url": url,
                "domain": item["domain"],
                "snippet": item["snippet"][:260],
                "evidence_quote": item["text"][:500],
                "chunk_text": item["text"],
                "source_type": item["source_type"],
            }
        )
    return grouped[:limit]
