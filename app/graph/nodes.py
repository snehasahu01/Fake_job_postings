"""LangGraph node implementations for query rewrite, retrieval, gap check, and ranking."""

import asyncio
from app.graph.prompts import (
    build_compare_plan_messages,
    build_gap_check_messages,
    build_plan_messages,
    build_rewrite_messages,
)
from app.graph.state import SearchState
from app.services.academic_search import search_academic
from app.services.llm_router import invoke_text
from app.services.scraper import scrape_urls
from app.services.vector_store import query_uploaded_docs, rank_web_chunks
from app.services.web_search import search_web


async def rewrite_query_node(state: SearchState) -> SearchState:
    """Rewrite follow-up queries using recent conversation history."""
    raw = state["raw_query"].strip()
    history = state.get("history") or []
    if not history:
        return {"standalone_query": raw}

    try:
        rewritten, _ = await invoke_text(
            build_rewrite_messages(raw, history),
            preferred_model=state.get("preferred_model"),
            deep=False,
        )
        cleaned = rewritten.strip().strip('"').strip("'")
        return {"standalone_query": cleaned or raw}
    except Exception:
        return {"standalone_query": raw}


async def plan_queries_node(state: SearchState) -> SearchState:
    """Generate sub-queries for Deep Research or Compare Mode."""
    query = state.get("standalone_query") or state["raw_query"]
    focus = state.get("focus_mode", "all_web")
    deep = bool(state.get("deep_research"))

    if focus == "my_docs":
        return {"sub_queries": [query], "iteration": 0}

    if focus == "compare":
        try:
            text, _ = await invoke_text(build_compare_plan_messages(query), deep=False)
            lines = [ln.strip("-*0123456789. ").strip() for ln in text.splitlines() if ln.strip()]
            return {"sub_queries": lines[:3] or [query], "iteration": 0}
        except Exception:
            return {"sub_queries": [query], "iteration": 0}

    if deep:
        try:
            text, _ = await invoke_text(build_plan_messages(query), deep=False)
            lines = [ln.strip("-*0123456789. ").strip() for ln in text.splitlines() if ln.strip()]
            return {"sub_queries": lines[:3] or [query], "iteration": 0}
        except Exception:
            return {"sub_queries": [query], "iteration": 0}

    return {"sub_queries": [query], "iteration": 0}


async def retrieve_node(state: SearchState) -> SearchState:
    """Fetch sources from Web, Academic APIs, or Uploaded Docs (ChromaDB)."""
    focus = state.get("focus_mode", "all_web")
    queries = state.get("sub_queries") or [state.get("standalone_query") or state["raw_query"]]
    doc_ids = state.get("document_ids") or []
    existing = list(state.get("raw_results") or [])
    iteration = int(state.get("iteration", 0))

    if iteration > 0 and state.get("gap_query"):
        queries = [state["gap_query"]]

    # 1) Uploaded Document RAG Mode
    if focus == "my_docs":
        rag_hits = await query_uploaded_docs(
            query=queries[0],
            document_ids=doc_ids or None,
            k=6,
        )
        return {"raw_results": rag_hits, "iteration": iteration + 1}

    # 2) Academic Mode (arXiv + OpenAlex)
    if focus == "academic":
        batches = await asyncio.gather(*(search_academic(q) for q in queries[:2]))
        merged = existing + [item for batch in batches for item in batch]
        return {"raw_results": merged, "iteration": iteration + 1}

    # 3) Web Search + Concurrent Page Scraping
    search_batches = await asyncio.gather(
        *(search_web(q, focus_mode=focus, max_results=4 if len(queries) > 1 else 6) for q in queries[:3])
    )
    flat_results = [item for batch in search_batches for item in batch]

    # Deduplicate URLs before scraping
    seen = {r.get("url") for r in existing}
    new_items = []
    for item in flat_results:
        u = item.get("url")
        if u and u not in seen:
            seen.add(u)
            new_items.append(item)

    urls_to_scrape = [item["url"] for item in new_items[:6]]
    scraped_map = await scrape_urls(urls_to_scrape)
    for item in new_items:
        scraped_text = scraped_map.get(item["url"], "")
        if len(scraped_text) > len(item.get("raw_content", "")):
            item["raw_content"] = scraped_text

    # Also include uploaded docs if the user attached files to a web query
    doc_hits: list[dict] = []
    if doc_ids:
        doc_hits = await query_uploaded_docs(query=queries[0], document_ids=doc_ids, k=3)

    return {"raw_results": existing + new_items + doc_hits, "iteration": iteration + 1}


async def evaluate_gap_node(state: SearchState) -> SearchState:
    """In Deep Research Mode, check if 1 extra targeted search pass is needed."""
    if not state.get("deep_research") or state.get("focus_mode") == "my_docs":
        return {"needs_more_info": False}
    if int(state.get("iteration", 0)) >= 2:
        return {"needs_more_info": False}

    raw = state.get("raw_results") or []
    if len(raw) >= 8:
        return {"needs_more_info": False}

    query = state.get("standalone_query") or state["raw_query"]
    try:
        reply, _ = await invoke_text(build_gap_check_messages(query, raw), deep=False)
        cleaned = reply.strip()
        if not cleaned or cleaned.upper().startswith("SUFFICIENT"):
            return {"needs_more_info": False}
        return {"needs_more_info": True, "gap_query": cleaned[:160]}
    except Exception:
        return {"needs_more_info": False}


async def rank_sources_node(state: SearchState) -> SearchState:
    """Rank gathered content with FAISS and assign [1], [2], ... citation indices."""
    query = state.get("standalone_query") or state["raw_query"]
    raw_results = state.get("raw_results") or []

    # Separate pre-ranked ChromaDB doc hits from web/academic results
    doc_hits = [r for r in raw_results if r.get("source_type") == "document"]
    web_hits = [r for r in raw_results if r.get("source_type") != "document"]

    ranked_web: list[dict] = []
    if web_hits:
        ranked_web = await rank_web_chunks(query, web_hits, top_k=6)
        if not ranked_web:
            # Fallback if pages blocked scraping: use search snippets directly
            for item in web_hits[:6]:
                ranked_web.append(
                    {
                        "title": item.get("title", "Source"),
                        "url": item.get("url", ""),
                        "domain": item.get("domain", ""),
                        "snippet": item.get("snippet", "")[:260],
                        "evidence_quote": item.get("snippet", "")[:500],
                        "chunk_text": item.get("raw_content") or item.get("snippet", ""),
                        "source_type": item.get("source_type", "web"),
                    }
                )

    combined = (doc_hits + ranked_web)[:8]
    for idx, src in enumerate(combined, start=1):
        src["citation_index"] = idx

    return {"ranked_sources": combined}
