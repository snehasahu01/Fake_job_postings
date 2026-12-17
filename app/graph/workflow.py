"""Compiled LangGraph retrieval workflow + async SSE event streamer."""

from collections.abc import AsyncIterator
import json
from langgraph.graph import END, START, StateGraph

from app.graph.nodes import (
    evaluate_gap_node,
    plan_queries_node,
    rank_sources_node,
    retrieve_node,
    rewrite_query_node,
)
from app.graph.prompts import (
    build_answer_messages,
    build_related_questions_messages,
)
from app.graph.state import SearchState
from app.services.llm_router import invoke_text, stream_text


def _gap_route(state: SearchState) -> str:
    return "retrieve" if state.get("needs_more_info") else "rank"


def build_research_graph():
    """Compile the LangGraph pipeline for retrieval, Deep Research, and Compare modes."""
    builder = StateGraph(SearchState)
    builder.add_node("rewrite", rewrite_query_node)
    builder.add_node("plan", plan_queries_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("evaluate_gap", evaluate_gap_node)
    builder.add_node("rank", rank_sources_node)

    builder.add_edge(START, "rewrite")
    builder.add_edge("rewrite", "plan")
    builder.add_edge("plan", "retrieve")
    builder.add_edge("retrieve", "evaluate_gap")
    builder.add_conditional_edges(
        "evaluate_gap",
        _gap_route,
        {"retrieve": "retrieve", "rank": "rank"},
    )
    builder.add_edge("rank", END)
    return builder.compile()


research_graph = build_research_graph()


def format_sse(event_name: str, data: dict | list) -> str:
    """Format an SSE frame compatible with EventSource/fetch ReadableStream parsers."""
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_search_events(
    query: str,
    focus_mode: str,
    deep_research: bool,
    preferred_model: str | None,
    history: list[dict[str, str]],
    document_ids: list[str],
) -> AsyncIterator[tuple[str, dict | list]]:
    """Run LangGraph retrieval and yield structured search events until completion."""
    yield ("status", {"step": "Understanding query..."})

    initial_state: SearchState = {
        "raw_query": query,
        "focus_mode": focus_mode,
        "deep_research": deep_research,
        "preferred_model": preferred_model,
        "history": history,
        "document_ids": document_ids,
        "iteration": 0,
    }

    if focus_mode == "my_docs":
        yield ("status", {"step": "Searching uploaded PDF & DOCX documents..."})
    elif focus_mode == "academic":
        yield ("status", {"step": "Searching arXiv & OpenAlex papers..."})
    elif deep_research:
        yield ("status", {"step": "Planning Deep Research sub-queries & searching..."})
    elif focus_mode == "compare":
        yield ("status", {"step": "Searching sources for side-by-side comparison..."})
    else:
        yield ("status", {"step": "Searching the web & reading pages..."})

    final_state = await research_graph.ainvoke(initial_state)
    standalone_query = final_state.get("standalone_query") or query
    ranked_sources = final_state.get("ranked_sources") or []

    yield ("status", {"step": f"Ranked {len(ranked_sources)} sources. Generating answer..."})

    # Public source payload for UI cards & Evidence view
    public_sources = [
        {
            "citation_index": s["citation_index"],
            "title": s["title"],
            "url": s["url"],
            "domain": s["domain"],
            "snippet": s["snippet"],
            "evidence_quote": s.get("evidence_quote", ""),
            "source_type": s.get("source_type", "web"),
        }
        for s in ranked_sources
    ]
    yield ("sources", public_sources)

    answer_messages = build_answer_messages(
        query=standalone_query,
        sources=ranked_sources,
        focus_mode=focus_mode,
        deep_research=deep_research,
        history=history,
    )

    full_answer_parts: list[str] = []
    model_used = preferred_model or ("deep" if deep_research else "fast")
    async for token, used_model in stream_text(
        answer_messages,
        preferred_model=preferred_model,
        deep=deep_research,
    ):
        model_used = used_model
        full_answer_parts.append(token)
        yield ("token", {"text": token})

    full_answer = "".join(full_answer_parts).strip()

    # Generate 3 clickable Related Questions
    related_questions: list[str] = []
    try:
        rel_text, _ = await invoke_text(
            build_related_questions_messages(standalone_query, full_answer),
            preferred_model=preferred_model,
            deep=False,
        )
        related_questions = [
            ln.strip("-*0123456789. ").strip()
            for ln in rel_text.splitlines()
            if ln.strip()
        ][:3]
    except Exception:
        related_questions = []

    yield ("related", {"questions": related_questions})
    yield (
        "internal_complete",
        {
            "answer": full_answer,
            "sources": public_sources,
            "related_questions": related_questions,
            "model_used": model_used,
            "standalone_query": standalone_query,
        },
    )
