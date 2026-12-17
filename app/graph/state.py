"""Shared state definition for the LangGraph search & research workflow."""

from typing import TypedDict


class SearchState(TypedDict, total=False):
    """State passed between LangGraph nodes during search orchestration."""

    raw_query: str
    standalone_query: str
    focus_mode: str
    deep_research: bool
    preferred_model: str | None
    history: list[dict[str, str]]
    document_ids: list[str]

    # Deep Research & Compare helpers
    sub_queries: list[str]
    raw_results: list[dict]
    iteration: int
    needs_more_info: bool
    gap_query: str

    # Ranked numbered sources ([1], [2], ...) ready for LLM & UI
    ranked_sources: list[dict]
    status_log: list[str]
