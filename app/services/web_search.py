"""Web search service: Tavily (primary) with free DuckDuckGo fallback + media search."""

import asyncio
import logging
from urllib.parse import urlparse
from ddgs import DDGS
from tavily import TavilyClient

from app.config import settings

logger = logging.getLogger(__name__)


def extract_domain(url: str) -> str:
    """Return clean domain name without www. prefix."""
    host = urlparse(url).hostname or ""
    return host.removeprefix("www.") or "web"


def _tavily_sync(query: str, max_results: int, days: int | None = None) -> list[dict]:
    client = TavilyClient(api_key=settings.tavily_api_key.strip())
    kwargs: dict = {
        "query": query,
        "max_results": max_results,
        "include_raw_content": False,
        "search_depth": "advanced",
    }
    if days is not None:
        kwargs["days"] = days
    resp = client.search(**kwargs)
    items = resp.get("results", [])
    return [
        {
            "title": item.get("title") or extract_domain(item.get("url", "")),
            "url": item.get("url", ""),
            "domain": extract_domain(item.get("url", "")),
            "snippet": item.get("content", ""),
            "raw_content": item.get("content", ""),
            "source_type": "web",
        }
        for item in items
        if item.get("url")
    ]


def _ddg_sync(query: str, max_results: int, timelimit: str | None = None) -> list[dict]:
    """Run free metasearch via ddgs with timeout=12 and multi-backend fallback."""
    backends = ["auto", "bing", "wikipedia"]
    results = []
    for backend in backends:
        try:
            results = list(
                DDGS(timeout=12).text(
                    query,
                    max_results=max_results,
                    timelimit=timelimit,
                    backend=backend,
                )
                or []
            )
            if results:
                break
        except Exception as exc:
            logger.warning("ddgs backend=%s failed (%s)", backend, exc)

    output: list[dict] = []
    for item in results:
        url = item.get("href") or item.get("url") or ""
        if not url:
            continue
        output.append(
            {
                "title": item.get("title") or extract_domain(url),
                "url": url,
                "domain": extract_domain(url),
                "snippet": item.get("body") or item.get("snippet") or "",
                "raw_content": "",
                "source_type": "web",
            }
        )
    return output


async def search_web(
    query: str,
    focus_mode: str = "all_web",
    max_results: int | None = None,
) -> list[dict]:
    """Search the web via Tavily if configured, falling back to DuckDuckGo."""
    limit = max_results or settings.max_web_sources
    effective_query = query
    days: int | None = None
    timelimit: str | None = None

    if focus_mode == "code":
        effective_query = f"{query} documentation github stackoverflow"
    elif focus_mode == "news":
        days = 7
        timelimit = "w"

    if settings.tavily_api_key.strip():
        try:
            results = await asyncio.to_thread(_tavily_sync, effective_query, limit, days)
            if results:
                return results
        except Exception as exc:
            logger.warning("Tavily search failed (%s); falling back to DuckDuckGo.", exc)

    try:
        return await asyncio.to_thread(_ddg_sync, effective_query, limit, timelimit)
    except Exception as exc:
        logger.warning("DuckDuckGo search failed: %s", exc)
        return []


def _ddg_media_sync(query: str) -> dict[str, list[dict]]:
    ddgs = DDGS(timeout=12)
    try:
        images_raw = list(ddgs.images(query, max_results=6) or [])
    except Exception:
        images_raw = []
    try:
        videos_raw = list(ddgs.videos(query, max_results=4) or [])
    except Exception:
        videos_raw = []

    images = [
        {
            "title": img.get("title", ""),
            "image_url": img.get("image", ""),
            "thumbnail": img.get("thumbnail", "") or img.get("image", ""),
            "source_url": img.get("url", ""),
        }
        for img in images_raw
        if img.get("image") or img.get("thumbnail")
    ]
    videos = [
        {
            "title": vid.get("title", ""),
            "url": vid.get("content", "") or vid.get("url", ""),
            "publisher": vid.get("publisher", ""),
            "duration": vid.get("duration", ""),
        }
        for vid in videos_raw
        if vid.get("content") or vid.get("url")
    ]
    return {"images": images, "videos": videos}


async def search_media(query: str) -> dict[str, list[dict]]:
    """Fetch image thumbnails and video links for the right-hand UI rail."""
    try:
        return await asyncio.to_thread(_ddg_media_sync, query)
    except Exception as exc:
        logger.warning("Media search failed: %s", exc)
        return {"images": [], "videos": []}
