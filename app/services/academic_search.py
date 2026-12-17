"""Free Academic Research Mode using arXiv and OpenAlex public APIs."""

import asyncio
import logging
from urllib.parse import quote
import xml.etree.ElementTree as ET
import httpx

logger = logging.getLogger(__name__)
TIMEOUT = 8.0


async def _search_arxiv(client: httpx.AsyncClient, query: str, limit: int = 4) -> list[dict]:
    url = (
        f"https://export.arxiv.org/api/query?search_query=all:{quote(query)}"
        f"&start=0&max_results={limit}"
    )
    try:
        resp = await client.get(url)
        if resp.status_code != 200:
            return []
        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        results: list[dict] = []
        for entry in root.findall("atom:entry", ns):
            title = (entry.findtext("atom:title", "", ns) or "").strip().replace("\n", " ")
            summary = (entry.findtext("atom:summary", "", ns) or "").strip().replace("\n", " ")
            link = (entry.findtext("atom:id", "", ns) or "").strip()
            published = (entry.findtext("atom:published", "", ns) or "")[:4]
            authors = [
                a.findtext("atom:name", "", ns)
                for a in entry.findall("atom:author", ns)[:3]
            ]
            author_str = ", ".join(a for a in authors if a)
            snippet = f"[{published}] {author_str} — {summary[:600]}"
            if title and link:
                results.append(
                    {
                        "title": title,
                        "url": link,
                        "domain": "arxiv.org",
                        "snippet": snippet,
                        "raw_content": f"Title: {title}\nAuthors: {author_str}\nYear: {published}\nAbstract: {summary}",
                        "source_type": "academic",
                    }
                )
        return results
    except Exception as exc:
        logger.warning("arXiv search failed: %s", exc)
        return []


def _rebuild_openalex_abstract(inv_index: dict | None) -> str:
    if not isinstance(inv_index, dict) or not inv_index:
        return ""
    words: dict[int, str] = {}
    for word, positions in inv_index.items():
        for pos in positions:
            words[pos] = word
    return " ".join(words[i] for i in sorted(words))


async def _search_openalex(client: httpx.AsyncClient, query: str, limit: int = 4) -> list[dict]:
    url = f"https://api.openalex.org/works?search={quote(query)}&per-page={limit}"
    try:
        resp = await client.get(url, headers={"User-Agent": "PerplexityClone/1.0"})
        if resp.status_code != 200:
            return []
        data = resp.json()
        results: list[dict] = []
        for work in data.get("results", []):
            title = (work.get("title") or "").strip()
            doi = work.get("doi") or work.get("id") or ""
            year = work.get("publication_year") or ""
            citations = work.get("cited_by_count", 0)
            authors = [
                a.get("author", {}).get("display_name", "")
                for a in (work.get("authorships") or [])[:3]
            ]
            author_str = ", ".join(a for a in authors if a)
            abstract = _rebuild_openalex_abstract(work.get("abstract_inverted_index"))
            snippet = f"[{year} | Cited by {citations}] {author_str} — {abstract[:500]}"
            if title and doi:
                results.append(
                    {
                        "title": title,
                        "url": doi,
                        "domain": "openalex.org",
                        "snippet": snippet,
                        "raw_content": f"Title: {title}\nAuthors: {author_str}\nYear: {year}\nCited by: {citations}\nAbstract: {abstract}",
                        "source_type": "academic",
                    }
                )
        return results
    except Exception as exc:
        logger.warning("OpenAlex search failed: %s", exc)
        return []


async def search_academic(query: str) -> list[dict]:
    """Query arXiv and OpenAlex concurrently and merge unique research papers."""
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        arxiv_res, openalex_res = await asyncio.gather(
            _search_arxiv(client, query, limit=4),
            _search_openalex(client, query, limit=4),
        )
    merged: list[dict] = []
    seen_titles: set[str] = set()
    for item in arxiv_res + openalex_res:
        key = item["title"].lower()
        if key not in seen_titles:
            seen_titles.add(key)
            merged.append(item)
    return merged[:6]
