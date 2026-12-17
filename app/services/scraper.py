"""Async web page scraper with SSRF protection and trafilatura text cleaning."""

import asyncio
import ipaddress
import socket
from urllib.parse import urlparse
import httpx
import trafilatura

SCRAPE_TIMEOUT_SEC = 6.0
MAX_PAGE_CHARS = 15000
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0 Safari/537.36"
    )
}


def is_safe_public_url(url: str) -> bool:
    """Block non-HTTP(S) schemes and private/loopback IP addresses (SSRF defense)."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return False

        host = parsed.hostname.lower()
        if host in {"localhost", "0.0.0.0"} or host.endswith(".local"):
            return False

        for info in socket.getaddrinfo(host, None):
            ip_str = info[4][0].split("%")[0]
            ip_obj = ipaddress.ip_address(ip_str)
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_reserved
                or ip_obj.is_multicast
            ):
                return False
        return True
    except Exception:
        return False


async def fetch_clean_text(client: httpx.AsyncClient, url: str) -> str:
    """Download a single URL safely and extract clean main text."""
    safe = await asyncio.to_thread(is_safe_public_url, url)
    if not safe:
        return ""

    try:
        resp = await client.get(url, headers=HEADERS, follow_redirects=True)
        if resp.status_code != 200:
            return ""
        content_type = resp.headers.get("content-type", "").lower()
        if "text/html" not in content_type and "text/plain" not in content_type:
            return ""

        extracted = await asyncio.to_thread(
            trafilatura.extract,
            resp.text,
            include_comments=False,
            include_tables=True,
        )
        text = (extracted or "").strip()
        return text[:MAX_PAGE_CHARS]
    except Exception:
        return ""


async def scrape_urls(urls: list[str]) -> dict[str, str]:
    """Fetch multiple URLs concurrently and map each URL to its extracted clean text."""
    unique_urls = list(dict.fromkeys(u for u in urls if u))
    if not unique_urls:
        return {}

    async with httpx.AsyncClient(timeout=SCRAPE_TIMEOUT_SEC) as client:
        tasks = [fetch_clean_text(client, u) for u in unique_urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    output: dict[str, str] = {}
    for url, res in zip(unique_urls, results):
        output[url] = res if isinstance(res, str) else ""
    return output
