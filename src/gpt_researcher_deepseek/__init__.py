"""DeepSeek Web Search retriever for GPT Researcher."""

import logging
import os
from datetime import timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from random import uniform
from threading import Condition
from time import monotonic, sleep, time

import requests
from cachetools import TTLCache, cached
from gpt_researcher.retrievers.base import BaseRetriever

logger = logging.getLogger(__name__)

SEARCH_URL = "https://api.deepseek.com/v1/tools/search"
MAX_QUERY_LENGTH = 128
MAX_RESULT_COUNT = 50
MAX_RETRY_WAIT = 5


def _retry_delay(error: requests.RequestException) -> float | None:
    if isinstance(error, requests.HTTPError):
        response = error.response
        if response is None:
            return None
        status = response.status_code
        if status not in (408, 429) and not 500 <= status < 600:
            return None
        value = response.headers.get("Retry-After", "").strip()
        if value:
            try:
                if value.isascii() and value.isdecimal():
                    delay = float(value)
                else:
                    when = parsedate_to_datetime(value)
                    if when.tzinfo is None:
                        when = when.replace(tzinfo=timezone.utc)
                    delay = max(0.0, when.timestamp() - time())
            except (ValueError, TypeError, OverflowError):
                pass
            else:
                return delay if delay <= MAX_RETRY_WAIT else None
    return uniform(0.5, 1.0)


def _post(query: str, count: int, api_key: str) -> requests.Response:
    response = requests.post(
        SEARCH_URL,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"query": query, "count": count, "need_content": False},
        timeout=20,
    )
    response.raise_for_status()
    return response


def _fetch(query: str, count: int, api_key: str) -> list[dict[str, str]]:
    try:
        response = _post(query, count, api_key)
    except (requests.ConnectTimeout, requests.HTTPError) as exc:
        delay = _retry_delay(exc)
        if delay is None:
            raise
        sleep(delay)
        response = _post(query, count, api_key)

    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError("Missing search results array")

    results = []
    for item in payload["results"]:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        if not isinstance(url, str) or not url.strip():
            continue
        title = item.get("title")
        snippet = item.get("snippet")
        results.append({
            "href": url,
            "title": title if isinstance(title, str) else "",
            "body": snippet if isinstance(snippet, str) else "",
        })
        if len(results) == count:
            break
    if payload["results"] and not results:
        raise ValueError("No usable result URLs")
    return results


def _cache_key(query: str, count: int, api_key: str):
    return query, count, sha256(api_key.encode()).digest()


_cached_fetch = cached(
    cache=TTLCache(maxsize=128, ttl=60, timer=lambda: monotonic()),
    key=_cache_key,
    condition=Condition(),
)(_fetch)


class DeepSeekSearch(BaseRetriever):
    """Return ranked search links and snippets for GPT Researcher to scrape."""

    requires_scraping = True

    def __init__(self, query: str, query_domains: list[str] | None = None):
        self.query = query
        self.query_domains = query_domains or []
        self.api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()

    def search(self, max_results: int = 7) -> list[dict[str, str]]:
        if max_results <= 0:
            return []

        if not self.api_key:
            logger.warning("DEEPSEEK_API_KEY is missing. Skipping DeepSeek search.")
            return []

        query = self.query.strip()
        domains = [
            domain.strip()
            for domain in self.query_domains
            if isinstance(domain, str) and domain.strip()
        ]
        if not query:
            return []
        if domains:
            domain_filter = " OR ".join(f"site:{domain}" for domain in domains)
            query = f"{query} {domain_filter}"
        if len(query) > MAX_QUERY_LENGTH:
            logger.warning(
                "DeepSeek search query is %d characters including site filters (limit %d). "
                "Shorten the query or reduce the number of domains.",
                len(query), MAX_QUERY_LENGTH,
            )
            return []

        count = min(max_results, MAX_RESULT_COUNT)
        try:
            if os.environ.get("DEEPSEEK_SEARCH_CACHE") == "1":
                rows = _cached_fetch(query, count, self.api_key)
                return [row.copy() for row in rows]
            return _fetch(query, count, self.api_key)
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            logger.warning("DeepSeek search failed with HTTP %s.", status)
            return []
        except ValueError:
            logger.warning("DeepSeek returned invalid JSON or an unexpected search response.")
            return []
        except requests.RequestException as exc:
            logger.warning("DeepSeek search failed (%s).", type(exc).__name__)
            return []
