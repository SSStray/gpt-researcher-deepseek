import asyncio
from concurrent.futures import ThreadPoolExecutor
from email.utils import formatdate
from importlib.metadata import entry_points
from threading import Barrier
from unittest.mock import AsyncMock, Mock

import pytest
import requests
import gpt_researcher_deepseek as plugin

from gpt_researcher import GPTResearcher
from gpt_researcher.actions.retriever import get_retriever, get_retrievers
from gpt_researcher.config.config import Config
from gpt_researcher_deepseek import DeepSeekSearch


@pytest.fixture
def post(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.delenv("DEEPSEEK_SEARCH_CACHE", raising=False)
    monkeypatch.setattr(plugin, "sleep", Mock())
    post = Mock()
    post.return_value.json.return_value = {"results": []}
    monkeypatch.setattr(requests, "post", post)
    return post


@pytest.fixture
def enable_cache(monkeypatch):
    plugin._cached_fetch.cache_clear()
    monkeypatch.setenv("DEEPSEEK_SEARCH_CACHE", "1")
    yield
    plugin._cached_fetch.cache_clear()


def http_error(status, retry_after=None):
    response = requests.Response()
    response.status_code = status
    if retry_after is not None:
        response.headers["Retry-After"] = retry_after
    return requests.HTTPError("private error details", response=response)


def test_registered_plugin_resolves_through_gpt_researcher(monkeypatch, post):
    monkeypatch.setenv("RETRIEVER", "deepseek")
    points = entry_points(group="gpt_researcher.retrievers", name="deepseek")
    assert len(points) == 1
    assert next(iter(points)).load() is DeepSeekSearch
    assert get_retriever("deepseek") is DeepSeekSearch

    config = Config()
    assert config.parse_retrievers("deepseek") == ["deepseek"]
    assert get_retrievers({}, config) == [DeepSeekSearch]
    assert DeepSeekSearch.requires_scraping is True


def test_search_preserves_original_urls_and_ranked_results(post):
    post.return_value.json.return_value = {
        "results": [
            {"url": "https://example.org/article?a=1", "title": "Article", "snippet": "Preview", "summary": "Long summary"},
            {"url": "https://example.net/second", "title": "Second", "snippet": "Next"},
        ]
    }

    assert DeepSeekSearch("research").search(max_results=2) == [
        {"href": "https://example.org/article?a=1", "title": "Article", "body": "Preview"},
        {"href": "https://example.net/second", "title": "Second", "body": "Next"},
    ]
    post.assert_called_once_with(
        "https://api.deepseek.com/v1/tools/search",
        headers={"Authorization": "Bearer test-key", "Content-Type": "application/json"},
        json={"query": "research", "count": 2, "need_content": False},
        timeout=20,
    )


def test_query_domains_and_result_count_limit(post):
    DeepSeekSearch("research", [" github.com ", "docs.python.org", " "]).search(100)

    assert post.call_args.kwargs["json"] == {
        "query": "research site:github.com OR site:docs.python.org",
        "count": 50,
        "need_content": False,
    }


@pytest.mark.parametrize("query, domains, count", [
    ("", [], 7),
    ("  ", [], 7),
    ("a" * 129, [], 7),
    ("a" * 120, ["example.com"], 7),
    ("research", [], 0),
    ("research", [], -1),
])
def test_invalid_requests_do_not_call_api(post, query, domains, count):
    assert DeepSeekSearch(query, domains).search(count) == []
    post.assert_not_called()


def test_unicode_query_at_api_limit(post):
    query = "研究" * 64
    DeepSeekSearch(query).search()
    assert post.call_args.kwargs["json"]["query"] == query


def test_missing_key_does_not_call_api(post, monkeypatch, caplog):
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    assert DeepSeekSearch("research").search() == []
    post.assert_not_called()
    assert "DEEPSEEK_API_KEY" in caplog.text


@pytest.mark.parametrize("error", [requests.Timeout(), requests.ConnectionError(), requests.HTTPError()])
def test_http_failures_return_empty_results(post, error):
    post.side_effect = error
    assert DeepSeekSearch("research").search() == []


@pytest.mark.parametrize("status", [401, 402, 429, 503])
def test_http_status_is_logged_without_echoing_provider_data(post, caplog, status):
    post.return_value.raise_for_status.side_effect = http_error(status)
    assert DeepSeekSearch("private query").search() == []
    assert post.call_count == (2 if status in (429, 503) else 1)
    assert f"HTTP {status}" in caplog.text
    for private_text in ("private query", "private error details", "test-key"):
        assert private_text not in caplog.text


@pytest.mark.parametrize("error", [http_error(408), http_error(429), http_error(503), requests.ConnectTimeout()])
def test_retries_transient_failure_once(post, error):
    post.return_value.json.return_value = {"results": [{"url": "https://example.org/ok"}]}
    post.side_effect = [error, post.return_value]
    assert DeepSeekSearch("recover").search()[0]["href"] == "https://example.org/ok"
    assert len(post.call_args_list) == 2
    assert post.call_args_list[0] == post.call_args_list[1]
    plugin.sleep.assert_called_once()
    assert 0.5 <= plugin.sleep.call_args.args[0] <= 1.0


@pytest.mark.parametrize("header,delay", [
    ("2", 2), (formatdate(1003, usegmt=True), 3), ("0", 0),
    ("6", None), (formatdate(1030, usegmt=True), None), ("invalid", 0.75),
])
def test_respects_retry_after_without_exceeding_wait_budget(post, monkeypatch, header, delay):
    monkeypatch.setattr(plugin, "time", lambda: 1000)
    monkeypatch.setattr(plugin, "uniform", lambda low, high: 0.75)
    post.side_effect = [http_error(429, header), post.return_value]
    DeepSeekSearch("wait").search()
    if delay is None:
        plugin.sleep.assert_not_called()
        assert post.call_count == 1
    else:
        plugin.sleep.assert_called_once_with(delay)
        assert post.call_count == 2


def test_read_timeout_is_not_replayed(post):
    post.side_effect = requests.ReadTimeout()
    assert DeepSeekSearch("read timed out").search() == []
    assert post.call_count == 1


def test_cache_is_opt_in(post):
    for _ in range(2):
        DeepSeekSearch("fresh").search()
    assert post.call_count == 2


def test_cache_expires_and_callers_cannot_mutate_stored_results(post, enable_cache, monkeypatch):
    now = Mock(return_value=10)
    monkeypatch.setattr(plugin, "monotonic", now)
    url = "https://example.org/first"
    post.return_value.json.return_value = {"results": [{"url": url}]}
    DeepSeekSearch("news").search()[0]["href"] = "edited by caller"
    now.return_value = 69
    assert DeepSeekSearch("news").search()[0]["href"] == url
    assert post.call_count == 1
    now.return_value = 70
    post.return_value.json.return_value = {"results": []}
    assert DeepSeekSearch("news").search() == []
    assert post.call_count == 2


def test_cache_separates_accounts_queries_domains_and_counts(post, enable_cache, monkeypatch):
    DeepSeekSearch("research", ["site.org"]).search(5)
    DeepSeekSearch("research", ["site.org"]).search(5)
    DeepSeekSearch("research", ["site.org"]).search(2)
    DeepSeekSearch("research", ["other.org"]).search(5)
    DeepSeekSearch("different", ["site.org"]).search(5)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "another-key")
    DeepSeekSearch("research", ["site.org"]).search(5)
    assert post.call_count == 5


@pytest.mark.parametrize("failure", [http_error(401), {"bad": "response"}, {"results": [{"url": None}]}])
def test_failure_does_not_poison_cache(post, enable_cache, failure):
    if isinstance(failure, Exception):
        post.side_effect = [failure, post.return_value]
    else:
        post.return_value.json.side_effect = [failure, {"results": []}]
    for _ in range(3):
        assert DeepSeekSearch("retry later").search() == []
    assert post.call_count == 2


def test_cache_bound_evicts_old_queries(post, enable_cache):
    for i in range(129):
        DeepSeekSearch(str(i)).search()
    DeepSeekSearch("128").search()
    DeepSeekSearch("0").search()
    assert post.call_count == 130


def test_concurrent_successful_searches_share_one_request(post, enable_cache):
    start = Barrier(4)
    post.return_value.json.return_value = {"results": [{"url": "https://example.org/shared"}]}

    def search():
        start.wait(timeout=5)
        return DeepSeekSearch("same query").search()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(search) for _ in range(4)]
        assert all(f.result(timeout=5)[0]["href"].endswith("/shared") for f in futures)
    assert post.call_count == 1


def test_invalid_json_returns_empty_results(post, caplog):
    post.return_value.json.side_effect = requests.exceptions.JSONDecodeError("invalid JSON", "", 0)
    assert DeepSeekSearch("research").search() == []
    assert "invalid JSON" in caplog.text


@pytest.mark.parametrize("payload", [None, [], {}, {"results": None}, {"results": {}}])
def test_unexpected_response_shapes_return_empty_results(post, payload):
    post.return_value.json.return_value = payload
    assert DeepSeekSearch("research").search() == []


def test_malformed_rows_are_skipped_and_result_count_is_respected(post):
    post.return_value.json.return_value = {
        "results": [
            None,
            {"url": None},
            {"url": 42},
            {"url": " "},
            {"url": "https://example.org", "title": None, "snippet": []},
            {"url": "https://example.net"},
        ]
    }
    assert DeepSeekSearch("research").search(1) == [
        {"href": "https://example.org", "title": "", "body": ""},
    ]


def test_report_prompt_contains_fetched_page_and_original_url(post, monkeypatch):
    url = "https://example.org/paper?edition=2&lang=en#results"
    preview = "Preview supplied by search."
    article = "The full article contains an observation absent from the preview."
    post.return_value.json.return_value = {
        "results": [{"url": url, "title": "Study", "snippet": preview}]
    }
    monkeypatch.setenv("RETRIEVER", "deepseek")
    monkeypatch.setenv("CONTEXT_FILTER", "none")
    monkeypatch.setenv("CURATE_SOURCES", "false")
    monkeypatch.setenv("IMAGE_GENERATION_ENABLED", "false")
    monkeypatch.setattr("gpt_researcher.skills.researcher.plan_research_outline", AsyncMock(return_value=[]))

    fetched = []

    async def scrape(urls, *args, **kwargs):
        fetched.extend(urls)
        return [{"url": link, "title": "Study", "raw_content": article} for link in urls], []

    monkeypatch.setattr("gpt_researcher.skills.browser.scrape_urls", scrape)
    writer = AsyncMock(return_value="Offline report.")
    monkeypatch.setattr("gpt_researcher.actions.report_generation.create_chat_completion", writer)
    agent = GPTResearcher(query="Summarize the study", agent="Researcher", role="Read the sources.")

    async def research_and_write():
        await agent.conduct_research()
        await agent.write_report()

    asyncio.run(research_and_write())
    assert fetched == [url]
    assert agent.get_source_urls() == [url]
    writer.assert_awaited_once()
    prompt = writer.await_args.kwargs["messages"][-1]["content"]
    assert url in prompt
    assert article in prompt
    assert preview not in prompt
