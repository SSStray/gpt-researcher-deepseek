# GPT Researcher DeepSeek Retriever

[![PyPI version](https://img.shields.io/pypi/v/gpt-researcher-deepseek?label=PyPI&logo=pypi&logoColor=white)](https://pypi.org/project/gpt-researcher-deepseek/)
[![CI status](https://img.shields.io/github/actions/workflow/status/SSStray/gpt-researcher-deepseek/test.yml?branch=main&label=CI&logo=githubactions&logoColor=white)](https://github.com/SSStray/gpt-researcher-deepseek/actions/workflows/test.yml)
[![Python requirement](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fpypi.org%2Fpypi%2Fgpt-researcher-deepseek%2Fjson&query=%24.info.requires_python&label=Python&logo=python&logoColor=white&color=3776AB)](https://github.com/SSStray/gpt-researcher-deepseek/blob/main/pyproject.toml)

A GPT Researcher plugin for the [DeepSeek Web Search API](https://api-docs.deepseek.com/guides/search/).
It preserves the provider's original page URLs so GPT Researcher can retrieve the pages and cite them in research reports.

## Installation

Use Python 3.12 or newer in the same environment as GPT Researcher 0.16.1 or newer.
Install the plugin from [PyPI](https://pypi.org/project/gpt-researcher-deepseek/).

```bash
python -m pip install gpt-researcher-deepseek
```

To try a local checkout, run `python -m pip install .` from the directory containing `pyproject.toml`.
Select the retriever and set its API key in the environment where GPT Researcher runs.

```bash
export RETRIEVER=deepseek
export DEEPSEEK_API_KEY="your-deepseek-api-key"
```

The installed package registers `deepseek` through the `gpt_researcher.retrievers` entry-point group.
To also use GPT Researcher's built-in DuckDuckGo retriever, install its dependency with
`python -m pip install "ddgs>=9.0.0"` and set `RETRIEVER=deepseek,duckduckgo`.

## Usage

```python
import asyncio
from gpt_researcher import GPTResearcher

query = "Python asyncio TaskGroup"
agent = GPTResearcher(query=query)
results = asyncio.run(agent.quick_search(query, query_domains=["docs.python.org"], all_retrievers=True))
for row in results:
    print(row["title"], row["href"])
```

The example queries every configured retriever. With `RETRIEVER=deepseek` it calls DeepSeek alone.
Full research runs use GPT Researcher's scraping pipeline to fetch the pages behind the links and snippets.
DeepSeek accepts at most 50 results and 128 Unicode characters per query, including domain filters.
Blank or oversized queries and failed requests return an empty list so another configured provider can continue.
For an oversized query, shorten the search terms or use fewer domain filters.
For HTTP 401, check the API key. For 402, check the account balance. For 429, wait before retrying.
DeepSeek bills per successful search. A full research run can issue multiple searches and uses the language model configured in GPT Researcher. [DeepSeek billing and limits](https://api-docs.deepseek.com/guides/search/#billing)

### Retries and caching

The plugin retries once after a connection timeout or an HTTP 408, 429 or 5xx response.
It normally waits 0.5–1 second. When the service sends a valid `Retry-After`, the plugin
honors delays up to 5 seconds. Longer delays end this search so the research run can
continue. Read timeouts return immediately because the service may already have processed
the request.

Set `DEEPSEEK_SEARCH_CACHE=1` to reuse successful searches for 60 seconds in the current
process. The cache is off by default for fresh results. It holds up to 128 entries and
matches the API key, final query (including domain filters) and result count.
Concurrent identical searches share a successful lookup. A valid empty result is cached.
Request failures and invalid responses are eligible for a fresh lookup immediately.

## Development

```bash
pip install -e '.[test]'
python -m pytest
```

The tests run without API keys. An integration test runs `conduct_research()` and `write_report()` with offline fixtures and checks that the report prompt receives the fetched text and its original URL.

Related upstream feature request: [GPT Researcher #2399](https://github.com/assafelovic/gpt-researcher/issues/2399).
