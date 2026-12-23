"""Integration tests for WebsiteCrawler using mocked browser and HTTP responses."""

from __future__ import annotations

import asyncio

import httpx

from lead_enrichment.config import Settings
from lead_enrichment.crawler import FetchedPage, WebsiteCrawler, build_extraction_input
from lead_enrichment.domain import NormalizedDomain
from lead_enrichment.schemas import CrawlResult


def _mock_html(title: str, body: str, links: list[tuple[str, str]] = ()) -> str:
    anchors = " ".join(f'<a href="{href}">{label}</a>' for href, label in links)
    return (
        f"<html><head><title>{title}</title></head>"
        f"<body><main><h1>{title}</h1><p>{body}</p>{anchors}</main></body></html>"
    )


def test_crawler_respects_max_pages_depth_and_status_counts() -> None:
    pages = {
        "https://acme.com": FetchedPage(
            requested_url="https://acme.com",
            final_url="https://acme.com/",
            http_status_code=200,
            html=_mock_html(
                "Acme Home",
                "Acme builds developer tools for API workflows and cloud testing.",
                [
                    ("/about", "About"),
                    ("/pricing", "Pricing"),
                    ("/contact", "Contact"),
                    ("/missing", "Missing"),
                ],
            ),
        ),
        "https://acme.com/about": FetchedPage(
            requested_url="https://acme.com/about",
            final_url="https://acme.com/about",
            http_status_code=200,
            html=_mock_html(
                "About Acme",
                "Founded in 2020, Acme helps engineering teams collaborate on APIs.",
                [("/team", "Team")],
            ),
        ),
        "https://acme.com/pricing": FetchedPage(
            requested_url="https://acme.com/pricing",
            final_url="https://acme.com/pricing",
            http_status_code=200,
            html=_mock_html(
                "Pricing",
                "Simple plans for startups, growing teams, and global enterprises.",
            ),
        ),
        "https://acme.com/contact": FetchedPage(
            requested_url="https://acme.com/contact",
            final_url="https://acme.com/contact",
            http_status_code=404,
            html=None,
            error_message="HTTP 404",
        ),
    }

    async def fake_fetcher(url: str) -> FetchedPage:
        return pages.get(
            url,
            FetchedPage(requested_url=url, http_status_code=404, error_message="HTTP 404"),
        )

    async def http_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("robots.txt"):
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        return httpx.Response(404)

    settings = Settings(max_pages=3, max_crawl_depth=1, max_retries=0, max_concurrent_pages=2)
    domain = NormalizedDomain(
        input_domain="acme.com",
        canonical_domain="acme.com",
        canonical_url="https://acme.com",
    )

    async def run() -> CrawlResult:
        transport = httpx.MockTransport(http_handler)
        async with (
            httpx.AsyncClient(transport=transport) as client,
            WebsiteCrawler(settings, page_fetcher=fake_fetcher) as crawler,
        ):
            return await crawler.crawl_domain(domain, http_client=client)

    result = asyncio.run(run())
    assert result.domain == "acme.com"
    assert len(result.pages) == 3
    assert result.pages[0].page_category == "homepage"
    assert result.pages_succeeded == 2
    assert result.pages_failed == 1
    assert result.status == "partial_success"
    assert result.pages_discovered >= 5

    # Ensure CrawlResult serializes cleanly and maps to ExtractionInput without raw HTML.
    round_trip = CrawlResult.model_validate_json(result.model_dump_json())
    assert round_trip.pages_succeeded == 2
    extraction_input = build_extraction_input(round_trip)
    assert extraction_input.domain == "acme.com"
    assert len(extraction_input.pages) == 2
    for page in extraction_input.pages:
        assert "<html" not in page.clean_text.lower()


def test_crawler_records_failed_pages_and_isolates_domain_failures() -> None:
    async def fake_fetcher(url: str) -> FetchedPage:
        if "broken.example" in url:
            return FetchedPage(
                requested_url=url,
                http_status_code=403,
                error_message="HTTP 403",
            )
        return FetchedPage(
            requested_url=url,
            final_url=url,
            http_status_code=200,
            html=_mock_html("Good Co", "Good Co provides reliable cloud database hosting."),
        )

    settings = Settings(max_pages=2, max_crawl_depth=1, max_retries=0)
    domains = [
        NormalizedDomain("broken.example", "broken.example", "https://broken.example"),
        NormalizedDomain("good.example", "good.example", "https://good.example"),
    ]

    async def run() -> tuple[list[CrawlResult], int]:
        async with WebsiteCrawler(settings, page_fetcher=fake_fetcher) as crawler:
            results, metrics = await crawler.crawl_domains(domains)
            return results, metrics.total_domains_processed

    results, processed = asyncio.run(run())
    assert processed == 2
    assert results[0].domain == "broken.example"
    assert results[0].status == "failed"
    assert results[0].pages_failed == 1
    assert results[0].pages[0].http_status_code == 403
    assert results[1].domain == "good.example"
    assert results[1].status == "success"
    assert results[1].pages_succeeded == 1
