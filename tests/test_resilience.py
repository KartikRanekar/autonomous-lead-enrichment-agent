"""Phase 4 resilience, fallback, retry, evidence validation, and isolation tests."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx

from lead_enrichment.cli import _run_enrich
from lead_enrichment.confidence import calculate_confidence_score
from lead_enrichment.config import Settings
from lead_enrichment.crawler import FetchedPage, WebsiteCrawler, _parse_retry_after
from lead_enrichment.domain import NormalizedDomain
from lead_enrichment.evidence_validator import validate_and_enrich_evidence
from lead_enrichment.llm_extractor import GeminiExtractor
from lead_enrichment.schemas import (
    CrawledPage,
    CrawlResult,
    EmailCandidate,
    ExtractionInput,
    ICPItem,
    LLMExtraction,
    PreservedLink,
    SourceEvidence,
    TeamMember,
)


def _html(title: str, body: str) -> str:
    return (
        f"<html><head><title>{title}</title></head>"
        f"<body><main><h1>{title}</h1><p>{body}</p></main></body></html>"
    )


class _FakeModels:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def generate_content(self, **kwargs: object) -> object:
        self.calls += 1
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeClient:
    def __init__(self, responses: list[object]) -> None:
        self.models = _FakeModels(responses)


# 1–4. Timeouts, retry success, retry exhaustion, and Retry-After parsing
def test_parse_retry_after_caps_and_handles_invalid() -> None:
    assert _parse_retry_after("3", max_seconds=10.0) == 3.0
    assert _parse_retry_after("120", max_seconds=10.0) == 10.0
    assert _parse_retry_after("not-a-number", max_seconds=10.0) is None
    assert _parse_retry_after(None, max_seconds=10.0) is None


def test_playwright_timeout_then_httpx_fallback_succeeds() -> None:
    async def playwright_timeout(url: str) -> FetchedPage:
        return FetchedPage(
            requested_url=url,
            error_message="Playwright timeout: navigation exceeded 30000ms",
            retrieval_method="playwright",
        )

    async def http_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("robots.txt"):
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        return httpx.Response(
            200,
            text=_html("Acme Fallback", "Acme provides reliable API tools for developers."),
        )

    settings = Settings(max_pages=1, max_retries=0, max_retry_after_s=0.0)
    domain = NormalizedDomain("acme.com", "acme.com", "https://acme.com")

    async def run() -> CrawlResult:
        transport = httpx.MockTransport(http_handler)
        async with (
            httpx.AsyncClient(transport=transport) as client,
            WebsiteCrawler(settings, page_fetcher=playwright_timeout) as crawler,
        ):
            return await crawler.crawl_domain(domain, http_client=client)

    result = asyncio.run(run())
    assert result.status == "success"
    assert result.pages[0].retrieval_method == "httpx"
    assert result.pages[0].http_status_code == 200
    assert "reliable API tools" in result.pages[0].clean_text


def test_httpx_timeout_and_both_methods_fail() -> None:
    async def playwright_fail(url: str) -> FetchedPage:
        return FetchedPage(
            requested_url=url,
            error_message="Playwright timeout: exceeded limit",
            retrieval_method="playwright",
        )

    async def http_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("robots.txt"):
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        raise httpx.ReadTimeout("HTTPX read timed out")

    settings = Settings(max_pages=1, max_retries=0, max_retry_after_s=0.0)
    domain = NormalizedDomain("acme.com", "acme.com", "https://acme.com")

    async def run() -> CrawlResult:
        transport = httpx.MockTransport(http_handler)
        async with (
            httpx.AsyncClient(transport=transport) as client,
            WebsiteCrawler(settings, page_fetcher=playwright_fail) as crawler,
        ):
            return await crawler.crawl_domain(domain, http_client=client)

    result = asyncio.run(run())
    assert result.status == "failed"
    assert result.pages_failed == 1
    assert "Playwright timeout" in (result.pages[0].error_message or "")
    assert "HTTPX timeout" in (result.pages[0].error_message or "")


def test_retry_after_and_transient_recovery_with_httpx() -> None:
    calls = {"page": 0}

    async def playwright_fail(url: str) -> FetchedPage:
        return FetchedPage(requested_url=url, error_message="Playwright crash")

    async def http_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("robots.txt"):
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        calls["page"] += 1
        if calls["page"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(
            200,
            text=_html("Recovered", "Acme recovered after HTTP 429 rate limit."),
        )

    settings = Settings(max_pages=1, max_retries=1, max_retry_after_s=0.0)
    domain = NormalizedDomain("acme.com", "acme.com", "https://acme.com")

    async def run() -> CrawlResult:
        transport = httpx.MockTransport(http_handler)
        async with (
            httpx.AsyncClient(transport=transport) as client,
            WebsiteCrawler(settings, page_fetcher=playwright_fail) as crawler,
        ):
            return await crawler.crawl_domain(domain, http_client=client)

    result = asyncio.run(run())
    assert calls["page"] == 2
    assert result.status == "success"
    assert result.pages[0].retrieval_method == "httpx"


def test_http_403_404_do_not_trigger_httpx_fallback() -> None:
    httpx_page_calls = {"count": 0}

    async def playwright_403(url: str) -> FetchedPage:
        code = 403 if "forbidden" in url else 404
        return FetchedPage(
            requested_url=url,
            http_status_code=code,
            error_message=f"HTTP {code}",
        )

    async def http_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("robots.txt"):
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        httpx_page_calls["count"] += 1
        return httpx.Response(200, text="should not be called")

    settings = Settings(max_pages=1, max_retries=1, max_retry_after_s=0.0)

    async def run() -> tuple[CrawlResult, CrawlResult]:
        transport = httpx.MockTransport(http_handler)
        async with (
            httpx.AsyncClient(transport=transport) as client,
            WebsiteCrawler(settings, page_fetcher=playwright_403) as crawler,
        ):
            r403 = await crawler.crawl_domain(
                NormalizedDomain("forbidden.example", "forbidden.example", "https://forbidden.example"),
                http_client=client,
            )
            r404 = await crawler.crawl_domain(
                NormalizedDomain("missing.example", "missing.example", "https://missing.example"),
                http_client=client,
            )
            return r403, r404

    r403, r404 = asyncio.run(run())
    assert r403.pages[0].http_status_code == 403
    assert r404.pages[0].http_status_code == 404
    assert httpx_page_calls["count"] == 0


def test_http_5xx_retry_exhaustion() -> None:
    attempts = {"count": 0}

    async def playwright_503(url: str) -> FetchedPage:
        attempts["count"] += 1
        return FetchedPage(
            requested_url=url,
            http_status_code=503,
            error_message="HTTP 503 (Server error)",
        )

    settings = Settings(max_pages=1, max_retries=1, max_retry_after_s=0.0)
    domain = NormalizedDomain("down.example", "down.example", "https://down.example")

    async def http_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("robots.txt"):
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        return httpx.Response(503)

    async def run() -> CrawlResult:
        transport = httpx.MockTransport(http_handler)
        async with (
            httpx.AsyncClient(transport=transport) as client,
            WebsiteCrawler(settings, page_fetcher=playwright_503) as crawler,
        ):
            return await crawler.crawl_domain(domain, http_client=client)

    result = asyncio.run(run())
    assert attempts["count"] == 2
    assert result.status == "failed"
    assert result.pages[0].http_status_code == 503


# 11–12. Malformed LLM output & Pydantic validation recovery retry
def test_llm_validation_failure_triggers_single_correction_retry() -> None:
    page = CrawledPage(
        domain="acme.com",
        requested_url="https://acme.com/about",
        final_url="https://acme.com/about",
        title="About Acme",
        page_category="about",
        status="success",
        clean_text="Acme builds cloud API infrastructure. Engineering teams ship faster.",
        fetched_at=datetime(2026, 12, 23, 10, 0, tzinfo=UTC),
    )
    ext_input = ExtractionInput(domain="acme.com", pages=[page])

    invalid_first = SimpleNamespace(
        text='{"company_overview": "Only one sentence."}',
        usage_metadata=SimpleNamespace(
            prompt_token_count=50,
            candidates_token_count=10,
            total_token_count=60,
        ),
    )
    valid_second = SimpleNamespace(
        text=json.dumps(
            {
                "company_overview": (
                    "Acme builds cloud API infrastructure. "
                    "Engineering teams use it to ship software faster."
                ),
                "overview_evidence": [
                    {
                        "source_url": "https://acme.com/about",
                        "excerpt": "Acme builds cloud API infrastructure.",
                        "source_type": "official_website",
                    }
                ],
                "target_audience": [],
                "contact_points": [],
                "leadership": [],
            }
        ),
        usage_metadata=SimpleNamespace(
            prompt_token_count=80,
            candidates_token_count=40,
            total_token_count=120,
        ),
    )
    client = _FakeClient([invalid_first, valid_second])
    extractor = GeminiExtractor(Settings(max_retries=0), client=client)
    res = extractor.extract(ext_input)

    assert client.models.calls == 2
    assert res.validation_retried is True
    assert res.extraction is not None
    assert res.total_tokens == 180
    assert res.extraction.overview_evidence[0].retrieved_at == page.fetched_at


def test_llm_malformed_json_stops_after_one_correction_attempt() -> None:
    page = CrawledPage(
        domain="acme.com",
        requested_url="https://acme.com/",
        final_url="https://acme.com/",
        title="Home",
        page_category="homepage",
        status="success",
        clean_text="Acme builds cloud API tools for developers.",
    )
    client = _FakeClient(
        [
            SimpleNamespace(text="{not valid json", usage_metadata=None),
            SimpleNamespace(text="still broken", usage_metadata=None),
        ]
    )
    extractor = GeminiExtractor(Settings(max_retries=0), client=client)
    res = extractor.extract(ExtractionInput(domain="acme.com", pages=[page]))

    assert client.models.calls == 2
    assert res.validation_retried is True
    assert res.extraction is None
    assert res.errors


# 13–16. Evidence URL, excerpt support, LinkedIn provenance, missing timestamps
def test_evidence_validator_filters_bad_urls_excerpts_linkedin_and_populates_timestamps() -> None:
    ts = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)
    page_with_ts = CrawledPage(
        domain="acme.com",
        requested_url="https://acme.com/about",
        final_url="https://acme.com/about",
        title="About Acme",
        page_category="about",
        status="success",
        clean_text="Acme builds API automation tools. CEO Jane Doe founded Acme in 2020.",
        fetched_at=ts,
        preserved_links=[
            PreservedLink(
                url="https://www.linkedin.com/in/jane-doe",
                text="Jane Doe",
                link_type="linkedin_profile",
            )
        ],
    )
    page_no_ts = CrawledPage(
        domain="acme.com",
        requested_url="https://acme.com/pricing",
        final_url="https://acme.com/pricing",
        title="Pricing",
        page_category="pricing",
        status="success",
        clean_text="Enterprise teams can purchase annual licenses.",
        fetched_at=None,
    )

    extraction = LLMExtraction(
        company_overview=(
            "Acme builds API automation tools. "
            "It serves engineering teams and enterprises."
        ),
        overview_evidence=[
            SourceEvidence(
                source_url="https://acme.com/about",
                excerpt="Acme builds API automation tools.",
                source_type="official_website",
            ),
            SourceEvidence(
                source_url="https://invented.example/page",
                excerpt="Not actually retrieved.",
                source_type="official_website",
            ),
            SourceEvidence(
                source_url="https://acme.com/pricing",
                excerpt="Completely fabricated excerpt about flying cars and quantum pineapples.",
                source_type="official_website",
            ),
            SourceEvidence(
                source_url="https://acme.com/pricing",
                excerpt="Enterprise teams can purchase annual licenses.",
                source_type="official_website",
            ),
        ],
        target_audience=[
            ICPItem(
                description="Enterprise teams",
                evidence=[
                    SourceEvidence(
                        source_url="https://acme.com/pricing",
                        excerpt="Enterprise teams can purchase annual licenses.",
                        source_type="official_website",
                    )
                ],
            )
        ],
        leadership=[
            TeamMember(
                name="Jane Doe",
                role="CEO",
                linkedin_url="https://www.linkedin.com/in/jane-doe",
                evidence=[
                    SourceEvidence(
                        source_url="https://acme.com/about",
                        excerpt="CEO Jane Doe founded Acme in 2020.",
                        source_type="official_website",
                    )
                ],
                linkedin_evidence=[],
            ),
            TeamMember(
                name="Fake LinkedIn",
                role="CTO",
                linkedin_url="https://www.linkedin.com/in/guessed-cto",
                evidence=[],
                linkedin_evidence=[],
            ),
        ],
    )

    validated, report = validate_and_enrich_evidence(extraction, [page_with_ts, page_no_ts])
    assert report.removed == 2
    assert report.linkedin_removed == 1
    assert report.timestamps_populated == 2
    assert len(validated.overview_evidence) == 2
    assert validated.overview_evidence[0].retrieved_at == ts
    assert validated.overview_evidence[1].retrieved_at is None
    assert validated.leadership[0].linkedin_url == "https://www.linkedin.com/in/jane-doe"
    assert validated.leadership[1].linkedin_url is None


# 17. Confidence score sensitivity
def test_confidence_score_sensitive_to_crawl_status_and_evidence() -> None:
    page = CrawledPage(
        domain="acme.com",
        requested_url="https://acme.com/about",
        final_url="https://acme.com/about",
        title="About",
        page_category="about",
        status="success",
        clean_text="Acme builds cloud APIs for developers.",
    )
    valid_ev = SourceEvidence(
        source_url="https://acme.com/about",
        excerpt="Acme builds cloud APIs for developers.",
        source_type="official_website",
    )
    bogus_ev = SourceEvidence(
        source_url="https://acme.com/about",
        excerpt="Totally unrelated invented quantum spacecraft narrative.",
        source_type="official_website",
    )
    strong = LLMExtraction(
        company_overview="Acme builds cloud APIs. Developers ship faster.",
        overview_evidence=[valid_ev],
        target_audience=[ICPItem(description="Developers", evidence=[valid_ev])],
    )
    weak = LLMExtraction(
        company_overview="Acme builds cloud APIs. Developers ship faster.",
        overview_evidence=[bogus_ev],
        target_audience=[ICPItem(description="Developers", evidence=[bogus_ev])],
    )
    full_crawl = CrawlResult(
        domain="acme.com",
        status="success",
        pages=[page],
        pages_succeeded=1,
        pages_failed=0,
    )
    partial_crawl = CrawlResult(
        domain="acme.com",
        status="partial_success",
        pages=[page],
        pages_succeeded=1,
        pages_failed=3,
    )
    email = [
        EmailCandidate(
            email="sales@acme.com",
            source_url="https://acme.com/about",
            evidence="sales@acme.com",
        )
    ]

    score_full_strong = calculate_confidence_score(strong, [page], email, crawl_result=full_crawl)
    score_partial_strong = calculate_confidence_score(
        strong,
        [page],
        email,
        crawl_result=partial_crawl,
    )
    score_weak = calculate_confidence_score(weak, [page], [], crawl_result=full_crawl)
    assert score_full_strong > score_partial_strong > score_weak
    assert score_full_strong < 1.0


# 18–20. Controlled multi-domain failure simulation & isolation
def test_controlled_multi_domain_isolation_and_summary() -> None:
    async def fetcher(url: str) -> FetchedPage:
        if "broken.example" in url:
            return FetchedPage(
                requested_url=url,
                http_status_code=403,
                error_message="HTTP 403 (Access forbidden)",
            )
        return FetchedPage(
            requested_url=url,
            final_url=url,
            http_status_code=200,
            html=_html(
                "Good Co",
                "Good Co builds reliable APIs for engineering teams shipping cloud software "
                "across global distributed developer platforms.",
            ),
        )

    class _MixedExtractor(GeminiExtractor):
        def extract(self, extraction_input: ExtractionInput, **kwargs: object):  # type: ignore[override]
            if extraction_input.domain == "partial.example":
                raise RuntimeError("Simulated unexpected extractor crash")
            return super().extract(extraction_input, **kwargs)  # type: ignore[arg-type]

    valid_json = json.dumps(
        {
            "company_overview": (
                "Good Co builds reliable APIs for engineering teams. "
                "It accelerates modern cloud development."
            ),
            "overview_evidence": [
                {
                    "source_url": "https://good.example",
                    "excerpt": "Good Co builds reliable APIs for engineering teams.",
                    "source_type": "official_website",
                }
            ],
            "target_audience": [
                {
                    "description": "Engineering teams",
                    "evidence": [
                        {
                            "source_url": "https://good.example",
                            "excerpt": "Good Co builds reliable APIs for engineering teams.",
                            "source_type": "official_website",
                        }
                    ],
                }
            ],
            "contact_points": [],
            "leadership": [],
        }
    )
    settings = Settings(max_pages=1, max_retries=0, max_retry_after_s=0.0)
    fake_client = _FakeClient([SimpleNamespace(text=valid_json, usage_metadata=None)])
    crawler = WebsiteCrawler(settings, page_fetcher=fetcher)
    extractor = _MixedExtractor(settings, client=fake_client)

    run = asyncio.run(
        _run_enrich(
            settings,
            ["good.example", "partial.example", "broken.example", "invalid_domain"],
            extractor=extractor,
            crawler=crawler,
        )
    )

    assert run.execution_summary.total == 4
    assert run.execution_summary.accepted == 3
    assert run.execution_summary.rejected == 1
    assert run.execution_summary.success == 1
    assert run.execution_summary.failed == 2
    assert [c.canonical_domain for c in run.companies] == [
        "good.example",
        "partial.example",
        "broken.example",
    ]
    assert run.companies[0].status == "success"
    assert run.companies[1].status == "failed"
    assert "Simulated unexpected extractor crash" in run.companies[1].errors[0]
    assert run.companies[2].status == "failed"
    assert run.companies[2].extracted_data is None
