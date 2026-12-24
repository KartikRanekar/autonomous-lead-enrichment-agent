"""Phase 5 mocked tests: LangGraph, LangSmith, Tavily fallback, metrics, and fallback."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import patch

from lead_enrichment.config import Settings
from lead_enrichment.crawler import FetchedPage, WebsiteCrawler
from lead_enrichment.evidence_validator import validate_and_enrich_evidence
from lead_enrichment.llm_extractor import GeminiExtractor
from lead_enrichment.pipeline import (
    ProcessingResult,
    build_langgraph_workflow,
    run_enrichment_pipeline,
)
from lead_enrichment.schemas import (
    CrawledPage,
    EmailCandidate,
    ICPItem,
    LLMExtraction,
    PreservedLink,
    SourceEvidence,
    TeamMember,
)
from lead_enrichment.tavily_fallback import (
    MissingInfoAssessment,
    TavilyFallbackService,
    assess_missing_information,
)
from lead_enrichment.tracing import TracingState, configure_langsmith, trace_span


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


class _FakeGeminiClient:
    def __init__(self, responses: list[object]) -> None:
        self.models = _FakeModels(responses)


class _FakeTavilyClient:
    def __init__(self, response: dict | Exception) -> None:
        self._response = response
        self.calls = 0

    def search(self, **kwargs: object) -> dict:
        self.calls += 1
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def _complete_payload(url: str, text: str) -> str:
    return json.dumps(
        {
            "company_overview": (
                "Acme builds developer APIs for modern engineering teams. "
                "It automates testing and collaboration across cloud services."
            ),
            "overview_evidence": [
                {
                    "source_url": url,
                    "excerpt": text,
                    "source_type": "official_website",
                }
            ],
            "target_audience": [
                {
                    "description": "Engineering teams",
                    "evidence": [
                        {
                            "source_url": url,
                            "excerpt": text,
                            "source_type": "official_website",
                        }
                    ],
                }
            ],
            "contact_points": [],
            "leadership": [
                {
                    "name": "Jane Doe",
                    "role": "CEO",
                    "linkedin_url": "https://www.linkedin.com/in/jane-doe",
                    "evidence": [
                        {
                            "source_url": url,
                            "excerpt": "CEO Jane Doe",
                            "source_type": "official_website",
                        }
                    ],
                    "linkedin_evidence": [
                        {
                            "source_url": url,
                            "excerpt": "https://www.linkedin.com/in/jane-doe",
                            "source_type": "official_website",
                        }
                    ],
                }
            ],
        }
    )


def _missing_leader_payload(url: str, text: str) -> str:
    return json.dumps(
        {
            "company_overview": (
                "Acme builds developer APIs for modern engineering teams. "
                "It automates testing and collaboration across cloud services."
            ),
            "overview_evidence": [
                {
                    "source_url": url,
                    "excerpt": text,
                    "source_type": "official_website",
                }
            ],
            "target_audience": [
                {
                    "description": "Engineering teams",
                    "evidence": [
                        {
                            "source_url": url,
                            "excerpt": text,
                            "source_type": "official_website",
                        }
                    ],
                }
            ],
            "contact_points": [],
            "leadership": [],
        }
    )


def test_langgraph_compiles_executes_in_order_and_skips_tavily_when_complete() -> None:
    snippet = "Acme builds developer APIs for cloud teams. CEO Jane Doe leads Acme."

    async def fetcher(url: str) -> FetchedPage:
        return FetchedPage(
            requested_url=url,
            final_url=url,
            http_status_code=200,
            html=(
                "<html><head><title>Acme</title></head><body><main>"
                f"<p>{snippet}</p>"
                '<a href="https://www.linkedin.com/in/jane-doe">Jane Doe</a>'
                '<a href="mailto:sales@acme.com">Sales</a>'
                "</main></body></html>"
            ),
        )

    settings = Settings(
        enable_langgraph=True,
        enable_tavily_fallback=True,
        max_pages=1,
        max_retries=0,
    )
    crawler = WebsiteCrawler(settings, page_fetcher=fetcher)
    fake_gemini = _FakeGeminiClient(
        [
            SimpleNamespace(
                text=_complete_payload("https://acme.com", snippet),
                usage_metadata=SimpleNamespace(
                    prompt_token_count=100,
                    candidates_token_count=50,
                    total_token_count=150,
                ),
            )
        ]
    )
    fake_tavily = _FakeTavilyClient({"results": []})
    extractor = GeminiExtractor(settings, client=fake_gemini)
    tavily = TavilyFallbackService(settings, client=fake_tavily)
    tracing = TracingState(enabled=False)

    runtime_store: dict = {}
    processing_store: dict[str, ProcessingResult] = {}
    graph = build_langgraph_workflow(
        settings,
        crawler,
        extractor,
        tavily,
        tracing,
        runtime_store,
        processing_store,
    )

    state = asyncio.run(graph.ainvoke({"input_domain": "acme.com"}))
    assert state["node_history"] == [
        "validate_domain",
        "crawl_website",
        "process_content",
        "extract_emails",
        "extract_company_data",
        "validate_evidence",
        "check_missing_information",
        "calculate_confidence",
        "serialize_result",
    ]
    assert fake_tavily.calls == 0
    assert state["metrics"]["token_usage"]["total_tokens"] == 150
    assert state["metrics"]["langgraph_status"] == "completed"


def test_tavily_invoked_only_when_missing_leadership_and_merges_external_source() -> None:
    snippet = "Acme builds developer APIs for modern cloud engineering teams worldwide."

    async def fetcher(url: str) -> FetchedPage:
        return FetchedPage(
            requested_url=url,
            final_url=url,
            http_status_code=200,
            html=(
                "<html><head><title>Acme</title></head><body><main>"
                f"<p>{snippet}</p>"
                '<a href="mailto:help@acme.com">Help</a>'
                "</main></body></html>"
            ),
        )

    ext_url = "https://example-news.org/acme-founders"
    ext_body = (
        "Acme announced strong growth this year. Co-founder and CEO Alex Rivera "
        "discussed the platform roadmap. Profile: https://www.linkedin.com/in/alex-rivera "
        "Contact press team for more company details and announcements."
    )
    fake_tavily_client = _FakeTavilyClient(
        {
            "usage": {"credits": 1},
            "results": [
                {
                    "url": ext_url,
                    "title": "Acme Founders Interview",
                    "raw_content": ext_body,
                },
                {
                    "url": "https://snippet-only.example/page",
                    "title": "Short Snippet",
                    "content": "Too short snippet only.",
                    "raw_content": "",
                },
            ],
        }
    )

    ext_llm_payload = json.dumps(
        {
            "company_overview": None,
            "overview_evidence": [],
            "target_audience": [],
            "contact_points": [],
            "leadership": [
                {
                    "name": "Alex Rivera",
                    "role": "CEO",
                    "linkedin_url": "https://www.linkedin.com/in/alex-rivera",
                    "evidence": [
                        {
                            "source_url": ext_url,
                            "excerpt": "Co-founder and CEO Alex Rivera",
                            "source_type": "external_search",
                        }
                    ],
                    "linkedin_evidence": [
                        {
                            "source_url": ext_url,
                            "excerpt": "https://www.linkedin.com/in/alex-rivera",
                            "source_type": "external_search",
                        }
                    ],
                }
            ],
        }
    )

    settings = Settings(
        enable_langgraph=True,
        enable_tavily_fallback=True,
        tavily_max_searches=1,
        max_pages=1,
        max_retries=0,
    )
    fake_gemini = _FakeGeminiClient(
        [
            SimpleNamespace(
                text=_missing_leader_payload("https://acme.com", snippet),
                usage_metadata=SimpleNamespace(
                    prompt_token_count=100,
                    candidates_token_count=40,
                    total_token_count=140,
                ),
            ),
            SimpleNamespace(
                text=ext_llm_payload,
                usage_metadata=None,  # Missing metadata must not break aggregation
            ),
        ]
    )

    run = asyncio.run(
        run_enrichment_pipeline(
            settings,
            ["acme.com"],
            crawler=WebsiteCrawler(settings, page_fetcher=fetcher),
            extractor=GeminiExtractor(settings, client=fake_gemini),
            tavily=TavilyFallbackService(settings, client=fake_tavily_client),
            tracing=TracingState(enabled=False),
        )
    )

    assert fake_tavily_client.calls == 1
    company = run.companies[0]
    assert company.status == "success"
    assert company.extracted_data is not None
    assert len(company.extracted_data.leadership) == 1
    leader = company.extracted_data.leadership[0]
    assert leader.name == "Alex Rivera"
    assert leader.linkedin_url == "https://www.linkedin.com/in/alex-rivera"
    assert leader.evidence[0].source_type == "external_search"
    assert leader.evidence[0].retrieved_at is not None
    assert any("snippet-only" in w.lower() for w in company.warnings)
    assert company.metrics is not None
    assert company.metrics.tavily_searches_performed == 1
    assert company.metrics.tavily_results_accepted == 1
    assert company.metrics.token_usage.llm_calls == 2
    assert company.metrics.token_usage.total_tokens == 140


def test_tavily_missing_key_and_api_timeout_are_handled_gracefully() -> None:
    assessment = assess_missing_information(LLMExtraction(), [])
    assert assessment.needs_fallback is True

    no_key_settings = Settings(enable_tavily_fallback=True, tavily_api_key=None)
    res_no_key = TavilyFallbackService(no_key_settings).search_and_extract("acme.com", assessment)
    assert res_no_key.invoked is False
    assert any("TAVILY_API_KEY" in w for w in res_no_key.warnings)

    err_settings = Settings(enable_tavily_fallback=True, tavily_max_searches=1)
    res_err = TavilyFallbackService(
        err_settings,
        client=_FakeTavilyClient(TimeoutError("Tavily request timed out")),
    ).search_and_extract("acme.com", assessment)
    assert res_err.invoked is True
    assert res_err.external_pages == []
    assert any("TimeoutError" in e for e in res_err.errors)


def test_external_evidence_validation_rejects_unsupported_claims_and_preserves_timestamp() -> None:
    ts = datetime(2026, 12, 23, 15, 0, tzinfo=UTC)
    ext_page = CrawledPage(
        domain="acme.com",
        requested_url="https://news.example/story",
        final_url="https://news.example/story",
        title="News",
        page_category="other",
        status="success",
        clean_text="CEO Jordan Lee spoke at the conference.",
        fetched_at=ts,
        preserved_links=[
            PreservedLink(
                url="https://www.linkedin.com/in/jordan-lee",
                text="Jordan Lee",
                link_type="linkedin_profile",
            )
        ],
    )
    extraction = LLMExtraction(
        leadership=[
            TeamMember(
                name="Jordan Lee",
                role="CEO",
                linkedin_url="https://www.linkedin.com/in/jordan-lee",
                evidence=[
                    SourceEvidence(
                        source_url="https://news.example/story",
                        excerpt="CEO Jordan Lee spoke at the conference.",
                        source_type="external_search",
                    ),
                    SourceEvidence(
                        source_url="https://unverified.example/fake",
                        excerpt="Fabricated claim.",
                        source_type="external_search",
                    ),
                ],
            )
        ]
    )
    validated, report = validate_and_enrich_evidence(extraction, [], external_pages=[ext_page])
    assert report.retained == 1
    assert report.removed == 1
    assert validated.leadership[0].evidence[0].retrieved_at == ts


def test_langsmith_disabled_enabled_and_auth_failure_never_crash() -> None:
    disabled = configure_langsmith(Settings(enable_langsmith=False, langsmith_tracing=False))
    assert disabled.enabled is False

    missing_key = configure_langsmith(Settings(enable_langsmith=True, langsmith_api_key=None))
    assert missing_key.enabled is False
    assert missing_key.errors

    # Trailing dot in endpoint is normalized cleanly.
    normalized = Settings(langsmith_endpoint="https://aws.api.smith.langchain.com.")
    assert normalized.langsmith_endpoint == "https://aws.api.smith.langchain.com"

    # Simulated auth error during trace span disables tracing gracefully.
    active = TracingState(enabled=True, client=object())
    with patch("langsmith.trace", side_effect=PermissionError("403 Forbidden invalid key")):
        with trace_span(active, "test_span") as out:
            out["ok"] = True
    assert active.enabled is False
    assert active.errors


def test_langgraph_failure_falls_back_deterministically_without_repeating_completed_domains() -> (
    None
):
    crawled_calls: list[str] = []

    async def fetcher(url: str) -> FetchedPage:
        crawled_calls.append(url)
        return FetchedPage(
            requested_url=url,
            final_url=url,
            http_status_code=200,
            html=_html(
                "Site",
                "Builds reliable developer APIs for global cloud engineering teams "
                "across distributed software platforms and services.",
            ),
        )

    class _FlakyGraph:
        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, state: dict) -> dict:
            self.calls += 1
            if state["input_domain"] == "second.example":
                raise RuntimeError("Simulated LangGraph crash")
            return {
                "company_result": {
                    "input_domain": "first.example",
                    "canonical_domain": "first.example",
                    "status": "success",
                    "extracted_data": None,
                    "data_confidence_score": 0.9,
                    "crawl_summary": None,
                    "metrics": {
                        "orchestrator": "langgraph",
                        "langgraph_enabled": True,
                        "langgraph_status": "completed",
                    },
                    "warnings": [],
                    "errors": [],
                }
            }

    settings = Settings(enable_langgraph=True, max_pages=1, max_retries=0)
    fake_gemini = _FakeGeminiClient(
        [
            SimpleNamespace(
                text=_missing_leader_payload(
                    "https://second.example",
                    "Builds reliable developer APIs for global cloud teams.",
                ),
                usage_metadata=SimpleNamespace(
                    prompt_token_count=60,
                    candidates_token_count=30,
                    total_token_count=90,
                ),
            )
        ]
    )

    with patch(
        "lead_enrichment.pipeline.build_langgraph_workflow",
        return_value=_FlakyGraph(),
    ):
        run = asyncio.run(
            run_enrichment_pipeline(
                settings,
                ["first.example", "second.example"],
                crawler=WebsiteCrawler(settings, page_fetcher=fetcher),
                extractor=GeminiExtractor(settings, client=fake_gemini),
                tracing=TracingState(enabled=False),
            )
        )

    assert len(run.companies) == 2
    assert run.companies[0].canonical_domain == "first.example"
    assert run.companies[0].metrics is not None
    assert run.companies[0].metrics.orchestrator == "langgraph"
    assert run.companies[1].canonical_domain == "second.example"
    assert run.companies[1].metrics is not None
    assert run.companies[1].metrics.orchestrator == "deterministic"
    # first.example was NOT re-crawled after LangGraph failed on second.example.
    assert crawled_calls == ["https://second.example"]
    assert run.metrics is not None
    assert run.metrics.langgraph_status.startswith("fallback_after_error")
    assert run.metrics.token_usage.total_tokens == 90


def test_assess_missing_information_returns_false_when_sufficient() -> None:
    extraction = LLMExtraction(
        company_overview="Acme builds cloud APIs. Teams ship faster.",
        overview_evidence=[
            SourceEvidence(
                source_url="https://acme.com",
                excerpt="Acme builds cloud APIs.",
                source_type="official_website",
            )
        ],
        target_audience=[ICPItem(description="Developers")],
        leadership=[
            TeamMember(
                name="Jane Doe",
                role="CEO",
                linkedin_url="https://www.linkedin.com/in/jane-doe",
            )
        ],
    )
    emails = [
        EmailCandidate(
            email="sales@acme.com",
            source_url="https://acme.com",
            evidence="sales@acme.com",
        )
    ]
    assessment: MissingInfoAssessment = assess_missing_information(extraction, emails)
    assert assessment.needs_fallback is False
    assert assessment.reasons == []


def test_leadership_filter_and_compact_output_and_email_timestamps() -> None:
    from lead_enrichment.pipeline import _cap_icp_segments, _filter_leadership, build_compact_output
    from lead_enrichment.schemas import CompanyEnrichmentResult, EnrichmentRun, ExecutionSummary

    ext = LLMExtraction(
        company_overview="Acme builds cloud APIs. Teams ship faster.",
        target_audience=[
            ICPItem(description=f"Segment {i}") for i in range(9)
        ],
        leadership=[
            TeamMember(name="A", role="CEO & Co-Founder"),
            TeamMember(name="B", role="Strategic Finance Analyst"),
            TeamMember(name="C", role="Investor and Board Member"),
            TeamMember(name="D", role="Board Observer"),
            TeamMember(name="E", role="Enterprise GTM"),
            TeamMember(name="F", role="Head of Engineering"),
        ],
    )
    _filter_leadership(ext)
    _cap_icp_segments(ext, max_items=6)
    assert [m.name for m in ext.leadership] == ["A", "F"]
    assert len(ext.target_audience) == 6

    run = EnrichmentRun(
        execution_summary=ExecutionSummary(total=1, accepted=1, rejected=0, success=1),
        companies=[
            CompanyEnrichmentResult(
                input_domain="acme.com",
                canonical_domain="acme.com",
                status="success",
                extracted_data=ext,
                data_confidence_score=0.85,
            )
        ],
    )
    compact = build_compact_output(run)
    assert "clean_text" not in json.dumps(compact)
    assert compact["companies"][0]["domain"] == "acme.com"
    assert len(compact["companies"][0]["leadership"]) == 2
    assert len(compact["companies"][0]["target_audience"]) == 6
