"""Tests for LangSmith token tracking, 7-dimension confidence scoring, and interactive CLI."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lead_enrichment.cli import CLI_BANNER, main, parse_domain_input, prompt_for_domains
from lead_enrichment.confidence import calculate_confidence_with_breakdown
from lead_enrichment.config import Settings
from lead_enrichment.llm_extractor import GeminiExtractor
from lead_enrichment.schemas import (
    CompanyEnrichmentResult,
    ContactPoint,
    CrawledPage,
    CrawlResult,
    EmailCandidate,
    EnrichmentRun,
    ExecutionSummary,
    ExtractionInput,
    ICPItem,
    LLMExtraction,
    PreservedLink,
    SourceEvidence,
    TeamMember,
)
from lead_enrichment.tracing import TracingState, normalize_gemini_usage, trace_span


# --- Improvement 1: LangSmith token & cost tracking ---
def test_normalize_gemini_usage_full_thinking_and_tool_use() -> None:
    usage_obj = SimpleNamespace(
        prompt_token_count=1000,
        candidates_token_count=200,
        thoughts_token_count=350,
        tool_use_prompt_token_count=50,
        total_token_count=1600,
    )
    normalized = normalize_gemini_usage(usage_obj)
    assert normalized == {
        "input_tokens": 1050,
        "output_tokens": 550,
        "total_tokens": 1600,
        "input_token_details": {"tool_use_prompt": 50},
        "output_token_details": {"reasoning": 350},
    }


def test_normalize_gemini_usage_missing_optional_and_none() -> None:
    assert normalize_gemini_usage(None) is None
    assert normalize_gemini_usage({}) is None

    partial = {"prompt_token_count": 120, "candidates_token_count": 40, "total_token_count": 160}
    normalized = normalize_gemini_usage(partial)
    assert normalized == {
        "input_tokens": 120,
        "output_tokens": 40,
        "total_tokens": 160,
    }


def test_gemini_extractor_attaches_llm_usage_and_model_metadata_to_langsmith() -> None:
    captured_runs: list[dict] = []

    class _FakeRunTree:
        def __init__(self, name: str, run_type: str, metadata: dict) -> None:
            self.record = {
                "name": name,
                "run_type": run_type,
                "metadata": dict(metadata),
                "usage_metadata": None,
                "outputs": None,
            }
            captured_runs.append(self.record)

        def set(self, **kwargs: object) -> None:
            if "metadata" in kwargs and isinstance(kwargs["metadata"], dict):
                self.record["metadata"].update(kwargs["metadata"])
            if "usage_metadata" in kwargs:
                self.record["usage_metadata"] = kwargs["usage_metadata"]
            if "outputs" in kwargs:
                self.record["outputs"] = kwargs["outputs"]

    class _FakeTraceCM:
        def __init__(self, name: str, run_type: str = "chain", **kwargs: object) -> None:
            self._tree = _FakeRunTree(name, run_type, kwargs.get("metadata") or {})  # type: ignore[arg-type]

        def __enter__(self) -> _FakeRunTree:
            return self._tree

        def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
            return None

    page = CrawledPage(
        domain="acme.com",
        requested_url="https://acme.com/about",
        final_url="https://acme.com/about",
        title="About Acme",
        page_category="about",
        status="success",
        clean_text="Acme builds cloud APIs. Teams ship software faster.",
    )
    ext_input = ExtractionInput(domain="acme.com", pages=[page])

    invalid_resp = SimpleNamespace(
        text='{"company_overview": "One sentence only."}',
        model_version="gemini-2.5-flash-001",
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=10,
            thoughts_token_count=20,
            total_token_count=130,
        ),
    )
    valid_resp = SimpleNamespace(
        text=json.dumps(
            {
                "company_overview": (
                    "Acme builds cloud APIs for developers. "
                    "Teams ship reliable software faster."
                ),
                "overview_evidence": [
                    {
                        "source_url": "https://acme.com/about",
                        "excerpt": "Acme builds cloud APIs.",
                        "source_type": "official_website",
                    }
                ],
                "target_audience": [],
                "contact_points": [],
                "leadership": [],
            }
        ),
        model_version="gemini-2.5-flash-001",
        usage_metadata=SimpleNamespace(
            prompt_token_count=140,
            candidates_token_count=50,
            thoughts_token_count=30,
            total_token_count=220,
        ),
    )

    class _FakeModels:
        def __init__(self) -> None:
            self.items = [TimeoutError("transient"), invalid_resp, valid_resp]

        def generate_content(self, **kwargs: object) -> object:
            item = self.items.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    fake_client = SimpleNamespace(models=_FakeModels())
    settings = Settings(gemini_model="gemini-2.5-flash", max_retries=1, max_retry_after_s=0.0)
    tracing = TracingState(enabled=True, client=object())
    extractor = GeminiExtractor(settings, client=fake_client)

    with patch("langsmith.trace", side_effect=lambda *a, **kw: _FakeTraceCM(*a, **kw)):
        with trace_span(tracing, "parent_chain", run_type="chain") as parent_out:
            res = extractor.extract(ext_input, tracing=tracing)
            parent_out["status"] = "ok"

    # Parent chain must NOT receive usage_metadata (no double-counting).
    parent_runs = [r for r in captured_runs if r["name"] == "parent_chain"]
    llm_runs = [r for r in captured_runs if r["name"] == "gemini_generate_content"]
    assert len(parent_runs) == 1
    assert parent_runs[0]["usage_metadata"] is None

    # 3 attempts: 1 failed timeout (no usage), 1 validation-failed (130), 1 succeeded (220).
    assert len(llm_runs) == 3
    assert all(r["run_type"] == "llm" for r in llm_runs)
    assert llm_runs[0]["usage_metadata"] is None
    assert llm_runs[1]["usage_metadata"]["total_tokens"] == 130
    assert llm_runs[2]["usage_metadata"]["total_tokens"] == 220
    assert llm_runs[2]["metadata"]["ls_provider"] == "google_genai"
    assert llm_runs[2]["metadata"]["ls_model_name"] == "gemini-2.5-flash-001"
    assert llm_runs[2]["metadata"]["configured_model"] == "gemini-2.5-flash"

    # Local aggregation matches the 2 successful provider calls (130 + 220 = 350).
    assert res.total_tokens == 350
    assert res.input_tokens == 240
    assert res.output_tokens == 110


def test_langsmith_failure_never_stops_gemini_extraction() -> None:
    page = CrawledPage(
        domain="acme.com",
        requested_url="https://acme.com/",
        final_url="https://acme.com/",
        title="Acme",
        page_category="homepage",
        status="success",
        clean_text="Acme builds cloud APIs for developers.",
    )
    resp = SimpleNamespace(
        text=json.dumps(
            {
                "company_overview": "Acme builds cloud APIs. Teams ship faster.",
                "overview_evidence": [],
                "target_audience": [],
                "contact_points": [],
                "leadership": [],
            }
        ),
        usage_metadata=None,
    )
    fake_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **kw: resp)
    )
    tracing = TracingState(enabled=True, client=object())
    extractor = GeminiExtractor(Settings(max_retries=0), client=fake_client)

    with patch("langsmith.trace", side_effect=PermissionError("401 Unauthorized")):
        res = extractor.extract(ExtractionInput(domain="acme.com", pages=[page]), tracing=tracing)

    assert res.extraction is not None
    assert tracing.enabled is False


# --- Improvement 2: 7-dimension confidence scoring ---
def test_confidence_weights_sum_to_one_and_is_deterministic() -> None:
    ts = datetime(2026, 12, 24, 8, 0, tzinfo=UTC)
    pages = [
        CrawledPage(
            domain="acme.com",
            requested_url="https://acme.com/",
            final_url="https://acme.com/",
            title="Home",
            page_category="homepage",
            status="success",
            clean_text="Acme builds API tools for engineering teams, QA teams, and enterprises.",
            fetched_at=ts,
        ),
        CrawledPage(
            domain="acme.com",
            requested_url="https://acme.com/about",
            final_url="https://acme.com/about",
            title="About",
            page_category="about",
            status="success",
            clean_text=(
                "CEO Jane Doe and CTO John Roe founded Acme. "
                "mailto:sales@acme.com"
            ),
            fetched_at=ts,
            preserved_links=[
                PreservedLink(
                    url="https://www.linkedin.com/in/jane-doe",
                    text="Jane Doe",
                    link_type="linkedin_profile",
                ),
                PreservedLink(
                    url="https://www.linkedin.com/in/john-roe",
                    text="John Roe",
                    link_type="linkedin_profile",
                ),
                PreservedLink(
                    url="mailto:sales@acme.com",
                    text="Sales",
                    link_type="mailto",
                ),
            ],
        ),
        CrawledPage(
            domain="acme.com",
            requested_url="https://acme.com/pricing",
            final_url="https://acme.com/pricing",
            title="Pricing",
            page_category="pricing",
            status="success",
            clean_text="Plans for startups, mid-market teams, and global enterprises.",
            fetched_at=ts,
        ),
        CrawledPage(
            domain="acme.com",
            requested_url="https://acme.com/product",
            final_url="https://acme.com/product",
            title="Product",
            page_category="product",
            status="success",
            clean_text="API testing, monitoring, and governance workflows.",
            fetched_at=ts,
        ),
        CrawledPage(
            domain="acme.com",
            requested_url="https://acme.com/contact",
            final_url="https://acme.com/contact",
            title="Contact",
            page_category="contact",
            status="success",
            clean_text="Contact sales@acme.com for enterprise support.",
            fetched_at=ts,
        ),
    ]
    ev_home = SourceEvidence(
        source_url="https://acme.com/",
        excerpt="Acme builds API tools for engineering teams, QA teams, and enterprises.",
        source_type="official_website",
        retrieved_at=ts,
    )
    ev_about = SourceEvidence(
        source_url="https://acme.com/about",
        excerpt="CEO Jane Doe and CTO John Roe founded Acme.",
        source_type="official_website",
        retrieved_at=ts,
    )
    ev_li_1 = SourceEvidence(
        source_url="https://acme.com/about",
        excerpt="https://www.linkedin.com/in/jane-doe",
        source_type="official_website",
        retrieved_at=ts,
    )
    ev_li_2 = SourceEvidence(
        source_url="https://acme.com/about",
        excerpt="https://www.linkedin.com/in/john-roe",
        source_type="official_website",
        retrieved_at=ts,
    )
    extraction = LLMExtraction(
        company_overview=(
            "Acme builds API tools for engineering teams. "
            "It streamlines testing and governance."
        ),
        overview_evidence=[ev_home],
        target_audience=[
            ICPItem(description="Engineering teams", evidence=[ev_home]),
            ICPItem(description="QA teams", evidence=[ev_home]),
            ICPItem(description="Enterprises", evidence=[ev_home]),
        ],
        contact_points=[
            ContactPoint(email="sales@acme.com", category="sales", evidence=[ev_about])
        ],
        leadership=[
            TeamMember(
                name="Jane Doe",
                role="CEO",
                linkedin_url="https://www.linkedin.com/in/jane-doe",
                evidence=[ev_about],
                linkedin_evidence=[ev_li_1],
            ),
            TeamMember(
                name="John Roe",
                role="CTO",
                linkedin_url="https://www.linkedin.com/in/john-roe",
                evidence=[ev_about],
                linkedin_evidence=[ev_li_2],
            ),
        ],
    )
    crawl = CrawlResult(
        domain="acme.com",
        status="success",
        pages=pages,
        pages_succeeded=5,
        pages_failed=0,
    )
    emails = [
        EmailCandidate(
            email="sales@acme.com",
            source_url="https://acme.com/about",
            evidence="sales@acme.com",
        )
    ]

    score1, breakdown1 = calculate_confidence_with_breakdown(
        extraction,
        pages,
        emails,
        crawl_result=crawl,
    )
    score2, breakdown2 = calculate_confidence_with_breakdown(
        extraction,
        pages,
        emails,
        crawl_result=crawl,
    )
    assert score1 == score2 == 1.0
    assert breakdown1 == breakdown2
    assert round(sum(b.weight for b in breakdown1), 4) == 1.0

    # External-only evidence receives less credit than official evidence.
    ext_ev = ev_about.model_copy(update={"source_type": "external_search"})
    ext_only = extraction.model_copy(
        deep=True,
        update={
            "overview_evidence": [ev_home.model_copy(update={"source_type": "external_search"})],
            "leadership": [
                TeamMember(name="Jane Doe", role="CEO", evidence=[ext_ev]),
                TeamMember(name="John Roe", role="CTO", evidence=[ext_ev]),
            ],
        },
    )
    ext_score, _ = calculate_confidence_with_breakdown(ext_only, pages, emails, crawl_result=crawl)
    assert 0.0 < ext_score < 1.0

    # Partial / unsupported extraction cannot get 1.0.
    weak = LLMExtraction(company_overview=None)
    weak_score, _ = calculate_confidence_with_breakdown(
        weak,
        pages[:1],
        [],
        crawl_result=crawl,
        evidence_rejected=2,
        warnings=["Some evidence removed"],
    )
    assert 0.0 <= weak_score < 0.6


# --- Improvement 3: Interactive CLI & backward compatibility ---
def test_parse_domain_input_comma_and_space_separated() -> None:
    assert parse_domain_input("postman.com, supabase.com, vapi.ai") == [
        "postman.com",
        "supabase.com",
        "vapi.ai",
    ]
    assert parse_domain_input("postman.com supabase.com vapi.ai") == [
        "postman.com",
        "supabase.com",
        "vapi.ai",
    ]


def test_prompt_for_domains_displays_banner_and_parses_input() -> None:
    printed: list[str] = []
    domains = prompt_for_domains(
        input_fn=lambda _prompt: "postman.com, supabase.com",
        print_fn=printed.append,
    )
    assert printed[0] == CLI_BANNER
    assert domains == ["postman.com", "supabase.com"]


def test_cli_interactive_mode_outputs_clean_parseable_json(tmp_path: Path, capsys) -> None:
    fake_run = EnrichmentRun(
        execution_summary=ExecutionSummary(
            total=2,
            accepted=1,
            rejected=1,
            success=1,
        ),
        companies=[
            CompanyEnrichmentResult(
                input_domain="acme.com",
                canonical_domain="acme.com",
                status="success",
                extracted_data=LLMExtraction(
                    company_overview="Acme builds APIs. Teams ship faster.",
                ),
                data_confidence_score=0.85,
            )
        ],
    )
    enrich_out = tmp_path / "enriched.json"
    compact_out = tmp_path / "output.json"

    with (
        patch("builtins.input", return_value="acme.com, invalid_domain"),
        patch("lead_enrichment.cli._run_enrich", return_value=fake_run),
    ):
        exit_code = main(
            [
                "--enrich-output",
                str(enrich_out),
                "--compact-output",
                str(compact_out),
            ]
        )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert CLI_BANNER in captured.out
    json_start = captured.out.index("{")
    parsed_stdout = json.loads(captured.out[json_start:])
    assert parsed_stdout["companies"][0]["domain"] == "acme.com"
    assert "clean_text" not in captured.out[json_start:]

    saved_compact = json.loads(compact_out.read_text(encoding="utf-8"))
    assert saved_compact == parsed_stdout
    assert enrich_out.exists()


def test_cli_non_interactive_domains_mode_requires_no_input(tmp_path: Path, capsys) -> None:
    out_file = tmp_path / "initial.json"
    with patch("builtins.input", side_effect=AssertionError("Should not prompt")):
        exit_code = main(["--domains", "postman.com", "--output", str(out_file)])
    assert exit_code == 0
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["companies"][0]["canonical_domain"] == "postman.com"
