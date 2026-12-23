"""Unit tests for Pydantic v2 schemas, contracts, and CLI run initialization."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from lead_enrichment.cli import create_initial_run
from lead_enrichment.schemas import (
    CompanyEnrichmentResult,
    CompanyOverview,
    CrawledPage,
    EnrichmentRun,
    ExtractionInput,
    LLMExtraction,
    SourceEvidence,
)


def test_company_overview_requires_exactly_two_sentences() -> None:
    valid = CompanyOverview(
        summary="First sentence describes the company. Second sentence describes the product.",
        evidence=[
            SourceEvidence(
                source_url="https://postman.com",
                excerpt="Sample verified excerpt.",
                source_type="official_website",
            )
        ],
    )
    assert valid.summary.endswith("product.")

    with pytest.raises(ValidationError):
        CompanyOverview(summary="Only one sentence here.")

    with pytest.raises(ValidationError):
        CompanyOverview(summary="One. Two. Three.")


def test_crawled_page_forbids_raw_html_extra_field() -> None:
    page = CrawledPage(
        domain="postman.com",
        requested_url="https://postman.com",
        final_url="https://postman.com/",
        title="Home",
        page_category="homepage",
        retrieval_method="httpx",
        status="success",
        http_status_code=200,
        clean_text="Cleaned text only.",
    )
    assert page.clean_text == "Cleaned text only."

    with pytest.raises(ValidationError):
        CrawledPage(
            domain="postman.com",
            requested_url="https://postman.com",
            title="Home",
            page_category="homepage",
            status="success",
            clean_text="Cleaned text only.",
            raw_html="<html><body>nope</body></html>",  # type: ignore[call-arg]
        )


def test_extraction_input_defaults_to_empty_lists() -> None:
    payload = ExtractionInput(domain="supabase.com")
    assert payload.pages == []
    assert payload.email_candidates == []


def test_llm_extraction_excludes_confidence_score() -> None:
    assert "data_confidence_score" not in LLMExtraction.model_fields

    with pytest.raises(ValidationError):
        LLMExtraction(data_confidence_score=0.8)  # type: ignore[call-arg]

    empty_extraction = LLMExtraction()
    assert empty_extraction.company_overview is None
    assert empty_extraction.overview_evidence == []
    assert empty_extraction.target_audience == []
    assert empty_extraction.contact_points == []
    assert empty_extraction.leadership == []


@pytest.mark.parametrize("score", [0.0, 0.5, 1.0, None])
def test_confidence_score_valid_boundaries(score: float | None) -> None:
    result = CompanyEnrichmentResult(
        input_domain="vapi.ai",
        canonical_domain="vapi.ai",
        status="not_started",
        data_confidence_score=score,
    )
    assert result.data_confidence_score == score


@pytest.mark.parametrize("bad_score", [-0.01, 1.01, -1.0, 2.5])
def test_confidence_score_rejects_out_of_range(bad_score: float) -> None:
    with pytest.raises(ValidationError):
        CompanyEnrichmentResult(
            input_domain="vapi.ai",
            canonical_domain="vapi.ai",
            status="not_started",
            data_confidence_score=bad_score,
        )


def test_initial_run_serialization_and_summary_counts() -> None:
    run = create_initial_run(
        [
            "postman.com",
            "www.postman.com",
            "supabase.com",
            "vapi.ai",
            "localhost",
        ]
    )

    summary = run.execution_summary
    assert summary.total == 5
    assert summary.accepted == 3
    assert summary.rejected == 2
    assert summary.not_started == 3
    assert summary.success == 0
    assert summary.partial_success == 0
    assert summary.failed == 0

    for company in run.companies:
        assert company.status == "not_started"
        assert company.extracted_data is None
        assert company.data_confidence_score is None
        assert company.crawl_summary is None
        assert company.warnings == []
        assert company.errors == []

    raw_json = run.model_dump_json(indent=2)
    parsed = json.loads(raw_json)
    assert parsed["schema_version"] == "1.0.0"
    assert len(parsed["companies"]) == 3
    assert len(parsed["rejected_domains"]) == 2

    round_tripped = EnrichmentRun.model_validate_json(raw_json)
    assert round_tripped.execution_summary == summary
