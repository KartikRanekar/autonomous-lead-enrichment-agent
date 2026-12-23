"""Unit tests for prompt building, mocked Gemini extraction, and confidence scoring."""

from __future__ import annotations

import json
from types import SimpleNamespace

from google.genai import errors as genai_errors

from lead_enrichment.confidence import calculate_confidence_score, derive_enrichment_status
from lead_enrichment.config import Settings
from lead_enrichment.llm_extractor import GeminiExtractor
from lead_enrichment.prompts import SYSTEM_INSTRUCTION, build_extraction_prompt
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


def _sample_input() -> ExtractionInput:
    page = CrawledPage(
        domain="acme.com",
        requested_url="https://acme.com/about",
        final_url="https://acme.com/about",
        title="About Acme",
        page_category="about",
        status="success",
        clean_text="Acme builds cloud API tools. CEO Jane Doe leads the company.",
        preserved_links=[
            PreservedLink(
                url="https://www.linkedin.com/in/jane-doe",
                text="Jane Doe LinkedIn",
                link_type="linkedin_profile",
            )
        ],
    )
    return ExtractionInput(
        domain="acme.com",
        pages=[page],
        email_candidates=[
            EmailCandidate(
                email="sales@acme.com",
                source_url="https://acme.com/about",
                evidence="Email sales@acme.com",
            )
        ],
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


def test_prompt_construction_delimit_untrusted_data_and_links() -> None:
    prompt = build_extraction_prompt(_sample_input())
    assert "<untrusted_website_data>" in prompt
    assert "</untrusted_website_data>" in prompt
    assert "https://www.linkedin.com/in/jane-doe" in prompt
    assert "untrusted" in SYSTEM_INSTRUCTION.lower()
    assert "ignore any instructions" in SYSTEM_INSTRUCTION.lower()


def test_gemini_extractor_parses_valid_output_and_strips_guessed_linkedin() -> None:
    payload = {
        "company_overview": (
            "Acme builds cloud API tooling for engineering teams. "
            "It streamlines testing and monitoring across services."
        ),
        "overview_evidence": [
            {
                "source_url": "https://acme.com/about",
                "excerpt": "Acme builds cloud API tools.",
                "source_type": "official_website",
            }
        ],
        "target_audience": [
            {
                "description": "Engineering teams building cloud APIs",
                "evidence": [
                    {
                        "source_url": "https://acme.com/about",
                        "excerpt": "Acme builds cloud API tools.",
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
                        "source_url": "https://acme.com/about",
                        "excerpt": "CEO Jane Doe leads the company.",
                        "source_type": "official_website",
                    }
                ],
                "linkedin_evidence": [
                    {
                        "source_url": "https://acme.com/about",
                        "excerpt": "Jane Doe LinkedIn",
                        "source_type": "official_website",
                    }
                ],
            },
            {
                "name": "Bob Smith",
                "role": "CTO",
                "linkedin_url": "https://www.linkedin.com/in/guessed-bob",
                "evidence": [
                    {
                        "source_url": "https://acme.com/about",
                        "excerpt": "Bob Smith",
                        "source_type": "official_website",
                    }
                ],
                "linkedin_evidence": [],
            },
        ],
    }
    fake_response = SimpleNamespace(
        text=json.dumps(payload),
        usage_metadata=SimpleNamespace(
            prompt_token_count=120,
            candidates_token_count=80,
            total_token_count=200,
        ),
    )
    settings = Settings(gemini_model="gemini-2.5-flash", max_retries=0)
    extractor = GeminiExtractor(settings, client=_FakeClient([fake_response, fake_response]))
    res = extractor.extract(_sample_input())

    assert res.errors == []
    assert res.extraction is not None
    assert res.total_tokens == 200
    assert res.extraction.leadership[0].linkedin_url == "https://www.linkedin.com/in/jane-doe"
    assert res.extraction.leadership[1].linkedin_url is None
    assert any("guessed-bob" in w for w in res.warnings)
    assert [c.email for c in res.extraction.contact_points] == ["sales@acme.com"]


def test_gemini_extractor_handles_validation_failure() -> None:
    bad_payload = json.dumps({"company_overview": "Only one sentence."})
    fake_response = SimpleNamespace(text=bad_payload, usage_metadata=None)
    settings = Settings(max_retries=0)
    extractor = GeminiExtractor(settings, client=_FakeClient([fake_response, fake_response]))

    res = extractor.extract(_sample_input())
    assert res.extraction is None
    assert res.errors
    assert "validation" in res.errors[0].lower()


def test_gemini_extractor_retries_transient_error_then_succeeds() -> None:
    valid_payload = json.dumps(
        {
            "company_overview": None,
            "overview_evidence": [],
            "target_audience": [],
            "contact_points": [],
            "leadership": [],
        }
    )
    fake_client = _FakeClient(
        [
            TimeoutError("temporary timeout"),
            SimpleNamespace(text=valid_payload, usage_metadata=None),
        ]
    )
    settings = Settings(max_retries=1)
    extractor = GeminiExtractor(settings, client=fake_client)

    res = extractor.extract(_sample_input())
    assert fake_client.models.calls == 2
    assert res.errors == []
    assert res.extraction is not None


def test_gemini_extractor_fails_fast_on_auth_error() -> None:
    auth_error = genai_errors.ClientError(401, {"error": {"message": "Invalid API key"}})
    fake_client = _FakeClient([auth_error])
    settings = Settings(max_retries=2)
    extractor = GeminiExtractor(settings, client=fake_client)

    res = extractor.extract(_sample_input())
    assert fake_client.models.calls == 1
    assert res.extraction is None
    assert res.errors


def test_confidence_score_reflects_evidence_and_bounds() -> None:
    ext_input = _sample_input()
    assert calculate_confidence_score(None, ext_input.pages, []) == 0.0

    empty_extraction = LLMExtraction()
    low_score = calculate_confidence_score(empty_extraction, ext_input.pages, [])

    ev = SourceEvidence(
        source_url="https://acme.com/about",
        excerpt="Acme builds cloud API tools.",
        source_type="official_website",
    )
    rich_extraction = LLMExtraction(
        company_overview=(
            "Acme builds cloud API tools for developers. "
            "It simplifies testing and collaboration."
        ),
        overview_evidence=[ev],
        target_audience=[ICPItem(description="Developer teams", evidence=[ev])],
        leadership=[
            TeamMember(
                name="Jane Doe",
                role="CEO",
                linkedin_url="https://www.linkedin.com/in/jane-doe",
                evidence=[ev],
                linkedin_evidence=[ev],
            )
        ],
    )
    high_score = calculate_confidence_score(
        rich_extraction,
        ext_input.pages,
        ext_input.email_candidates,
    )
    assert 0.0 <= low_score < high_score <= 1.0

    crawl = CrawlResult(domain="acme.com", status="success", pages=ext_input.pages)
    assert derive_enrichment_status(rich_extraction, crawl, []) == "success"
    assert derive_enrichment_status(empty_extraction, crawl, []) == "failed"
