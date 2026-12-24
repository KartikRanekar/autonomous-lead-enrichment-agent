"""Strongly typed Pydantic v2 schemas and data contracts for lead enrichment."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SourceType = Literal["official_website", "external_search"]
PageCategory = Literal[
    "homepage",
    "about",
    "team",
    "contact",
    "product",
    "pricing",
    "customers",
    "other",
]
RetrievalMethod = Literal["playwright", "httpx"]
PageStatus = Literal["success", "failed", "skipped"]
EnrichmentStatus = Literal["not_started", "success", "partial_success", "failed"]
PreservedLinkType = Literal["linkedin_profile", "linkedin_company", "mailto", "contact", "other"]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _count_sentences(text: str) -> int:
    cleaned = text.strip()
    if not cleaned:
        return 0
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]
    return len(parts)


def _validate_two_sentences(text: str) -> str:
    cleaned = text.strip()
    if _count_sentences(cleaned) != 2:
        raise ValueError("Summary must contain exactly two sentences.")
    return cleaned


class SourceEvidence(BaseModel):
    """Traceable excerpt supporting an extracted claim."""

    source_url: str
    excerpt: str
    source_type: SourceType
    retrieved_at: datetime | None = None


class PreservedLink(BaseModel):
    """Relevant hyperlink preserved before raw HTML is discarded."""

    model_config = ConfigDict(extra="forbid")

    url: str
    text: str = ""
    link_type: PreservedLinkType = "other"


class CrawledPage(BaseModel):
    """Cleaned page representation emitted by the future crawler (no raw HTML)."""

    model_config = ConfigDict(extra="forbid")

    domain: str
    requested_url: str
    final_url: str | None = None
    title: str
    page_category: PageCategory
    retrieval_method: RetrievalMethod | None = None
    status: PageStatus
    http_status_code: int | None = Field(default=None, ge=100, le=599)
    clean_text: str
    discovered_from: str | None = None
    fetched_at: datetime | None = None
    error_message: str | None = None
    preserved_links: list[PreservedLink] = Field(default_factory=list)


class EmailCandidate(BaseModel):
    """Candidate email address discovered during crawling."""

    model_config = ConfigDict(extra="forbid")

    email: str
    source_url: str
    evidence: str


class CrawlResult(BaseModel):
    """Summary of crawling a single company domain."""

    domain: str
    status: EnrichmentStatus
    pages: list[CrawledPage] = Field(default_factory=list)
    pages_discovered: int = Field(default=0, ge=0)
    pages_succeeded: int = Field(default=0, ge=0)
    pages_failed: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class ExtractionInput(BaseModel):
    """Explicit crawler-to-extractor contract containing only cleaned text and metadata."""

    model_config = ConfigDict(extra="forbid")

    domain: str
    pages: list[CrawledPage] = Field(default_factory=list)
    email_candidates: list[EmailCandidate] = Field(default_factory=list)


class CompanyOverview(BaseModel):
    """Two-sentence company summary backed by supporting evidence."""

    summary: str
    evidence: list[SourceEvidence] = Field(default_factory=list)

    @field_validator("summary")
    @classmethod
    def check_two_sentences(cls, value: str) -> str:
        return _validate_two_sentences(value)


class ICPItem(BaseModel):
    """Target audience / ideal customer profile item with supporting evidence."""

    description: str
    evidence: list[SourceEvidence] = Field(default_factory=list)


class ContactPoint(BaseModel):
    """Structured contact email with category and supporting evidence."""

    email: str
    category: str
    evidence: list[SourceEvidence] = Field(default_factory=list)


class TeamMember(BaseModel):
    """Leadership or team member extracted from verified sources."""

    name: str
    role: str
    linkedin_url: str | None = None
    evidence: list[SourceEvidence] = Field(default_factory=list)
    linkedin_evidence: list[SourceEvidence] = Field(default_factory=list)


class LLMExtraction(BaseModel):
    """Structured payload produced by the future LLM extractor.

    Intentionally excludes ``data_confidence_score``, which is calculated
    deterministically by application code.
    """

    model_config = ConfigDict(extra="forbid")

    company_overview: str | None = None
    overview_evidence: list[SourceEvidence] = Field(default_factory=list)
    target_audience: list[ICPItem] = Field(default_factory=list)
    contact_points: list[ContactPoint] = Field(default_factory=list)
    leadership: list[TeamMember] = Field(default_factory=list)

    @field_validator("company_overview")
    @classmethod
    def check_overview_sentences(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_two_sentences(value)


class TokenUsage(BaseModel):
    """Gemini token usage tracked directly from SDK response metadata."""

    prompt_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    llm_calls: int = Field(default=0, ge=0)
    validation_retries: int = Field(default=0, ge=0)


class ConfidenceComponent(BaseModel):
    """Explainable breakdown entry for a single confidence scoring dimension."""

    component_name: str
    weight: float = Field(ge=0.0, le=1.0)
    component_score: float = Field(ge=0.0, le=1.0)
    weighted_contribution: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class DomainMetrics(BaseModel):
    """Structured per-domain execution metrics across crawling, extraction, and fallbacks."""

    # Crawling
    pages_discovered: int = Field(default=0, ge=0)
    pages_attempted: int = Field(default=0, ge=0)
    pages_succeeded: int = Field(default=0, ge=0)
    pages_failed: int = Field(default=0, ge=0)
    httpx_fallback_count: int = Field(default=0, ge=0)
    crawl_retry_count: int = Field(default=0, ge=0)
    crawl_timeout_count: int = Field(default=0, ge=0)
    useful_pages_selected: int = Field(default=0, ge=0)
    pages_discarded: int = Field(default=0, ge=0)
    duplicate_pages_removed: int = Field(default=0, ge=0)

    # Extraction
    emails_discovered: int = Field(default=0, ge=0)
    leadership_extracted: int = Field(default=0, ge=0)
    icp_extracted: int = Field(default=0, ge=0)
    evidence_accepted: int = Field(default=0, ge=0)
    evidence_rejected: int = Field(default=0, ge=0)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)

    # Agentic features
    orchestrator: str = "deterministic"
    langgraph_enabled: bool = False
    langgraph_status: str = "disabled"
    tavily_searches_performed: int = Field(default=0, ge=0)
    tavily_results_retrieved: int = Field(default=0, ge=0)
    tavily_results_accepted: int = Field(default=0, ge=0)
    tavily_credits_used: int | None = Field(default=None, ge=0)

    # Performance (seconds)
    crawl_duration_seconds: float = Field(default=0.0, ge=0.0)
    gemini_duration_seconds: float = Field(default=0.0, ge=0.0)
    tavily_duration_seconds: float = Field(default=0.0, ge=0.0)
    total_duration_seconds: float = Field(default=0.0, ge=0.0)
    confidence_breakdown: list[ConfidenceComponent] = Field(default_factory=list)


class RunMetrics(BaseModel):
    """Aggregate run-level metrics and observability status."""

    pages_discovered: int = Field(default=0, ge=0)
    pages_attempted: int = Field(default=0, ge=0)
    pages_succeeded: int = Field(default=0, ge=0)
    pages_failed: int = Field(default=0, ge=0)
    httpx_fallback_count: int = Field(default=0, ge=0)
    useful_pages_selected: int = Field(default=0, ge=0)
    pages_discarded: int = Field(default=0, ge=0)
    duplicate_pages_removed: int = Field(default=0, ge=0)
    emails_discovered: int = Field(default=0, ge=0)
    leadership_extracted: int = Field(default=0, ge=0)
    icp_extracted: int = Field(default=0, ge=0)
    evidence_accepted: int = Field(default=0, ge=0)
    evidence_rejected: int = Field(default=0, ge=0)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    langgraph_enabled: bool = False
    langgraph_status: str = "disabled"
    langsmith_enabled: bool = False
    langsmith_errors: list[str] = Field(default_factory=list)
    tavily_searches_performed: int = Field(default=0, ge=0)
    tavily_results_retrieved: int = Field(default=0, ge=0)
    tavily_results_accepted: int = Field(default=0, ge=0)
    total_duration_seconds: float = Field(default=0.0, ge=0.0)


class CompanyEnrichmentResult(BaseModel):
    """Final enrichment record for a single accepted company domain."""

    input_domain: str
    canonical_domain: str
    status: EnrichmentStatus
    extracted_data: LLMExtraction | None = None
    data_confidence_score: float | None = Field(default=None, ge=0.0, le=1.0)
    crawl_summary: CrawlResult | None = None
    metrics: DomainMetrics | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class RejectedDomain(BaseModel):
    """Domain input rejected during validation with an explanatory reason."""

    input: str
    reason: str


class ExecutionSummary(BaseModel):
    """Aggregate counts across an enrichment run."""

    total: int = Field(ge=0)
    accepted: int = Field(ge=0)
    rejected: int = Field(ge=0)
    not_started: int = Field(default=0, ge=0)
    success: int = Field(default=0, ge=0)
    partial_success: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)


class EnrichmentRun(BaseModel):
    """Top-level JSON output artifact for an enrichment run."""

    schema_version: str = "1.0.0"
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    execution_summary: ExecutionSummary
    companies: list[CompanyEnrichmentResult] = Field(default_factory=list)
    rejected_domains: list[RejectedDomain] = Field(default_factory=list)
    metrics: RunMetrics | None = None
