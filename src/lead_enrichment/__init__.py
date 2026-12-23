"""Autonomous Lead Enrichment Agent - Phase 1 foundation package."""

from lead_enrichment.config import Settings, get_settings
from lead_enrichment.crawler import (
    CrawlExecutionMetrics,
    CrawlRunOutput,
    WebsiteCrawler,
    build_extraction_input,
)
from lead_enrichment.domain import (
    DomainValidationResult,
    NormalizedDomain,
    normalize_domain,
    validate_domains,
)
from lead_enrichment.schemas import (
    CompanyEnrichmentResult,
    CompanyOverview,
    ContactPoint,
    CrawledPage,
    CrawlResult,
    EmailCandidate,
    EnrichmentRun,
    ExecutionSummary,
    ExtractionInput,
    ICPItem,
    LLMExtraction,
    RejectedDomain,
    SourceEvidence,
    TeamMember,
)

__all__ = [
    "CompanyEnrichmentResult",
    "CompanyOverview",
    "ContactPoint",
    "CrawlExecutionMetrics",
    "CrawlResult",
    "CrawlRunOutput",
    "CrawledPage",
    "DomainValidationResult",
    "EmailCandidate",
    "EnrichmentRun",
    "ExecutionSummary",
    "ExtractionInput",
    "ICPItem",
    "LLMExtraction",
    "NormalizedDomain",
    "RejectedDomain",
    "Settings",
    "SourceEvidence",
    "TeamMember",
    "WebsiteCrawler",
    "build_extraction_input",
    "get_settings",
    "normalize_domain",
    "validate_domains",
]
