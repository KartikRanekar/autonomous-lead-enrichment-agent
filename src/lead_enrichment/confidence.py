"""Deterministic heuristic confidence scoring for enrichment results.

Note: The score produced by this module is a transparent, rule-based *heuristic*
in [0.0, 1.0] based on evidence coverage and provenance. It is NOT a statistically
calibrated probability.
"""

from __future__ import annotations

from collections.abc import Sequence

from lead_enrichment.schemas import (
    CrawledPage,
    CrawlResult,
    EmailCandidate,
    EnrichmentStatus,
    LLMExtraction,
    SourceEvidence,
)

_HIGH_VALUE_CATEGORIES = {
    "homepage",
    "about",
    "team",
    "contact",
    "pricing",
    "customers",
    "product",
}


def _collect_valid_urls(pages: Sequence[CrawledPage]) -> set[str]:
    urls: set[str] = set()
    for page in pages:
        urls.add(page.requested_url.rstrip("/"))
        if page.final_url:
            urls.add(page.final_url.rstrip("/"))
    return urls


def _has_verified_evidence(
    evidence_list: Sequence[SourceEvidence],
    valid_urls: set[str],
) -> bool:
    for item in evidence_list:
        if item.excerpt.strip() and item.source_url.rstrip("/") in valid_urls:
            return True
    return False


def calculate_confidence_score(
    extraction: LLMExtraction | None,
    processed_pages: Sequence[CrawledPage],
    email_candidates: Sequence[EmailCandidate],
) -> float:
    """Compute a heuristic confidence score in [0.0, 1.0] from verified evidence.

    Weights (sum = 1.00):
      - 0.20: Source coverage & diversity across high-value page categories
      - 0.25: Company overview backed by verified source evidence
      - 0.20: Target audience / ICP items backed by verified source evidence
      - 0.20: Leadership records backed by evidence (+ LinkedIn provenance bonus)
      - 0.15: Deterministically extracted public contact email coverage
    """
    if extraction is None:
        return 0.0

    valid_urls = _collect_valid_urls(processed_pages)
    if not valid_urls:
        return 0.0

    # 1. Source coverage & category diversity (0.20)
    categories = {
        page.page_category
        for page in processed_pages
        if page.page_category in _HIGH_VALUE_CATEGORIES
    }
    category_ratio = min(len(categories) / 5.0, 1.0)
    volume_ratio = min(len(processed_pages) / 6.0, 1.0)
    source_score = 0.20 * (0.65 * category_ratio + 0.35 * volume_ratio)

    # 2. Company overview + verified evidence (0.25)
    overview_score = 0.0
    if extraction.company_overview:
        overview_score += 0.10
        if _has_verified_evidence(extraction.overview_evidence, valid_urls):
            overview_score += 0.15

    # 3. ICP coverage + verified evidence (0.20)
    verified_icp = sum(
        1
        for item in extraction.target_audience
        if _has_verified_evidence(item.evidence, valid_urls)
    )
    icp_score = 0.20 * min(verified_icp / 3.0, 1.0)

    # 4. Leadership + LinkedIn provenance (0.20)
    verified_leaders = sum(
        1
        for member in extraction.leadership
        if member.name.strip()
        and member.role.strip()
        and _has_verified_evidence(member.evidence, valid_urls)
    )
    verified_linkedin = sum(
        1
        for member in extraction.leadership
        if member.linkedin_url and _has_verified_evidence(member.linkedin_evidence, valid_urls)
    )
    leadership_ratio = min(verified_leaders / 2.0, 1.0)
    linkedin_bonus = 0.20 if verified_linkedin > 0 else 0.0
    leadership_score = 0.20 * min(0.80 * leadership_ratio + linkedin_bonus, 1.0)

    # 5. Public contact email coverage (0.15)
    contact_count = max(len(email_candidates), len(extraction.contact_points))
    contact_score = 0.15 * min(contact_count / 2.0, 1.0)

    total = source_score + overview_score + icp_score + leadership_score + contact_score
    return round(min(max(total, 0.0), 1.0), 3)


def derive_enrichment_status(
    extraction: LLMExtraction | None,
    crawl_result: CrawlResult,
    errors: Sequence[str],
) -> EnrichmentStatus:
    """Determine final CompanyEnrichmentResult status honestly."""
    if extraction is None:
        return "failed"

    has_overview = bool(extraction.company_overview)
    has_icp = bool(extraction.target_audience)
    has_contacts = bool(extraction.contact_points)
    has_leadership = bool(extraction.leadership)

    if crawl_result.status == "success" and has_overview and has_icp and not errors:
        return "success"
    if has_overview or has_icp or has_contacts or has_leadership:
        return "partial_success"
    return "failed"
