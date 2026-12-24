"""Deterministic heuristic confidence scoring for enrichment results.

Note: The score produced by this module is a transparent, rule-based *heuristic*
in [0.0, 1.0] based on evidence coverage and provenance. It is NOT a statistically
calibrated probability.
"""

from __future__ import annotations

from collections.abc import Sequence

from lead_enrichment.evidence_validator import is_excerpt_supported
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


def _build_page_text_map(pages: Sequence[CrawledPage]) -> dict[str, str]:
    page_texts: dict[str, str] = {}
    for page in pages:
        link_text = " ".join(f"{link.url} {link.text}" for link in page.preserved_links)
        combined = f"{page.title}\n{page.clean_text}\n{link_text}".lower()
        page_texts[page.requested_url.rstrip("/").lower()] = combined
        if page.final_url:
            page_texts[page.final_url.rstrip("/").lower()] = combined
    return page_texts


def _has_verified_evidence(
    evidence_list: Sequence[SourceEvidence],
    page_texts: dict[str, str],
) -> bool:
    for item in evidence_list:
        key = item.source_url.rstrip("/").lower()
        page_text = page_texts.get(key)
        if page_text and is_excerpt_supported(item.excerpt, page_text):
            return True
    return False


def calculate_confidence_score(
    extraction: LLMExtraction | None,
    processed_pages: Sequence[CrawledPage],
    email_candidates: Sequence[EmailCandidate],
    crawl_result: CrawlResult | None = None,
    *,
    warnings: Sequence[str] = (),
    evidence_rejected: int = 0,
) -> float:
    """Compute a heuristic confidence score in [0.0, 1.0] from verified evidence.

    Weights (sum = 1.00):
      - 0.20: Source coverage & diversity across high-value page categories
      - 0.25: Company overview backed by verified source evidence
      - 0.20: Target audience / ICP items backed by verified source evidence
      - 0.20: Leadership records backed by evidence (+ official/LinkedIn provenance)
      - 0.15: Deterministically extracted public contact email coverage

    Penalties are applied for rejected evidence and unresolved material warnings,
    so a 1.0 score requires complete, verified, official-backed results with zero
    evidence validation issues.
    """
    if extraction is None:
        return 0.0

    page_texts = _build_page_text_map(processed_pages)
    if not page_texts:
        return 0.0

    # 1. Source coverage & category diversity (0.20), discounted if crawl was incomplete.
    categories = {
        page.page_category
        for page in processed_pages
        if page.page_category in _HIGH_VALUE_CATEGORIES
    }
    category_ratio = min(len(categories) / 5.0, 1.0)
    volume_ratio = min(len(processed_pages) / 6.0, 1.0)
    source_score = 0.20 * (0.65 * category_ratio + 0.35 * volume_ratio)
    if crawl_result is not None and crawl_result.status == "partial_success":
        attempted = max(crawl_result.pages_succeeded + crawl_result.pages_failed, 1)
        source_score *= crawl_result.pages_succeeded / attempted
    elif crawl_result is not None and crawl_result.status == "failed":
        source_score = 0.0

    # 2. Company overview + verified evidence (0.25)
    overview_score = 0.0
    if extraction.company_overview:
        overview_score += 0.10
        if _has_verified_evidence(extraction.overview_evidence, page_texts):
            has_official_overview = any(
                ev.source_type == "official_website" for ev in extraction.overview_evidence
            )
            overview_score += 0.15 if has_official_overview else 0.11

    # 3. ICP coverage + verified evidence (0.20)
    verified_icp = sum(
        1
        for item in extraction.target_audience
        if _has_verified_evidence(item.evidence, page_texts)
    )
    icp_score = 0.20 * min(verified_icp / 3.0, 1.0)

    # 4. Leadership + official/external provenance + LinkedIn verification (0.20)
    verified_leaders = sum(
        1
        for member in extraction.leadership
        if member.name.strip()
        and member.role.strip()
        and _has_verified_evidence(member.evidence, page_texts)
    )
    official_leaders = sum(
        1
        for member in extraction.leadership
        if any(ev.source_type == "official_website" for ev in member.evidence)
    )
    verified_linkedin = sum(
        1
        for member in extraction.leadership
        if member.linkedin_url and _has_verified_evidence(member.linkedin_evidence, page_texts)
    )
    leadership_ratio = min(verified_leaders / 2.0, 1.0)
    provenance_factor = 1.0 if official_leaders >= 2 else (0.90 if official_leaders == 1 else 0.80)
    linkedin_bonus = 0.20 if verified_linkedin >= 2 else (0.12 if verified_linkedin == 1 else 0.0)
    leadership_score = 0.20 * min(0.80 * leadership_ratio * provenance_factor + linkedin_bonus, 1.0)

    # 5. Public contact email coverage (0.15)
    contact_count = max(len(email_candidates), len(extraction.contact_points))
    contact_score = 0.15 * min(contact_count / 2.0, 1.0)

    # Penalties for rejected evidence and unresolved warnings
    rejected_penalty = min(evidence_rejected * 0.025, 0.15)
    warning_penalty = min(len(warnings) * 0.01, 0.05)

    total = (
        source_score
        + overview_score
        + icp_score
        + leadership_score
        + contact_score
        - rejected_penalty
        - warning_penalty
    )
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
