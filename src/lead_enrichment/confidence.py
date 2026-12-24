"""Deterministic heuristic confidence scoring for enrichment results.

Note: The score produced by this module is a transparent, rule-based *heuristic*
in [0.0, 1.0] based on 7 weighted evidence and completeness dimensions. It is NOT
a statistically calibrated probability.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from lead_enrichment.evidence_validator import is_excerpt_supported
from lead_enrichment.schemas import (
    ConfidenceComponent,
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

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_WEIGHTS = {
    "company_overview": 0.20,
    "target_audience_icp": 0.20,
    "public_emails": 0.15,
    "leadership": 0.20,
    "linkedin_verification": 0.10,
    "evidence_source_quality": 0.10,
    "crawl_and_validation": 0.05,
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


def _is_scan_complete(
    processed_pages: Sequence[CrawledPage],
    crawl_result: CrawlResult | None,
) -> bool:
    if crawl_result is not None and crawl_result.status == "failed":
        return False
    if crawl_result is not None and crawl_result.status == "success":
        return len(processed_pages) >= 1
    return len(processed_pages) >= 1


def _collect_all_evidence(extraction: LLMExtraction) -> list[SourceEvidence]:
    items: list[SourceEvidence] = []
    items.extend(extraction.overview_evidence)
    for icp in extraction.target_audience:
        items.extend(icp.evidence)
    for cp in extraction.contact_points:
        items.extend(cp.evidence)
    for leader in extraction.leadership:
        items.extend(leader.evidence)
        items.extend(leader.linkedin_evidence)
    return items


def _score_overview(
    extraction: LLMExtraction,
    page_texts: dict[str, str],
) -> tuple[float, str]:
    if not extraction.company_overview:
        return 0.0, "Company overview is missing."

    sentences = [
        s.strip()
        for s in _SENTENCE_SPLIT_RE.split(extraction.company_overview.strip())
        if s.strip()
    ]
    two_sentences = len(sentences) == 2
    verified = _has_verified_evidence(extraction.overview_evidence, page_texts)

    if two_sentences and verified:
        has_official = any(
            ev.source_type == "official_website" for ev in extraction.overview_evidence
        )
        if has_official:
            return 1.0, "Two-sentence overview backed by verified official evidence."
        return 0.80, "Two-sentence overview backed only by external evidence."

    if two_sentences and not verified:
        return 0.40, "Two-sentence overview lacks verified supporting evidence."

    return 0.30, "Overview does not meet two-sentence requirement or lacks evidence."


def _score_icp(
    extraction: LLMExtraction,
    page_texts: dict[str, str],
) -> tuple[float, str]:
    if not extraction.target_audience:
        return 0.0, "No target audience (ICP) segments extracted."

    unique_descriptions = {
        " ".join(item.description.strip().lower().split())
        for item in extraction.target_audience
        if item.description.strip()
    }
    verified_count = sum(
        1
        for item in extraction.target_audience
        if _has_verified_evidence(item.evidence, page_texts)
    )
    total_count = len(extraction.target_audience)
    distinct_ratio = len(unique_descriptions) / max(total_count, 1)
    verified_ratio = verified_count / max(total_count, 1)
    coverage_ratio = min(verified_count / 3.0, 1.0)

    score = coverage_ratio * (0.5 + 0.5 * verified_ratio) * distinct_ratio
    if verified_count == total_count and verified_count >= 3 and distinct_ratio == 1.0:
        return 1.0, f"{verified_count} distinct ICP segments all backed by verified evidence."
    return round(score, 4), (
        f"{verified_count}/{total_count} ICP segments verified "
        f"({len(unique_descriptions)} distinct)."
    )


def _score_emails(
    extraction: LLMExtraction,
    processed_pages: Sequence[CrawledPage],
    email_candidates: Sequence[EmailCandidate],
    crawl_result: CrawlResult | None,
    page_texts: dict[str, str],
) -> tuple[float, str]:
    total_found = max(len(email_candidates), len(extraction.contact_points))
    if total_found == 0:
        if _is_scan_complete(processed_pages, crawl_result):
            return 0.85, "No public email published after a complete website scan."
        return 0.25, "No public email found and crawl was incomplete."

    if extraction.contact_points:
        verified = sum(
            1
            for cp in extraction.contact_points
            if cp.email and _has_verified_evidence(cp.evidence, page_texts)
        )
        with_ts = sum(
            1
            for cp in extraction.contact_points
            if any(ev.retrieved_at is not None for ev in cp.evidence)
        )
        ratio = verified / len(extraction.contact_points)
        ts_factor = 1.0 if with_ts == len(extraction.contact_points) else 0.90
        score = ratio * ts_factor
        if verified == len(extraction.contact_points) and ts_factor == 1.0:
            return 1.0, f"{verified} public email(s) verified with provenance and timestamps."
        return round(score, 4), (
            f"{verified}/{len(extraction.contact_points)} email(s) verified; "
            f"{with_ts} with retrieval timestamp."
        )

    # Candidates exist from deterministic extractor but contact_points empty/rejected.
    return 0.70, f"{len(email_candidates)} email candidate(s) found; pending provenance."


def _score_leadership(
    extraction: LLMExtraction,
    processed_pages: Sequence[CrawledPage],
    crawl_result: CrawlResult | None,
    page_texts: dict[str, str],
) -> tuple[float, str]:
    if not extraction.leadership:
        if _is_scan_complete(processed_pages, crawl_result):
            return 0.50, "No leadership profiles published on crawled pages."
        return 0.15, "No leadership extracted and crawl was incomplete."

    verified = sum(
        1
        for m in extraction.leadership
        if m.name.strip() and m.role.strip() and _has_verified_evidence(m.evidence, page_texts)
    )
    if verified == 0:
        return 0.15, "Leadership entries lack verified supporting evidence."

    official = sum(
        1
        for m in extraction.leadership
        if any(
            ev.source_type == "official_website"
            and _has_verified_evidence([ev], page_texts)
            for ev in m.evidence
        )
    )
    verified_ratio = verified / len(extraction.leadership)
    coverage = min(verified / 2.0, 1.0)
    # Official leadership gets full credit (1.0); verified external-only gets 0.85.
    provenance_factor = 1.0 if official >= 1 else 0.85
    score = coverage * verified_ratio * provenance_factor
    if verified == len(extraction.leadership) and verified >= 2 and official >= 1:
        return 1.0, f"{verified} key leader(s) verified with official website evidence."
    return round(score, 4), (
        f"{verified}/{len(extraction.leadership)} leader(s) verified "
        f"({official} with official source)."
    )


def _score_linkedin(
    extraction: LLMExtraction,
    processed_pages: Sequence[CrawledPage],
    crawl_result: CrawlResult | None,
    page_texts: dict[str, str],
) -> tuple[float, str]:
    if not extraction.leadership:
        if _is_scan_complete(processed_pages, crawl_result):
            return 0.50, "No leadership records available for LinkedIn verification."
        return 0.15, "Leadership unavailable due to incomplete crawl."

    with_url = [m for m in extraction.leadership if m.linkedin_url]
    if not with_url:
        return 0.60, "No LinkedIn URLs exposed in retrieved sources (kept null)."

    verified = sum(
        1
        for m in with_url
        if m.linkedin_url
        and "linkedin.com/in/" in m.linkedin_url.lower()
        and _has_verified_evidence(m.linkedin_evidence, page_texts)
    )
    if verified == len(with_url) and verified >= 1:
        # Full marks if all exposed URLs are verified and at least half or >=1 leader has one.
        coverage_ratio = min(verified / min(len(extraction.leadership), 2), 1.0)
        if coverage_ratio == 1.0:
            return 1.0, f"{verified} LinkedIn profile URL(s) verified against source evidence."
        return round(0.70 + 0.30 * coverage_ratio, 4), (
            f"{verified}/{len(extraction.leadership)} leader(s) have verified LinkedIn URLs."
        )

    return round(0.40 * (verified / max(len(with_url), 1)), 4), (
        f"{verified}/{len(with_url)} exposed LinkedIn URL(s) verified."
    )


def _score_evidence_quality(
    extraction: LLMExtraction,
    page_texts: dict[str, str],
    evidence_rejected: int,
) -> tuple[float, str]:
    all_ev = _collect_all_evidence(extraction)
    if not all_ev:
        return 0.0, "No supporting evidence attached."

    verified_scores: list[float] = []
    official_count = 0
    external_count = 0
    for ev in all_ev:
        key = ev.source_url.rstrip("/").lower()
        page_text = page_texts.get(key)
        if not page_text or not is_excerpt_supported(ev.excerpt, page_text):
            verified_scores.append(0.0)
            continue
        if ev.source_type == "official_website":
            verified_scores.append(1.0)
            official_count += 1
        else:
            verified_scores.append(0.75)
            external_count += 1

    base = sum(verified_scores) / len(verified_scores)
    rejection_penalty = min(evidence_rejected * 0.08, 0.40)
    score = max(base - rejection_penalty, 0.0)
    return round(score, 4), (
        f"{official_count} official, {external_count} external verified evidence item(s); "
        f"{evidence_rejected} rejected."
    )


def _score_crawl_and_validation(
    processed_pages: Sequence[CrawledPage],
    crawl_result: CrawlResult | None,
    warnings: Sequence[str],
    evidence_rejected: int,
) -> tuple[float, str]:
    if crawl_result is None:
        base = 1.0 if processed_pages else 0.0
        reason = "No crawl summary provided."
    else:
        attempted = max(crawl_result.pages_succeeded + crawl_result.pages_failed, 1)
        success_ratio = crawl_result.pages_succeeded / attempted
        useful_ratio = min(len(processed_pages) / 5.0, 1.0)
        base = 0.60 * success_ratio + 0.40 * useful_ratio
        reason = (
            f"Crawl {crawl_result.status} ({crawl_result.pages_succeeded}/{attempted} succeeded, "
            f"{len(processed_pages)} useful page(s))."
        )

    penalty = min(len(warnings) * 0.08 + (0.15 if evidence_rejected > 0 else 0.0), 0.50)
    score = max(base - penalty, 0.0)
    return round(score, 4), reason


def calculate_confidence_with_breakdown(
    extraction: LLMExtraction | None,
    processed_pages: Sequence[CrawledPage],
    email_candidates: Sequence[EmailCandidate],
    crawl_result: CrawlResult | None = None,
    *,
    warnings: Sequence[str] = (),
    evidence_rejected: int = 0,
) -> tuple[float, list[ConfidenceComponent]]:
    """Compute heuristic confidence in [0.0, 1.0] plus an explainable 7-dimension breakdown."""
    if extraction is None:
        return 0.0, [
            ConfidenceComponent(
                component_name=name,
                weight=weight,
                component_score=0.0,
                weighted_contribution=0.0,
                reason="Extraction failed or unavailable.",
            )
            for name, weight in _WEIGHTS.items()
        ]

    page_texts = _build_page_text_map(processed_pages)
    if not page_texts:
        return 0.0, [
            ConfidenceComponent(
                component_name=name,
                weight=weight,
                component_score=0.0,
                weighted_contribution=0.0,
                reason="No retrieved page content available to verify evidence.",
            )
            for name, weight in _WEIGHTS.items()
        ]

    raw_scores: list[tuple[str, float, str]] = [
        ("company_overview", *_score_overview(extraction, page_texts)),
        ("target_audience_icp", *_score_icp(extraction, page_texts)),
        (
            "public_emails",
            *_score_emails(
                extraction,
                processed_pages,
                email_candidates,
                crawl_result,
                page_texts,
            ),
        ),
        (
            "leadership",
            *_score_leadership(extraction, processed_pages, crawl_result, page_texts),
        ),
        (
            "linkedin_verification",
            *_score_linkedin(extraction, processed_pages, crawl_result, page_texts),
        ),
        (
            "evidence_source_quality",
            *_score_evidence_quality(extraction, page_texts, evidence_rejected),
        ),
        (
            "crawl_and_validation",
            *_score_crawl_and_validation(
                processed_pages,
                crawl_result,
                warnings,
                evidence_rejected,
            ),
        ),
    ]

    breakdown: list[ConfidenceComponent] = []
    total = 0.0
    for name, comp_score, reason in raw_scores:
        weight = _WEIGHTS[name]
        clamped = min(max(comp_score, 0.0), 1.0)
        contribution = round(weight * clamped, 4)
        total += weight * clamped
        breakdown.append(
            ConfidenceComponent(
                component_name=name,
                weight=weight,
                component_score=round(clamped, 4),
                weighted_contribution=contribution,
                reason=reason,
            )
        )

    final_score = round(min(max(total, 0.0), 1.0), 3)
    return final_score, breakdown


def calculate_confidence_score(
    extraction: LLMExtraction | None,
    processed_pages: Sequence[CrawledPage],
    email_candidates: Sequence[EmailCandidate],
    crawl_result: CrawlResult | None = None,
    *,
    warnings: Sequence[str] = (),
    evidence_rejected: int = 0,
) -> float:
    """Compute a heuristic confidence score in [0.0, 1.0] from verified evidence."""
    score, _ = calculate_confidence_with_breakdown(
        extraction,
        processed_pages,
        email_candidates,
        crawl_result=crawl_result,
        warnings=warnings,
        evidence_rejected=evidence_rejected,
    )
    return score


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
