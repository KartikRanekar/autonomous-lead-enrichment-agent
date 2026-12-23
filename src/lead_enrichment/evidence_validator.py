"""Source URL, excerpt support, LinkedIn provenance, and timestamp validation."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from urllib.parse import urlsplit

from lead_enrichment.schemas import CrawledPage, LLMExtraction, SourceEvidence

logger = logging.getLogger("lead_enrichment.evidence")

_ALLOWED_SCHEMES = {"http", "https"}
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]{3,}")


@dataclass
class EvidenceValidationReport:
    """Summary of evidence validation performed on an LLMExtraction."""

    checked: int = 0
    retained: int = 0
    removed: int = 0
    timestamps_populated: int = 0
    linkedin_removed: int = 0
    warnings: list[str] = field(default_factory=list)


def _normalize_url_key(url: str) -> str:
    return url.strip().rstrip("/").lower()


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _is_valid_http_url(url: str) -> bool:
    try:
        parsed = urlsplit(url.strip())
    except ValueError:
        return False
    return parsed.scheme.lower() in _ALLOWED_SCHEMES and bool(parsed.hostname)


def _build_page_index(
    pages: Sequence[CrawledPage],
) -> tuple[dict[str, CrawledPage], dict[str, str], set[str]]:
    """Build lookup maps for retrieved pages, searchable text, and preserved LinkedIn URLs."""
    by_url: dict[str, CrawledPage] = {}
    searchable_text: dict[str, str] = {}
    linkedin_urls: set[str] = set()

    for page in pages:
        keys = {_normalize_url_key(page.requested_url)}
        if page.final_url:
            keys.add(_normalize_url_key(page.final_url))

        link_text = " ".join(f"{link.url} {link.text}" for link in page.preserved_links)
        combined = _normalize_text(f"{page.title}\n{page.clean_text}\n{link_text}")

        for key in keys:
            by_url[key] = page
            searchable_text[key] = combined

        for link in page.preserved_links:
            if link.link_type in {"linkedin_profile", "linkedin_company"}:
                linkedin_urls.add(_normalize_url_key(link.url))

    return by_url, searchable_text, linkedin_urls


def is_excerpt_supported(excerpt: str, page_text: str, min_token_overlap: float = 0.70) -> bool:
    """Return True if ``excerpt`` is verbatim or strongly grounded in ``page_text``."""
    norm_excerpt = _normalize_text(excerpt)
    if not norm_excerpt or not page_text:
        return False

    if norm_excerpt in page_text:
        return True

    excerpt_tokens = set(_WORD_RE.findall(norm_excerpt))
    if not excerpt_tokens:
        return False

    page_tokens = set(_WORD_RE.findall(page_text))
    overlap = len(excerpt_tokens & page_tokens) / len(excerpt_tokens)
    return overlap >= min_token_overlap


def _validate_evidence_list(
    evidence_list: Sequence[SourceEvidence],
    context_label: str,
    by_url: dict[str, CrawledPage],
    searchable_text: dict[str, str],
    report: EvidenceValidationReport,
) -> list[SourceEvidence]:
    valid: list[SourceEvidence] = []

    for item in evidence_list:
        report.checked += 1
        if not _is_valid_http_url(item.source_url):
            report.removed += 1
            report.warnings.append(
                f"Removed evidence for {context_label}: invalid URL scheme '{item.source_url}'."
            )
            continue

        key = _normalize_url_key(item.source_url)
        page = by_url.get(key)
        if page is None:
            report.removed += 1
            report.warnings.append(
                f"Removed evidence for {context_label}: URL '{item.source_url}' "
                "was not retrieved during this run."
            )
            continue

        if not is_excerpt_supported(item.excerpt, searchable_text[key]):
            report.removed += 1
            report.warnings.append(
                f"Removed evidence for {context_label}: excerpt not supported by "
                f"retrieved content from '{item.source_url}'."
            )
            continue

        retrieved_at: datetime | None = item.retrieved_at
        if retrieved_at is None and page.fetched_at is not None:
            retrieved_at = page.fetched_at
            report.timestamps_populated += 1

        valid.append(item.model_copy(update={"retrieved_at": retrieved_at}))
        report.retained += 1

    return valid


def validate_and_enrich_evidence(
    extraction: LLMExtraction,
    pages: Sequence[CrawledPage],
    *,
    external_pages: Sequence[CrawledPage] = (),
) -> tuple[LLMExtraction, EvidenceValidationReport]:
    """Validate URLs, excerpts, LinkedIn provenance, and populate ``retrieved_at``.

    Removes unsupported evidence items and unverified LinkedIn URLs without
    fabricating replacements or discarding valid claims unnecessarily.
    """
    report = EvidenceValidationReport()
    all_pages = [*pages, *external_pages]
    by_url, searchable_text, linkedin_urls = _build_page_index(all_pages)

    extraction.overview_evidence = _validate_evidence_list(
        extraction.overview_evidence,
        context_label="company_overview",
        by_url=by_url,
        searchable_text=searchable_text,
        report=report,
    )

    for idx, icp in enumerate(extraction.target_audience, start=1):
        icp.evidence = _validate_evidence_list(
            icp.evidence,
            context_label=f"target_audience[{idx}]",
            by_url=by_url,
            searchable_text=searchable_text,
            report=report,
        )

    for contact in extraction.contact_points:
        contact.evidence = _validate_evidence_list(
            contact.evidence,
            context_label=f"contact_point({contact.email})",
            by_url=by_url,
            searchable_text=searchable_text,
            report=report,
        )

    for member in extraction.leadership:
        member.evidence = _validate_evidence_list(
            member.evidence,
            context_label=f"leadership({member.name})",
            by_url=by_url,
            searchable_text=searchable_text,
            report=report,
        )
        member.linkedin_evidence = _validate_evidence_list(
            member.linkedin_evidence,
            context_label=f"leadership_linkedin({member.name})",
            by_url=by_url,
            searchable_text=searchable_text,
            report=report,
        )

        if member.linkedin_url:
            candidate_key = _normalize_url_key(member.linkedin_url)
            if not _is_valid_http_url(member.linkedin_url) or candidate_key not in linkedin_urls:
                report.linkedin_removed += 1
                report.warnings.append(
                    f"Removed unverified LinkedIn URL for '{member.name}': "
                    f"'{member.linkedin_url}' not found in preserved HTML links."
                )
                member.linkedin_url = None
                member.linkedin_evidence = []

    if report.removed or report.linkedin_removed:
        logger.warning(
            "Evidence validation: checked=%d, retained=%d, removed=%d, "
            "linkedin_removed=%d, timestamps_populated=%d",
            report.checked,
            report.retained,
            report.removed,
            report.linkedin_removed,
            report.timestamps_populated,
        )
    else:
        logger.info(
            "Evidence validation passed: checked=%d, retained=%d, timestamps_populated=%d",
            report.checked,
            report.retained,
            report.timestamps_populated,
        )

    return extraction, report
