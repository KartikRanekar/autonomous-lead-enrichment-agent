"""Content normalization, boilerplate stripping, quality filtering, and deduplication."""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from lead_enrichment.schemas import CrawledPage

logger = logging.getLogger("lead_enrichment.content_processor")

_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")

_CONSENT_PHRASES = (
    "accept all cookies",
    "manage cookie preferences",
    "cookie settings",
    "we use cookies",
    "this website uses cookies",
    "this website utilizes technologies such as cookies",
    "utilizes technologies such as cookies",
    "essential site functionality",
    "targeted advertising",
    "by clicking accept",
    "privacy preference center",
    "your privacy choices",
    "manage preferences",
    "reject all cookies",
    "consent to cookies",
    "necessary cookies only",
    "cookie policy",
    "opens an external website in a new window",
)

_CATEGORY_PRIORITY: dict[str, int] = {
    "homepage": 7,
    "about": 6,
    "team": 6,
    "contact": 5,
    "pricing": 5,
    "customers": 4,
    "product": 4,
    "other": 1,
}


@dataclass
class ProcessingResult:
    """Summary of processed pages selected for LLM extraction."""

    pages: list[CrawledPage] = field(default_factory=list)
    discarded: list[tuple[str, str]] = field(default_factory=list)
    duplicates_removed: int = 0
    boilerplate_lines_removed: int = 0


def normalize_page_text(text: str) -> str:
    """Normalize whitespace and collapse redundant blank lines."""
    if not text:
        return ""
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _tokenize(text: str) -> set[str]:
    cleaned = _NON_ALNUM_RE.sub(" ", text.lower())
    return {tok for tok in cleaned.split() if len(tok) >= 2}


def is_consent_or_cookie_only(text: str) -> bool:
    """Return True if the page text appears to consist solely of cookie/consent banners."""
    lowered = text.lower()
    word_count = len(lowered.split())
    if word_count == 0:
        return False

    hits = sum(1 for phrase in _CONSENT_PHRASES if phrase in lowered)
    if hits >= 2 and word_count < 160:
        return True
    if hits >= 1 and word_count < 20:
        return True
    return False


def is_low_information_page(page: CrawledPage) -> tuple[bool, str | None]:
    """Check whether a crawled page should be discarded before LLM extraction."""
    if page.status != "success":
        return True, f"page status is '{page.status}'"

    cleaned = normalize_page_text(page.clean_text)
    if not cleaned:
        return True, "empty clean text"

    if is_consent_or_cookie_only(cleaned):
        return True, "cookie or consent banner only"

    words = cleaned.split()
    # Keep relatively short contact/team/about pages if they have meaningful text or links.
    has_preserved = bool(page.preserved_links)
    if page.page_category in {"contact", "team", "about"} or has_preserved:
        if len(words) < 6 and not has_preserved:
            return True, "extremely low information content"
        return False, None

    if len(words) < 12 or len(cleaned) < 60:
        return True, "extremely low information content"

    return False, None


def is_duplicate_content(text_a: str, text_b: str, threshold: float = 0.88) -> bool:
    """Return True if two texts are exact or substantially identical."""
    norm_a = normalize_page_text(text_a).lower()
    norm_b = normalize_page_text(text_b).lower()
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True

    tokens_a = _tokenize(norm_a)
    tokens_b = _tokenize(norm_b)
    if not tokens_a or not tokens_b:
        return False

    intersection = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return (intersection / union) >= threshold


def strip_repeated_boilerplate_lines(
    pages: Sequence[CrawledPage],
    min_page_ratio: float = 0.6,
    min_pages: int = 3,
) -> tuple[list[CrawledPage], int]:
    """Remove identical lines that repeat across most pages (nav/footer boilerplate)."""
    if len(pages) < min_pages:
        return list(pages), 0

    line_page_counts: Counter[str] = Counter()
    for page in pages:
        unique_lines = {
            line.strip()
            for line in normalize_page_text(page.clean_text).splitlines()
            if line.strip()
        }
        for line in unique_lines:
            # Only strip shorter repeated UI/footer lines, never long legitimate paragraphs.
            if len(line) <= 140:
                line_page_counts[line] += 1

    cutoff = max(min_pages, int(len(pages) * min_page_ratio + 0.9999))
    boilerplate = {line for line, count in line_page_counts.items() if count >= cutoff}
    if not boilerplate:
        return list(pages), 0

    cleaned_pages: list[CrawledPage] = []
    removed_count = 0
    for page in pages:
        original_lines = normalize_page_text(page.clean_text).splitlines()
        kept_lines = [line for line in original_lines if line.strip() not in boilerplate]
        removed_count += len(original_lines) - len(kept_lines)
        cleaned_pages.append(page.model_copy(update={"clean_text": "\n".join(kept_lines).strip()}))

    return cleaned_pages, removed_count


def _page_rank_key(page: CrawledPage) -> tuple[int, int]:
    return (_CATEGORY_PRIORITY.get(page.page_category, 1), len(page.clean_text))


def process_crawled_pages(
    pages: Sequence[CrawledPage],
    duplicate_threshold: float = 0.88,
) -> ProcessingResult:
    """Filter low-info/consent pages, strip repeated boilerplate, and deduplicate content."""
    result = ProcessingResult()

    candidates: list[CrawledPage] = []
    for page in pages:
        discard, reason = is_low_information_page(page)
        url = page.final_url or page.requested_url
        if discard:
            result.discarded.append((url, reason or "filtered"))
            continue
        candidates.append(
            page.model_copy(update={"clean_text": normalize_page_text(page.clean_text)})
        )

    candidates, removed_lines = strip_repeated_boilerplate_lines(candidates)
    result.boilerplate_lines_removed = removed_lines

    # Re-check after boilerplate removal in case a page became empty/consent-only.
    survivors: list[CrawledPage] = []
    for page in candidates:
        discard, reason = is_low_information_page(page)
        url = page.final_url or page.requested_url
        if discard:
            result.discarded.append((url, f"{reason} (after boilerplate removal)"))
            continue
        survivors.append(page)

    # Deduplicate substantially identical content, retaining higher-priority/longer pages.
    ordered = sorted(survivors, key=_page_rank_key, reverse=True)
    kept: list[CrawledPage] = []
    for page in ordered:
        url = page.final_url or page.requested_url
        if any(
            is_duplicate_content(
                page.clean_text,
                existing.clean_text,
                threshold=duplicate_threshold,
            )
            for existing in kept
        ):
            result.duplicates_removed += 1
            result.discarded.append((url, "duplicate or near-duplicate content"))
            continue
        kept.append(page)

    # Restore homepage-first deterministic ordering.
    result.pages = sorted(kept, key=_page_rank_key, reverse=True)

    logger.info(
        "Content processing complete: selected=%d, discarded=%d, duplicates_removed=%d, "
        "boilerplate_lines_removed=%d",
        len(result.pages),
        len(result.discarded),
        result.duplicates_removed,
        result.boilerplate_lines_removed,
    )
    return result
