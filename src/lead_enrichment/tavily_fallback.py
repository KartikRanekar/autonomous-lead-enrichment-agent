"""Conditional Tavily search fallback for genuine leadership/contact evidence gaps."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from lead_enrichment.config import Settings
from lead_enrichment.email_extractor import extract_email_candidates
from lead_enrichment.schemas import (
    CrawledPage,
    EmailCandidate,
    LLMExtraction,
    PreservedLink,
)

logger = logging.getLogger("lead_enrichment.tavily_fallback")

_LINKEDIN_PROFILE_RE = re.compile(
    r"https?://(?:[a-z]{2,3}\.|www\.)?linkedin\.com/in/[A-Za-z0-9\-_%]+",
    re.IGNORECASE,
)


@dataclass
class MissingInfoAssessment:
    """Determines whether Tavily fallback is warranted based on actual gaps."""

    needs_fallback: bool = False
    reasons: list[str] = field(default_factory=list)
    missing_leadership: bool = False
    missing_linkedin: bool = False
    missing_contact: bool = False
    missing_overview: bool = False


@dataclass
class TavilyFallbackResult:
    """Outcome of conditional Tavily fallback discovery & extraction."""

    invoked: bool = False
    searches_performed: int = 0
    results_retrieved: int = 0
    external_pages: list[CrawledPage] = field(default_factory=list)
    email_candidates: list[EmailCandidate] = field(default_factory=list)
    credits_used: int | None = None
    duration_seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def assess_missing_information(
    extraction: LLMExtraction | None,
    email_candidates: Sequence[EmailCandidate],
) -> MissingInfoAssessment:
    """Inspect current extraction and decide whether targeted Tavily fallback is needed."""
    assessment = MissingInfoAssessment()
    if extraction is None:
        assessment.needs_fallback = True
        assessment.missing_overview = True
        assessment.missing_leadership = True
        assessment.missing_contact = len(email_candidates) == 0
        assessment.reasons.append("Primary LLM extraction returned no result.")
        return assessment

    if not extraction.company_overview or not extraction.overview_evidence:
        assessment.missing_overview = True
        assessment.reasons.append("Company overview or supporting evidence is missing.")

    if len(extraction.leadership) == 0:
        assessment.missing_leadership = True
        assessment.reasons.append("No leadership or team members found.")
    else:
        missing_li = [m for m in extraction.leadership if not m.linkedin_url]
        if missing_li:
            assessment.missing_linkedin = True
            assessment.reasons.append(
                f"{len(missing_li)} leadership record(s) missing verified LinkedIn URL."
            )

    if len(email_candidates) == 0 and len(extraction.contact_points) == 0:
        assessment.missing_contact = True
        assessment.reasons.append("No public contact email found.")

    assessment.needs_fallback = bool(assessment.reasons)
    return assessment


def _company_name_from_domain(domain: str) -> str:
    return domain.split(".", 1)[0].replace("-", " ").title()


def build_tavily_queries(
    domain: str,
    assessment: MissingInfoAssessment,
    existing_leaders: Sequence[str] = (),
    max_queries: int = 3,
) -> list[str]:
    """Generate targeted, conservative Tavily search queries for the identified gaps."""
    company = _company_name_from_domain(domain)
    queries: list[str] = []

    if assessment.missing_leadership:
        queries.append(f'"{domain}" founders CEO CTO leadership team')
        queries.append(f'{company} ({domain}) CEO founder linkedin')
    elif assessment.missing_linkedin and existing_leaders:
        first = existing_leaders[0]
        queries.append(f'"{first}" "{company}" linkedin')

    if assessment.missing_contact:
        queries.append(f'"{domain}" public contact email sales support press')

    if assessment.missing_overview and len(queries) < max_queries:
        queries.append(f'"{domain}" company overview product customers')

    return queries[:max_queries]


def _extract_linkedin_links(text: str) -> list[PreservedLink]:
    seen: set[str] = set()
    links: list[PreservedLink] = []
    for match in _LINKEDIN_PROFILE_RE.finditer(text):
        url = match.group(0).rstrip("/.,);")
        key = url.lower()
        if key in seen:
            continue
        seen.add(key)
        links.append(PreservedLink(url=url, text=url, link_type="linkedin_profile"))
    return links


def _is_valid_http_url(url: str) -> bool:
    try:
        parsed = urlsplit(url.strip())
    except ValueError:
        return False
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.hostname)


class TavilyFallbackService:
    """Runs bounded, conditional Tavily search + content extraction with provenance."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._settings = settings
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self._settings.tavily_api_key is None:
            raise ValueError("TAVILY_API_KEY is not configured.")
        api_key = self._settings.tavily_api_key.get_secret_value().strip()
        if not api_key or api_key.startswith("your_"):
            raise ValueError("TAVILY_API_KEY is missing or still set to a placeholder value.")
        from tavily import TavilyClient

        self._client = TavilyClient(api_key=api_key)
        return self._client

    def search_and_extract(
        self,
        domain: str,
        assessment: MissingInfoAssessment,
        existing_leaders: Sequence[str] = (),
    ) -> TavilyFallbackResult:
        """Execute targeted searches, fetch full content for top URLs, and return pages."""
        result = TavilyFallbackResult()
        if not self._settings.is_tavily_enabled:
            return result
        if not assessment.needs_fallback:
            return result

        try:
            client = self._get_client()
        except ValueError as exc:
            msg = f"Tavily fallback skipped: {exc}"
            logger.warning("[%s] %s", domain, msg)
            result.warnings.append(msg)
            return result

        queries = build_tavily_queries(
            domain,
            assessment,
            existing_leaders=existing_leaders,
            max_queries=self._settings.tavily_max_searches,
        )
        if not queries:
            return result

        result.invoked = True
        started = time.perf_counter()
        raw_hits: dict[str, dict[str, Any]] = {}

        for query in queries:
            result.searches_performed += 1
            try:
                response = client.search(
                    query=query,
                    search_depth="basic",
                    max_results=self._settings.tavily_max_results,
                    include_raw_content=True,
                    timeout=self._settings.tavily_timeout_s,
                )
            except TypeError:
                # Some SDK versions/mocks may not accept timeout kwarg.
                try:
                    response = client.search(
                        query=query,
                        search_depth="basic",
                        max_results=self._settings.tavily_max_results,
                        include_raw_content=True,
                    )
                except Exception as exc:
                    err = f"Tavily search error ({exc.__class__.__name__}): {exc}"
                    logger.warning("[%s] %s", domain, err)
                    result.errors.append(err)
                    continue
            except Exception as exc:
                err = f"Tavily search error ({exc.__class__.__name__}): {exc}"
                logger.warning("[%s] %s", domain, err)
                result.errors.append(err)
                continue

            if isinstance(response, dict):
                usage = response.get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("credits"), int):
                    result.credits_used = (result.credits_used or 0) + usage["credits"]
                items = response.get("results") or []
            else:
                items = []

            for item in items:
                if not isinstance(item, dict):
                    continue
                url = str(item.get("url") or "").strip()
                if not _is_valid_http_url(url):
                    continue
                result.results_retrieved += 1
                if url not in raw_hits:
                    raw_hits[url] = item

        fetched_at = datetime.now(UTC)
        # Keep only sources that provide substantive retrieved content (not bare snippets).
        for url, item in list(raw_hits.items())[: self._settings.tavily_max_results * 2]:
            raw_content = str(item.get("raw_content") or "").strip()
            snippet = str(item.get("content") or "").strip()
            body = raw_content if len(raw_content) >= 120 else ""

            if not body:
                # Attempt targeted extract when search returned only a short snippet.
                extract_fn = getattr(client, "extract", None)
                if callable(extract_fn):
                    try:
                        ext_resp = extract_fn(urls=[url])
                        ext_results = (
                            ext_resp.get("results") if isinstance(ext_resp, dict) else []
                        ) or []
                        if ext_results and isinstance(ext_results[0], dict):
                            body = str(ext_results[0].get("raw_content") or "").strip()
                    except Exception as exc:
                        logger.debug("[%s] Tavily extract failed for %s: %s", domain, url, exc)

            if len(body) < 80:
                if snippet:
                    result.warnings.append(
                        f"Skipped snippet-only Tavily result '{url}' "
                        "(insufficient retrieved content)."
                    )
                continue

            title = str(item.get("title") or "").strip()
            # Keep bounded text so external pages do not blow up token budgets.
            bounded_body = body[:6000]
            preserved_links = _extract_linkedin_links(f"{url}\n{bounded_body}")
            result.external_pages.append(
                CrawledPage(
                    domain=domain,
                    requested_url=url,
                    final_url=url,
                    title=title,
                    page_category="other",
                    retrieval_method="httpx",
                    status="success",
                    http_status_code=200,
                    clean_text=bounded_body,
                    discovered_from="tavily_search",
                    fetched_at=fetched_at,
                    preserved_links=preserved_links,
                )
            )

        if result.external_pages:
            result.email_candidates = extract_email_candidates(result.external_pages)

        result.duration_seconds = round(time.perf_counter() - started, 3)
        logger.info(
            "[%s] Tavily fallback completed in %.2fs | searches=%d | retrieved=%d "
            "| accepted_pages=%d | emails=%d",
            domain,
            result.duration_seconds,
            result.searches_performed,
            result.results_retrieved,
            len(result.external_pages),
            len(result.email_candidates),
        )
        return result
