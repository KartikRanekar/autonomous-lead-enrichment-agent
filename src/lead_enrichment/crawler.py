"""Asynchronous Playwright website crawler with bounded discovery and retries."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
from playwright.async_api import Browser, BrowserContext, Playwright, async_playwright
from playwright.async_api import Error as PlaywrightError
from pydantic import BaseModel, Field

from lead_enrichment.config import Settings
from lead_enrichment.content_extractor import (
    extract_meta_description,
    extract_page_content,
    extract_preserved_links,
)
from lead_enrichment.discovery import (
    DiscoveredLink,
    RankedPage,
    RobotsInfo,
    categorize_page,
    discover_sitemap_urls,
    extract_internal_links,
    fetch_robots_txt,
    is_url_allowed,
    normalize_url,
    rank_candidates,
)
from lead_enrichment.domain import NormalizedDomain
from lead_enrichment.schemas import (
    CrawledPage,
    CrawlResult,
    EnrichmentStatus,
    ExtractionInput,
)

logger = logging.getLogger("lead_enrichment.crawler")

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass(frozen=True)
class FetchedPage:
    """Raw navigation outcome returned by the browser fetcher before contract conversion."""

    requested_url: str
    final_url: str | None = None
    http_status_code: int | None = None
    html: str | None = None
    error_message: str | None = None
    duration_seconds: float = 0.0


PageFetcher = Callable[[str], Awaitable[FetchedPage]]


class CrawlExecutionMetrics(BaseModel):
    """Lightweight run-level crawl metrics (no external tracing dependency)."""

    total_domains_processed: int = Field(default=0, ge=0)
    total_pages_discovered: int = Field(default=0, ge=0)
    total_pages_attempted: int = Field(default=0, ge=0)
    successful_pages: int = Field(default=0, ge=0)
    failed_pages: int = Field(default=0, ge=0)
    total_duration_seconds: float = Field(default=0.0, ge=0.0)


class CrawlRunOutput(BaseModel):
    """Top-level JSON output schema for Phase 2 ``--crawl`` runs."""

    schema_version: str = "1.0.0"
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metrics: CrawlExecutionMetrics
    results: list[CrawlResult] = Field(default_factory=list)


def build_extraction_input(crawl_result: CrawlResult) -> ExtractionInput:
    """Convert a CrawlResult into the Phase 1 crawler-to-extractor contract."""
    successful_pages = [page for page in crawl_result.pages if page.status == "success"]
    return ExtractionInput(domain=crawl_result.domain, pages=successful_pages)


def _derive_crawl_status(pages_succeeded: int, pages_failed: int) -> EnrichmentStatus:
    if pages_succeeded > 0 and pages_failed == 0:
        return "success"
    if pages_succeeded > 0 and pages_failed > 0:
        return "partial_success"
    return "failed"


def _is_retryable(fetched: FetchedPage) -> bool:
    if fetched.http_status_code in _RETRYABLE_STATUS_CODES:
        return True
    if fetched.http_status_code is None and fetched.error_message is not None:
        return True
    return False


class WebsiteCrawler:
    """Manages a single shared Playwright Chromium instance to crawl company domains."""

    def __init__(
        self,
        settings: Settings,
        page_fetcher: PageFetcher | None = None,
    ) -> None:
        self._settings = settings
        self._custom_fetcher = page_fetcher
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None

    async def __aenter__(self) -> WebsiteCrawler:
        if self._custom_fetcher is None:
            logger.info("Initializing Playwright Chromium browser.")
            self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(headless=True)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def close(self) -> None:
        """Safely close browser and Playwright resources."""
        if self._browser is not None:
            try:
                await self._browser.close()
            except Exception as exc:
                logger.warning("Error closing Chromium browser: %s", exc)
            finally:
                self._browser = None
        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except Exception as exc:
                logger.warning("Error stopping Playwright: %s", exc)
            finally:
                self._playwright = None

    async def _create_context(self) -> BrowserContext:
        if self._browser is None:
            raise RuntimeError("Browser is not initialized. Use 'async with WebsiteCrawler(...)'.")
        return await self._browser.new_context(
            user_agent=self._settings.user_agent,
            viewport={"width": 1280, "height": 800},
            java_script_enabled=True,
        )

    async def _fetch_once(self, context: BrowserContext | None, url: str) -> FetchedPage:
        started = time.perf_counter()
        if self._custom_fetcher is not None:
            result = await self._custom_fetcher(url)
            if result.duration_seconds == 0.0:
                return FetchedPage(
                    requested_url=result.requested_url,
                    final_url=result.final_url,
                    http_status_code=result.http_status_code,
                    html=result.html,
                    error_message=result.error_message,
                    duration_seconds=time.perf_counter() - started,
                )
            return result

        assert context is not None
        page = await context.new_page()
        page.set_default_navigation_timeout(self._settings.navigation_timeout_ms)
        page.set_default_timeout(self._settings.navigation_timeout_ms)

        try:
            response = await page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=self._settings.navigation_timeout_ms,
            )
            # Allow brief settle for client-rendered content without blocking indefinitely.
            try:
                await page.wait_for_load_state("networkidle", timeout=5_000)
            except PlaywrightError:
                pass

            status_code = response.status if response is not None else None
            final_url = page.url or url
            html = await page.content()
            error_msg: str | None = None
            if status_code is not None and status_code >= 400:
                error_msg = f"HTTP {status_code}"

            return FetchedPage(
                requested_url=url,
                final_url=final_url,
                http_status_code=status_code,
                html=html,
                error_message=error_msg,
                duration_seconds=time.perf_counter() - started,
            )
        except Exception as exc:
            return FetchedPage(
                requested_url=url,
                final_url=None,
                http_status_code=None,
                html=None,
                error_message=str(exc),
                duration_seconds=time.perf_counter() - started,
            )
        finally:
            try:
                await page.close()
            except Exception:
                pass

    async def _fetch_with_retries(
        self,
        context: BrowserContext | None,
        domain: str,
        url: str,
    ) -> FetchedPage:
        attempts = self._settings.max_retries + 1
        last_result = FetchedPage(requested_url=url, error_message="No navigation attempt made.")

        for attempt in range(attempts):
            fetched = await self._fetch_once(context, url)
            last_result = fetched

            if fetched.error_message is None and fetched.html:
                logger.info(
                    "[%s] Fetched %s -> %s (HTTP %s, %.2fs)",
                    domain,
                    url,
                    fetched.final_url,
                    fetched.http_status_code,
                    fetched.duration_seconds,
                )
                return fetched

            if attempt < attempts - 1 and _is_retryable(fetched):
                delay = 0.5 * (attempt + 1)
                logger.warning(
                    "[%s] Transient failure for %s (attempt %d/%d, HTTP %s): %s. Retrying in %.1fs",
                    domain,
                    url,
                    attempt + 1,
                    attempts,
                    fetched.http_status_code,
                    fetched.error_message,
                    delay,
                )
                await asyncio.sleep(delay)
                continue

            logger.warning(
                "[%s] Failed %s (HTTP %s, %.2fs): %s",
                domain,
                url,
                fetched.http_status_code,
                fetched.duration_seconds,
                fetched.error_message,
            )
            break

        return last_result

    def _to_crawled_page(
        self,
        domain: str,
        fetched: FetchedPage,
        discovered_from: str | None,
        category_hint: str | None = None,
        anchor_text: str = "",
    ) -> tuple[CrawledPage, str]:
        """Convert a FetchedPage to a validated CrawledPage (no raw HTML)."""
        fetched_at = datetime.now(UTC)
        effective_url = fetched.final_url or fetched.requested_url

        if fetched.error_message is not None or not fetched.html:
            category = categorize_page(
                effective_url,
                anchor_text=anchor_text,
                root_domain=domain,
            )
            if category_hint == "homepage":
                category = "homepage"
            return (
                CrawledPage(
                    domain=domain,
                    requested_url=fetched.requested_url,
                    final_url=fetched.final_url,
                    title="",
                    page_category=category,
                    retrieval_method="playwright",
                    status="failed",
                    http_status_code=fetched.http_status_code,
                    clean_text="",
                    discovered_from=discovered_from,
                    fetched_at=fetched_at,
                    error_message=fetched.error_message or "Empty HTML response",
                ),
                "",
            )

        title, clean_text = extract_page_content(fetched.html, url=effective_url)
        preserved_links = extract_preserved_links(fetched.html, base_url=effective_url)
        meta_desc = extract_meta_description(fetched.html)
        category = categorize_page(
            effective_url,
            anchor_text=anchor_text,
            title=title,
            root_domain=domain,
        )
        if category_hint == "homepage":
            category = "homepage"

        status = "success" if clean_text else "failed"
        error_msg = None if clean_text else "No readable text could be extracted."

        return (
            CrawledPage(
                domain=domain,
                requested_url=fetched.requested_url,
                final_url=fetched.final_url,
                title=title,
                page_category=category,
                retrieval_method="playwright",
                status=status,
                http_status_code=fetched.http_status_code,
                clean_text=clean_text,
                discovered_from=discovered_from,
                fetched_at=fetched_at,
                error_message=error_msg,
                preserved_links=preserved_links,
            ),
            meta_desc,
        )

    async def crawl_domain(
        self,
        normalized: NormalizedDomain,
        http_client: httpx.AsyncClient | None = None,
    ) -> CrawlResult:
        """Discover, rank, and crawl pages for a single validated domain."""
        domain = normalized.canonical_domain
        homepage_url = normalized.canonical_url
        started = time.perf_counter()
        logger.info("[%s] Starting domain crawl (%s).", domain, homepage_url)

        warnings: list[str] = []
        errors: list[str] = []
        pages: list[CrawledPage] = []
        discovered_urls: set[str] = {homepage_url}
        visited_urls: set[str] = set()

        owns_client = http_client is None
        client = http_client or httpx.AsyncClient(
            headers={"User-Agent": self._settings.user_agent},
            follow_redirects=True,
        )
        context: BrowserContext | None = None

        try:
            robots: RobotsInfo = await fetch_robots_txt(client, homepage_url)
            if robots.error:
                warnings.append(f"robots.txt unavailable: {robots.error}")

            if not is_url_allowed(robots, homepage_url, user_agent=self._settings.user_agent):
                msg = f"Homepage {homepage_url} is disallowed by robots.txt."
                logger.warning("[%s] %s", domain, msg)
                errors.append(msg)
                return CrawlResult(
                    domain=domain,
                    status="failed",
                    pages=[
                        CrawledPage(
                            domain=domain,
                            requested_url=homepage_url,
                            final_url=None,
                            title="",
                            page_category="homepage",
                            retrieval_method="playwright",
                            status="skipped",
                            http_status_code=None,
                            clean_text="",
                            discovered_from=None,
                            fetched_at=datetime.now(UTC),
                            error_message=msg,
                        )
                    ],
                    pages_discovered=1,
                    pages_succeeded=0,
                    pages_failed=0,
                    warnings=warnings,
                    errors=errors,
                )

            if self._custom_fetcher is None:
                context = await self._create_context()

            # Step 1: Always crawl homepage first.
            visited_urls.add(homepage_url)
            home_fetched = await self._fetch_with_retries(context, domain, homepage_url)
            if home_fetched.final_url:
                normalized_final = normalize_url(home_fetched.final_url)
                if normalized_final:
                    visited_urls.add(normalized_final)

            home_page, _ = self._to_crawled_page(
                domain=domain,
                fetched=home_fetched,
                discovered_from=None,
                category_hint="homepage",
            )
            pages.append(home_page)
            if home_page.status == "failed" and home_page.error_message:
                errors.append(f"Homepage failed: {home_page.error_message}")

            # Step 2: Discover candidate links from homepage + sitemaps.
            candidates: list[DiscoveredLink] = []
            if home_fetched.html and home_page.status == "success":
                home_base = home_fetched.final_url or homepage_url
                home_links = extract_internal_links(
                    home_fetched.html,
                    base_url=home_base,
                    root_domain=domain,
                    depth=1,
                )
                candidates.extend(home_links)
                discovered_urls.update(link.url for link in home_links)
                logger.info(
                    "[%s] Discovered %d internal link(s) from homepage.",
                    domain,
                    len(home_links),
                )

            if self._settings.max_pages > 1 and self._settings.max_crawl_depth >= 1:
                sitemap_result = await discover_sitemap_urls(
                    client,
                    canonical_url=homepage_url,
                    root_domain=domain,
                    declared_sitemaps=robots.sitemaps,
                )
                warnings.extend(sitemap_result.warnings)
                for sitemap_url in sitemap_result.urls:
                    discovered_urls.add(sitemap_url)
                    candidates.append(
                        DiscoveredLink(
                            url=sitemap_url,
                            discovered_from="sitemap",
                            depth=1,
                            source="sitemap",
                        )
                    )

                ranked = rank_candidates(
                    candidates,
                    root_domain=domain,
                    max_candidates=max(self._settings.max_pages * 3, 20),
                    robots=robots,
                    user_agent=self._settings.user_agent,
                )
                logger.info(
                    "[%s] Ranked %d candidate URL(s) from %d total discovered.",
                    domain,
                    len(ranked),
                    len(discovered_urls),
                )

                semaphore = asyncio.Semaphore(self._settings.max_concurrent_pages)

                async def _crawl_one(item: RankedPage) -> tuple[CrawledPage, list[DiscoveredLink]]:
                    async with semaphore:
                        fetched = await self._fetch_with_retries(context, domain, item.url)
                        if fetched.final_url:
                            norm_final = normalize_url(fetched.final_url)
                            if norm_final:
                                visited_urls.add(norm_final)
                        crawled_page, _ = self._to_crawled_page(
                            domain=domain,
                            fetched=fetched,
                            discovered_from=item.discovered_from or homepage_url,
                            anchor_text=item.anchor_text,
                        )
                        child_links: list[DiscoveredLink] = []
                        if (
                            fetched.html
                            and crawled_page.status == "success"
                            and item.depth < self._settings.max_crawl_depth
                        ):
                            child_links = extract_internal_links(
                                fetched.html,
                                base_url=fetched.final_url or item.url,
                                root_domain=domain,
                                depth=item.depth + 1,
                            )
                        return crawled_page, child_links

                frontier: list[RankedPage] = ranked
                while frontier and len(pages) < self._settings.max_pages:
                    remaining = self._settings.max_pages - len(pages)
                    batch: list[RankedPage] = []
                    next_frontier_raw: list[DiscoveredLink] = []

                    for candidate in frontier:
                        if candidate.url in visited_urls:
                            continue
                        visited_urls.add(candidate.url)
                        batch.append(candidate)
                        if len(batch) >= remaining:
                            break

                    if not batch:
                        break

                    batch_results = await asyncio.gather(*(_crawl_one(item) for item in batch))
                    for crawled_page, child_links in batch_results:
                        pages.append(crawled_page)
                        for link in child_links:
                            if link.url not in discovered_urls:
                                discovered_urls.add(link.url)
                                next_frontier_raw.append(link)

                    if next_frontier_raw and len(pages) < self._settings.max_pages:
                        frontier = rank_candidates(
                            next_frontier_raw,
                            root_domain=domain,
                            max_candidates=max(self._settings.max_pages * 2, 10),
                            robots=robots,
                            user_agent=self._settings.user_agent,
                        )
                    else:
                        frontier = []

            succeeded = sum(1 for page in pages if page.status == "success")
            failed = sum(1 for page in pages if page.status == "failed")
            status = _derive_crawl_status(succeeded, failed)

            elapsed = time.perf_counter() - started
            logger.info(
                "[%s] Completed crawl in %.2fs | status=%s | discovered=%d | attempted=%d "
                "| succeeded=%d | failed=%d",
                domain,
                elapsed,
                status,
                len(discovered_urls),
                len(pages),
                succeeded,
                failed,
            )

            return CrawlResult(
                domain=domain,
                status=status,
                pages=pages,
                pages_discovered=len(discovered_urls),
                pages_succeeded=succeeded,
                pages_failed=failed,
                warnings=warnings,
                errors=errors,
            )
        finally:
            if context is not None:
                try:
                    await context.close()
                except Exception as exc:
                    logger.warning("[%s] Error closing browser context: %s", domain, exc)
            if owns_client:
                await client.aclose()

    async def crawl_domains(
        self,
        domains: Sequence[NormalizedDomain],
    ) -> tuple[list[CrawlResult], CrawlExecutionMetrics]:
        """Crawl multiple domains sequentially while reusing the browser and HTTP client."""
        run_started = time.perf_counter()
        results: list[CrawlResult] = []
        metrics = CrawlExecutionMetrics()

        async with httpx.AsyncClient(
            headers={"User-Agent": self._settings.user_agent},
            follow_redirects=True,
        ) as http_client:
            for item in domains:
                try:
                    result = await self.crawl_domain(item, http_client=http_client)
                except Exception as exc:
                    logger.exception(
                        "[%s] Unhandled domain crawl failure: %s",
                        item.canonical_domain,
                        exc,
                    )
                    result = CrawlResult(
                        domain=item.canonical_domain,
                        status="failed",
                        pages=[],
                        pages_discovered=0,
                        pages_succeeded=0,
                        pages_failed=0,
                        warnings=[],
                        errors=[f"Unhandled crawl error: {exc}"],
                    )

                results.append(result)
                metrics.total_domains_processed += 1
                metrics.total_pages_discovered += result.pages_discovered
                metrics.total_pages_attempted += len(result.pages)
                metrics.successful_pages += result.pages_succeeded
                metrics.failed_pages += result.pages_failed

        metrics.total_duration_seconds = round(time.perf_counter() - run_started, 3)
        logger.info(
            "Crawl run finished in %.2fs | domains=%d | discovered=%d | attempted=%d "
            "| succeeded=%d | failed=%d",
            metrics.total_duration_seconds,
            metrics.total_domains_processed,
            metrics.total_pages_discovered,
            metrics.total_pages_attempted,
            metrics.successful_pages,
            metrics.failed_pages,
        )
        return results, metrics
