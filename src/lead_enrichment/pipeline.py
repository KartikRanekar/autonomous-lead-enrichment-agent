"""Unified enrichment workflow with optional LangGraph orchestration and deterministic fallback."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, TypedDict

from lead_enrichment.confidence import (
    calculate_confidence_with_breakdown,
    derive_enrichment_status,
)
from lead_enrichment.config import Settings
from lead_enrichment.content_processor import ProcessingResult, process_crawled_pages
from lead_enrichment.crawler import WebsiteCrawler
from lead_enrichment.domain import NormalizedDomain, normalize_domain, validate_domains
from lead_enrichment.email_extractor import build_contact_points, extract_email_candidates
from lead_enrichment.evidence_validator import validate_and_enrich_evidence
from lead_enrichment.llm_extractor import GeminiExtractionResult, GeminiExtractor
from lead_enrichment.schemas import (
    CompanyEnrichmentResult,
    ConfidenceComponent,
    CrawledPage,
    CrawlResult,
    DomainMetrics,
    EmailCandidate,
    EnrichmentRun,
    ExecutionSummary,
    ExtractionInput,
    LLMExtraction,
    RunMetrics,
    TokenUsage,
)
from lead_enrichment.tavily_fallback import (
    MissingInfoAssessment,
    TavilyFallbackResult,
    TavilyFallbackService,
    assess_missing_information,
)
from lead_enrichment.tracing import TracingState, configure_langsmith, trace_span

logger = logging.getLogger("lead_enrichment.pipeline")


class DomainGraphState(TypedDict, total=False):
    """Serializable LangGraph state for a single domain enrichment run."""

    input_domain: str
    canonical_domain: str
    canonical_url: str
    crawl_result: dict[str, Any]
    processed_pages: list[dict[str, Any]]
    processing_discarded: int
    duplicates_removed: int
    email_candidates: list[dict[str, Any]]
    extraction: dict[str, Any] | None
    external_pages: list[dict[str, Any]]
    needs_tavily: bool
    missing_reasons: list[str]
    confidence_score: float
    confidence_breakdown: list[dict[str, Any]]
    status: str
    warnings: list[str]
    errors: list[str]
    metrics: dict[str, Any]
    company_result: dict[str, Any]
    node_history: list[str]


@dataclass
class _DomainRuntime:
    """In-memory per-domain tracking kept outside serialized LangGraph state."""

    started: float = field(default_factory=time.perf_counter)
    crawl_duration: float = 0.0
    gemini_duration: float = 0.0
    tavily_duration: float = 0.0
    llm_calls: int = 0
    validation_retries: int = 0
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    evidence_accepted: int = 0
    evidence_rejected: int = 0
    tavily_searches: int = 0
    tavily_retrieved: int = 0
    tavily_accepted: int = 0
    tavily_credits: int | None = None
    crawl_retry_count: int = 0
    crawl_timeout_count: int = 0

    def add_llm_result(self, res: GeminiExtractionResult) -> None:
        self.gemini_duration += res.duration_seconds
        self.llm_calls += res.llm_calls
        self.validation_retries += res.validation_retry_count
        self.evidence_accepted += res.evidence_accepted
        self.evidence_rejected += res.evidence_rejected
        if res.input_tokens is not None:
            self.prompt_tokens = (self.prompt_tokens or 0) + res.input_tokens
        if res.output_tokens is not None:
            self.output_tokens = (self.output_tokens or 0) + res.output_tokens
        if res.total_tokens is not None:
            self.total_tokens = (self.total_tokens or 0) + res.total_tokens


def _count_crawl_stats(crawl_result: CrawlResult) -> tuple[int, int]:
    """Return ``(httpx_fallback_count, timeout_count)`` from a CrawlResult."""
    httpx_count = sum(1 for p in crawl_result.pages if p.retrieval_method == "httpx")
    timeout_count = sum(
        1 for p in crawl_result.pages if p.error_message and "timeout" in p.error_message.lower()
    )
    return httpx_count, timeout_count


def _build_domain_metrics(
    runtime: _DomainRuntime,
    crawl_result: CrawlResult,
    processing: ProcessingResult,
    email_count: int,
    extraction: LLMExtraction | None,
    *,
    orchestrator: str,
    langgraph_enabled: bool,
    langgraph_status: str,
    confidence_breakdown: Sequence[ConfidenceComponent] = (),
) -> DomainMetrics:
    httpx_count, timeout_count = _count_crawl_stats(crawl_result)
    return DomainMetrics(
        pages_discovered=crawl_result.pages_discovered,
        pages_attempted=len(crawl_result.pages),
        pages_succeeded=crawl_result.pages_succeeded,
        pages_failed=crawl_result.pages_failed,
        httpx_fallback_count=httpx_count,
        crawl_retry_count=runtime.crawl_retry_count,
        crawl_timeout_count=timeout_count,
        useful_pages_selected=len(processing.pages),
        pages_discarded=len(processing.discarded),
        duplicate_pages_removed=processing.duplicates_removed,
        emails_discovered=email_count,
        leadership_extracted=len(extraction.leadership) if extraction else 0,
        icp_extracted=len(extraction.target_audience) if extraction else 0,
        evidence_accepted=runtime.evidence_accepted,
        evidence_rejected=runtime.evidence_rejected,
        token_usage=TokenUsage(
            prompt_tokens=runtime.prompt_tokens,
            output_tokens=runtime.output_tokens,
            total_tokens=runtime.total_tokens,
            llm_calls=runtime.llm_calls,
            validation_retries=runtime.validation_retries,
        ),
        orchestrator=orchestrator,
        langgraph_enabled=langgraph_enabled,
        langgraph_status=langgraph_status,
        tavily_searches_performed=runtime.tavily_searches,
        tavily_results_retrieved=runtime.tavily_retrieved,
        tavily_results_accepted=runtime.tavily_accepted,
        tavily_credits_used=runtime.tavily_credits,
        crawl_duration_seconds=round(runtime.crawl_duration, 3),
        gemini_duration_seconds=round(runtime.gemini_duration, 3),
        tavily_duration_seconds=round(runtime.tavily_duration, 3),
        total_duration_seconds=round(time.perf_counter() - runtime.started, 3),
        confidence_breakdown=list(confidence_breakdown),
    )


_EXEC_INCLUDE_RE = re.compile(
    r"\b(?:founder|co-founder|cofounder|ceo|cto|coo|cfo|ciso|cpo|cro|cmo|cco|cio|cgo|"
    r"chief\s+\w+|president|vice\s+president|\bvp\b|\bsvp\b|\bevp\b|director|head\s+of|"
    r"general\s+counsel|architect)\b",
    re.IGNORECASE,
)
_EXEC_EXCLUDE_RE = re.compile(
    r"\b(?:analyst|intern|coordinator|specialist|associate|board\s+observer|"
    r"investor|lead\s+series|advisor|fractional)\b",
    re.IGNORECASE,
)


def _is_key_leadership_role(role: str) -> bool:
    """Return True if ``role`` represents founder, C-suite, VP, Director, or department head."""
    cleaned = role.strip()
    if not cleaned:
        return False
    # Exclude obvious non-executive / external roles unless clearly founder or C-suite.
    lower = cleaned.lower()
    is_founder_or_csuite = bool(
        re.search(
            r"\b(?:founder|co-founder|cofounder|ceo|cto|coo|cfo|ciso|cpo|cro|cmo|cio|"
            r"chief\s+(?:executive|technology|operating|financial|security|product|revenue|"
            r"marketing|information|legal))\b",
            lower,
        )
    )
    if _EXEC_EXCLUDE_RE.search(cleaned) and not is_founder_or_csuite:
        return False
    if lower in {"enterprise gtm", "gtm", "sales", "marketing", "engineering"}:
        return False
    return bool(_EXEC_INCLUDE_RE.search(cleaned))


def _filter_leadership(extraction: LLMExtraction | None) -> LLMExtraction | None:
    if extraction is None:
        return None
    extraction.leadership = [
        member for member in extraction.leadership if _is_key_leadership_role(member.role)
    ]
    return extraction


def _cap_icp_segments(extraction: LLMExtraction | None, max_items: int = 6) -> LLMExtraction | None:
    if extraction is None:
        return None
    # Keep distinct descriptions, prioritizing official_website evidence, capped at max_items.
    seen: set[str] = set()
    official: list[Any] = []
    other: list[Any] = []
    for item in extraction.target_audience:
        key = " ".join(item.description.strip().lower().split())
        if not key or key in seen:
            continue
        seen.add(key)
        if any(ev.source_type == "official_website" for ev in item.evidence):
            official.append(item)
        else:
            other.append(item)
    extraction.target_audience = (official + other)[:max_items]
    return extraction


def _merge_extractions(
    primary: LLMExtraction | None,
    secondary: LLMExtraction | None,
    official_pages: Sequence[CrawledPage],
    external_pages: Sequence[CrawledPage],
    combined_emails: Sequence[EmailCandidate],
) -> tuple[LLMExtraction | None, list[str], int, int]:
    """Merge verified findings from Tavily fallback into primary extraction.

    Preserves official company overview and official ICP segments whenever already
    supported. Validates all combined evidence and contact points against the full
    set of retrieved official + external pages so timestamps and provenance stay exact.
    """
    if primary is None and secondary is None:
        return None, [], 0, 0

    if primary is None:
        assert secondary is not None
        merged = secondary.model_copy(deep=True)
    else:
        merged = primary.model_copy(deep=True)
        if secondary is not None:
            # Only fill company_overview from external search if official site had none.
            if not merged.company_overview and secondary.company_overview:
                merged.company_overview = secondary.company_overview
                merged.overview_evidence = list(secondary.overview_evidence)

            # Never overwrite/bloat good official ICP segments with external directory pages.
            if not merged.target_audience and secondary.target_audience:
                merged.target_audience = list(secondary.target_audience)

            by_name = {m.name.strip().lower(): m for m in merged.leadership}
            for candidate in secondary.leadership:
                if not _is_key_leadership_role(candidate.role):
                    continue
                key = candidate.name.strip().lower()
                if not key:
                    continue
                existing = by_name.get(key)
                if existing is None:
                    merged.leadership.append(candidate)
                    by_name[key] = candidate
                else:
                    if not existing.linkedin_url and candidate.linkedin_url:
                        existing.linkedin_url = candidate.linkedin_url
                        existing.linkedin_evidence = list(candidate.linkedin_evidence)
                    if not existing.evidence and candidate.evidence:
                        existing.evidence = list(candidate.evidence)

    # Filter leadership & cap ICP cleanly before final provenance validation.
    merged = _filter_leadership(merged)
    merged = _cap_icp_segments(merged, max_items=6)
    assert merged is not None

    # Build contact points from official/combined emails and validate against ALL retrieved pages.
    merged.contact_points = build_contact_points(combined_emails)
    validated, report = validate_and_enrich_evidence(
        merged,
        official_pages,
        external_pages=external_pages,
    )
    # Retain only contact points whose evidence actually passed validation.
    validated.contact_points = [cp for cp in validated.contact_points if cp.evidence]
    # Re-tag external source types strictly based on external_pages.
    ext_urls = {
        (p.final_url or p.requested_url).rstrip("/").lower() for p in external_pages
    }
    if ext_urls:
        _mark_external_source_type(validated, ext_urls)
    return validated, report.warnings, report.retained, report.removed + report.linkedin_removed


def build_compact_output(run: EnrichmentRun) -> dict[str, Any]:
    """Produce a concise, assignment-ready JSON dict without raw page clean_text."""
    companies: list[dict[str, Any]] = []
    for company in run.companies:
        ext = company.extracted_data
        companies.append(
            {
                "domain": company.canonical_domain,
                "status": company.status,
                "data_confidence_score": company.data_confidence_score,
                "company_overview": ext.company_overview if ext else None,
                "overview_evidence": (
                    [ev.model_dump(mode="json") for ev in ext.overview_evidence] if ext else []
                ),
                "target_audience": (
                    [item.model_dump(mode="json") for item in ext.target_audience] if ext else []
                ),
                "contact_points": (
                    [cp.model_dump(mode="json") for cp in ext.contact_points] if ext else []
                ),
                "leadership": (
                    [m.model_dump(mode="json") for m in ext.leadership] if ext else []
                ),
                "warnings": company.warnings,
            }
        )
    return {
        "schema_version": run.schema_version,
        "generated_at": run.generated_at.isoformat(),
        "execution_summary": run.execution_summary.model_dump(mode="json"),
        "companies": companies,
        "rejected_domains": [r.model_dump(mode="json") for r in run.rejected_domains],
    }


def _build_execution_summary(
    total: int,
    companies: Sequence[CompanyEnrichmentResult],
    rejected_count: int,
) -> ExecutionSummary:
    counts = {"not_started": 0, "success": 0, "partial_success": 0, "failed": 0}
    for company in companies:
        counts[company.status] += 1
    return ExecutionSummary(
        total=total,
        accepted=len(companies),
        rejected=rejected_count,
        not_started=counts["not_started"],
        success=counts["success"],
        partial_success=counts["partial_success"],
        failed=counts["failed"],
    )


def aggregate_run_metrics(
    companies: Sequence[CompanyEnrichmentResult],
    *,
    langgraph_enabled: bool,
    langgraph_status: str,
    tracing: TracingState,
    total_duration_seconds: float,
) -> RunMetrics:
    """Aggregate per-domain metrics into run-level metrics without inventing token counts."""
    metrics = RunMetrics(
        langgraph_enabled=langgraph_enabled,
        langgraph_status=langgraph_status,
        langsmith_enabled=tracing.enabled,
        langsmith_errors=list(tracing.errors),
        total_duration_seconds=round(total_duration_seconds, 3),
    )

    prompt_sum: int | None = None
    output_sum: int | None = None
    total_sum: int | None = None

    for company in companies:
        dm = company.metrics
        if dm is None:
            continue
        metrics.pages_discovered += dm.pages_discovered
        metrics.pages_attempted += dm.pages_attempted
        metrics.pages_succeeded += dm.pages_succeeded
        metrics.pages_failed += dm.pages_failed
        metrics.httpx_fallback_count += dm.httpx_fallback_count
        metrics.useful_pages_selected += dm.useful_pages_selected
        metrics.pages_discarded += dm.pages_discarded
        metrics.duplicate_pages_removed += dm.duplicate_pages_removed
        metrics.emails_discovered += dm.emails_discovered
        metrics.leadership_extracted += dm.leadership_extracted
        metrics.icp_extracted += dm.icp_extracted
        metrics.evidence_accepted += dm.evidence_accepted
        metrics.evidence_rejected += dm.evidence_rejected
        metrics.tavily_searches_performed += dm.tavily_searches_performed
        metrics.tavily_results_retrieved += dm.tavily_results_retrieved
        metrics.tavily_results_accepted += dm.tavily_results_accepted

        metrics.token_usage.llm_calls += dm.token_usage.llm_calls
        metrics.token_usage.validation_retries += dm.token_usage.validation_retries
        if dm.token_usage.prompt_tokens is not None:
            prompt_sum = (prompt_sum or 0) + dm.token_usage.prompt_tokens
        if dm.token_usage.output_tokens is not None:
            output_sum = (output_sum or 0) + dm.token_usage.output_tokens
        if dm.token_usage.total_tokens is not None:
            total_sum = (total_sum or 0) + dm.token_usage.total_tokens

    metrics.token_usage.prompt_tokens = prompt_sum
    metrics.token_usage.output_tokens = output_sum
    metrics.token_usage.total_tokens = total_sum
    return metrics


async def _enrich_domain_deterministic(
    norm_domain: NormalizedDomain,
    settings: Settings,
    crawler: WebsiteCrawler,
    extractor: GeminiExtractor,
    tavily: TavilyFallbackService,
    tracing: TracingState,
    *,
    langgraph_status: str = "disabled",
) -> CompanyEnrichmentResult:
    """Execute the full enrichment workflow deterministically for one domain."""
    runtime = _DomainRuntime()
    domain = norm_domain.canonical_domain
    warnings: list[str] = []
    errors: list[str] = []

    with trace_span(
        tracing,
        name=f"enrich_domain:{domain}",
        run_type="chain",
        inputs={"domain": domain, "orchestrator": "deterministic"},
    ) as span_out:
        crawl_started = time.perf_counter()
        crawl_result = await crawler.crawl_domain(norm_domain)
        runtime.crawl_duration = time.perf_counter() - crawl_started
        warnings.extend(crawl_result.warnings)
        errors.extend(crawl_result.errors)

        processing = process_crawled_pages(crawl_result.pages)
        emails = extract_email_candidates(processing.pages)

        extraction_input = ExtractionInput(
            domain=domain,
            pages=processing.pages,
            email_candidates=emails,
        )
        llm_res = extractor.extract(extraction_input, tracing=tracing)
        runtime.add_llm_result(llm_res)
        warnings.extend(llm_res.warnings)
        errors.extend(llm_res.errors)

        extraction = llm_res.extraction
        external_pages: list[CrawledPage] = []
        combined_emails = list(emails)

        assessment = assess_missing_information(extraction, emails)
        if settings.is_tavily_enabled and assessment.needs_fallback:
            with trace_span(
                tracing,
                name="tavily_fallback",
                run_type="tool",
                inputs={"domain": domain, "reasons": assessment.reasons},
            ) as tav_out:
                existing_names = [m.name for m in extraction.leadership] if extraction else []
                tav_res: TavilyFallbackResult = tavily.search_and_extract(
                    domain,
                    assessment,
                    existing_leaders=existing_names,
                )
                runtime.tavily_duration = tav_res.duration_seconds
                runtime.tavily_searches = tav_res.searches_performed
                runtime.tavily_retrieved = tav_res.results_retrieved
                runtime.tavily_credits = tav_res.credits_used
                warnings.extend(tav_res.warnings)
                errors.extend(tav_res.errors)
                external_pages = tav_res.external_pages
                tav_out["accepted_pages"] = len(external_pages)

            if external_pages:
                seen_emails = {e.email for e in combined_emails}
                for cand in tav_res.email_candidates:
                    if cand.email not in seen_emails:
                        seen_emails.add(cand.email)
                        combined_emails.append(cand)

                ext_input = ExtractionInput(
                    domain=domain,
                    pages=external_pages,
                    email_candidates=[],
                )
                ext_llm_res = extractor.extract(
                    ext_input,
                    external_pages=external_pages,
                    tracing=tracing,
                )
                runtime.add_llm_result(ext_llm_res)
                warnings.extend(ext_llm_res.warnings)
                errors.extend(ext_llm_res.errors)

                if ext_llm_res.extraction is not None:
                    extraction, merge_warnings, retained_n, rejected_n = _merge_extractions(
                        extraction,
                        ext_llm_res.extraction,
                        processing.pages,
                        external_pages,
                        combined_emails,
                    )
                    warnings.extend(merge_warnings)
                    runtime.evidence_accepted = retained_n
                    runtime.evidence_rejected = rejected_n
                    runtime.tavily_accepted = len(external_pages)

        if not external_pages and extraction is not None:
            extraction = _filter_leadership(extraction)
            extraction = _cap_icp_segments(extraction, max_items=6)

        confidence, breakdown = calculate_confidence_with_breakdown(
            extraction=extraction,
            processed_pages=[*processing.pages, *external_pages],
            email_candidates=combined_emails,
            crawl_result=crawl_result,
            warnings=warnings,
            evidence_rejected=runtime.evidence_rejected,
        )
        status = derive_enrichment_status(
            extraction=extraction,
            crawl_result=crawl_result,
            errors=llm_res.errors if extraction is None else [],
        )
        metrics = _build_domain_metrics(
            runtime,
            crawl_result,
            processing,
            len(combined_emails),
            extraction,
            orchestrator="deterministic",
            langgraph_enabled=settings.enable_langgraph,
            langgraph_status=langgraph_status,
            confidence_breakdown=breakdown,
        )
        span_out["status"] = status
        span_out["confidence"] = confidence

    return CompanyEnrichmentResult(
        input_domain=norm_domain.input_domain,
        canonical_domain=domain,
        status=status,
        extracted_data=extraction,
        data_confidence_score=confidence,
        crawl_summary=crawl_result,
        metrics=metrics,
        warnings=warnings,
        errors=errors,
    )


def _mark_external_source_type(extraction: LLMExtraction, external_urls: set[str]) -> None:
    def _tag(ev_list: Sequence[Any]) -> None:
        for ev in ev_list:
            if ev.source_url.rstrip("/").lower() in external_urls:
                ev.source_type = "external_search"

    _tag(extraction.overview_evidence)
    for item in extraction.target_audience:
        _tag(item.evidence)
    for member in extraction.leadership:
        _tag(member.evidence)
        _tag(member.linkedin_evidence)


def build_langgraph_workflow(
    settings: Settings,
    crawler: WebsiteCrawler,
    extractor: GeminiExtractor,
    tavily: TavilyFallbackService,
    tracing: TracingState,
    runtime_store: dict[str, _DomainRuntime],
    processing_store: dict[str, ProcessingResult],
) -> Any:
    """Build and compile the single-domain LangGraph StateGraph calling existing modules."""
    from langgraph.graph import END, START, StateGraph

    def _record(state: DomainGraphState, node: str) -> list[str]:
        return [*state.get("node_history", []), node]

    def validate_domain_node(state: DomainGraphState) -> DomainGraphState:
        norm = normalize_domain(state["input_domain"])
        runtime_store[norm.canonical_domain] = _DomainRuntime()
        return {
            "canonical_domain": norm.canonical_domain,
            "canonical_url": norm.canonical_url,
            "warnings": [],
            "errors": [],
            "external_pages": [],
            "node_history": _record(state, "validate_domain"),
        }

    async def crawl_website_node(state: DomainGraphState) -> DomainGraphState:
        domain = state["canonical_domain"]
        norm = NormalizedDomain(
            input_domain=state["input_domain"],
            canonical_domain=domain,
            canonical_url=state["canonical_url"],
        )
        started = time.perf_counter()
        crawl_result = await crawler.crawl_domain(norm)
        runtime_store[domain].crawl_duration = time.perf_counter() - started
        return {
            "crawl_result": crawl_result.model_dump(mode="json"),
            "warnings": [*state.get("warnings", []), *crawl_result.warnings],
            "errors": [*state.get("errors", []), *crawl_result.errors],
            "node_history": _record(state, "crawl_website"),
        }

    def process_content_node(state: DomainGraphState) -> DomainGraphState:
        domain = state["canonical_domain"]
        crawl_result = CrawlResult.model_validate(state["crawl_result"])
        processing = process_crawled_pages(crawl_result.pages)
        processing_store[domain] = processing
        return {
            "processed_pages": [p.model_dump(mode="json") for p in processing.pages],
            "processing_discarded": len(processing.discarded),
            "duplicates_removed": processing.duplicates_removed,
            "node_history": _record(state, "process_content"),
        }

    def extract_emails_node(state: DomainGraphState) -> DomainGraphState:
        pages = [CrawledPage.model_validate(p) for p in state.get("processed_pages", [])]
        emails = extract_email_candidates(pages)
        return {
            "email_candidates": [e.model_dump(mode="json") for e in emails],
            "node_history": _record(state, "extract_emails"),
        }

    def extract_company_data_node(state: DomainGraphState) -> DomainGraphState:
        domain = state["canonical_domain"]
        pages = [CrawledPage.model_validate(p) for p in state.get("processed_pages", [])]
        emails = [EmailCandidate.model_validate(e) for e in state.get("email_candidates", [])]
        ext_input = ExtractionInput(domain=domain, pages=pages, email_candidates=emails)
        llm_res = extractor.extract(ext_input, tracing=tracing)
        runtime_store[domain].add_llm_result(llm_res)
        return {
            "extraction": (
                llm_res.extraction.model_dump(mode="json") if llm_res.extraction else None
            ),
            "warnings": [*state.get("warnings", []), *llm_res.warnings],
            "errors": [*state.get("errors", []), *llm_res.errors],
            "node_history": _record(state, "extract_company_data"),
        }

    def validate_evidence_node(state: DomainGraphState) -> DomainGraphState:
        raw_ext = state.get("extraction")
        if raw_ext is None:
            return {"node_history": _record(state, "validate_evidence")}
        extraction = LLMExtraction.model_validate(raw_ext)
        pages = [CrawledPage.model_validate(p) for p in state.get("processed_pages", [])]
        ext_pages = [CrawledPage.model_validate(p) for p in state.get("external_pages", [])]
        validated, _ = validate_and_enrich_evidence(
            extraction,
            pages,
            external_pages=ext_pages,
        )
        return {
            "extraction": validated.model_dump(mode="json"),
            "node_history": _record(state, "validate_evidence"),
        }

    def check_missing_information_node(state: DomainGraphState) -> DomainGraphState:
        raw_ext = state.get("extraction")
        extraction = LLMExtraction.model_validate(raw_ext) if raw_ext else None
        emails = [EmailCandidate.model_validate(e) for e in state.get("email_candidates", [])]
        assessment: MissingInfoAssessment = assess_missing_information(extraction, emails)
        needs = settings.is_tavily_enabled and assessment.needs_fallback
        return {
            "needs_tavily": needs,
            "missing_reasons": assessment.reasons,
            "node_history": _record(state, "check_missing_information"),
        }

    def route_after_check(state: DomainGraphState) -> str:
        return "tavily_fallback" if state.get("needs_tavily") else "calculate_confidence"

    def tavily_fallback_node(state: DomainGraphState) -> DomainGraphState:
        domain = state["canonical_domain"]
        raw_ext = state.get("extraction")
        extraction = LLMExtraction.model_validate(raw_ext) if raw_ext else None
        emails = [EmailCandidate.model_validate(e) for e in state.get("email_candidates", [])]
        assessment = assess_missing_information(extraction, emails)
        existing_leaders = [m.name for m in extraction.leadership] if extraction else []

        with trace_span(
            tracing,
            name="tavily_fallback",
            run_type="tool",
            inputs={"domain": domain, "reasons": assessment.reasons},
        ) as tav_out:
            tav_res = tavily.search_and_extract(
                domain,
                assessment,
                existing_leaders=existing_leaders,
            )
            tav_out["accepted_pages"] = len(tav_res.external_pages)

        rt = runtime_store[domain]
        rt.tavily_duration = tav_res.duration_seconds
        rt.tavily_searches = tav_res.searches_performed
        rt.tavily_retrieved = tav_res.results_retrieved
        rt.tavily_credits = tav_res.credits_used

        combined_emails = list(emails)
        seen = {e.email for e in combined_emails}
        for cand in tav_res.email_candidates:
            if cand.email not in seen:
                seen.add(cand.email)
                combined_emails.append(cand)

        return {
            "external_pages": [p.model_dump(mode="json") for p in tav_res.external_pages],
            "email_candidates": [e.model_dump(mode="json") for e in combined_emails],
            "warnings": [*state.get("warnings", []), *tav_res.warnings],
            "errors": [*state.get("errors", []), *tav_res.errors],
            "node_history": _record(state, "tavily_fallback"),
        }

    def merge_enrichment_node(state: DomainGraphState) -> DomainGraphState:
        domain = state["canonical_domain"]
        ext_pages = [CrawledPage.model_validate(p) for p in state.get("external_pages", [])]
        if not ext_pages:
            raw_primary = state.get("extraction")
            if raw_primary is not None:
                primary = LLMExtraction.model_validate(raw_primary)
                primary = _filter_leadership(primary)
                primary = _cap_icp_segments(primary, max_items=6)
                return {
                    "extraction": primary.model_dump(mode="json") if primary else None,
                    "node_history": _record(state, "merge_enrichment"),
                }
            return {"node_history": _record(state, "merge_enrichment")}

        official_pages = [CrawledPage.model_validate(p) for p in state.get("processed_pages", [])]
        emails = [EmailCandidate.model_validate(e) for e in state.get("email_candidates", [])]
        raw_primary = state.get("extraction")
        primary = LLMExtraction.model_validate(raw_primary) if raw_primary else None

        # Extract only leadership/overview gaps from external pages (no official emails here).
        ext_input = ExtractionInput(domain=domain, pages=ext_pages, email_candidates=[])
        ext_llm_res = extractor.extract(ext_input, external_pages=ext_pages, tracing=tracing)
        runtime_store[domain].add_llm_result(ext_llm_res)

        merged = primary
        merge_warnings: list[str] = []
        if ext_llm_res.extraction is not None:
            merged, merge_warnings, retained_n, rejected_n = _merge_extractions(
                primary,
                ext_llm_res.extraction,
                official_pages,
                ext_pages,
                emails,
            )
            runtime_store[domain].evidence_accepted = retained_n
            runtime_store[domain].evidence_rejected = rejected_n
            runtime_store[domain].tavily_accepted = len(ext_pages)

        return {
            "extraction": merged.model_dump(mode="json") if merged else None,
            "warnings": [*state.get("warnings", []), *ext_llm_res.warnings, *merge_warnings],
            "errors": [*state.get("errors", []), *ext_llm_res.errors],
            "node_history": _record(state, "merge_enrichment"),
        }

    def calculate_confidence_node(state: DomainGraphState) -> DomainGraphState:
        crawl_result = CrawlResult.model_validate(state["crawl_result"])
        pages = [CrawledPage.model_validate(p) for p in state.get("processed_pages", [])]
        ext_pages = [CrawledPage.model_validate(p) for p in state.get("external_pages", [])]
        emails = [EmailCandidate.model_validate(e) for e in state.get("email_candidates", [])]
        raw_ext = state.get("extraction")
        extraction = LLMExtraction.model_validate(raw_ext) if raw_ext else None
        if not ext_pages and extraction is not None:
            extraction = _filter_leadership(extraction)
            extraction = _cap_icp_segments(extraction, max_items=6)

        domain = state["canonical_domain"]
        score, breakdown = calculate_confidence_with_breakdown(
            extraction=extraction,
            processed_pages=[*pages, *ext_pages],
            email_candidates=emails,
            crawl_result=crawl_result,
            warnings=state.get("warnings", []),
            evidence_rejected=runtime_store[domain].evidence_rejected,
        )
        status = derive_enrichment_status(
            extraction=extraction,
            crawl_result=crawl_result,
            errors=[] if extraction is not None else state.get("errors", []),
        )
        return {
            "extraction": extraction.model_dump(mode="json") if extraction else None,
            "confidence_score": score,
            "confidence_breakdown": [b.model_dump(mode="json") for b in breakdown],
            "status": status,
            "node_history": _record(state, "calculate_confidence"),
        }

    def serialize_result_node(state: DomainGraphState) -> DomainGraphState:
        domain = state["canonical_domain"]
        crawl_result = CrawlResult.model_validate(state["crawl_result"])
        raw_ext = state.get("extraction")
        extraction = LLMExtraction.model_validate(raw_ext) if raw_ext else None
        emails = [EmailCandidate.model_validate(e) for e in state.get("email_candidates", [])]
        processing = processing_store.get(domain, ProcessingResult())
        breakdown = [
            ConfidenceComponent.model_validate(item)
            for item in state.get("confidence_breakdown", [])
        ]
        metrics = _build_domain_metrics(
            runtime_store[domain],
            crawl_result,
            processing,
            len(emails),
            extraction,
            orchestrator="langgraph",
            langgraph_enabled=True,
            langgraph_status="completed",
            confidence_breakdown=breakdown,
        )
        company = CompanyEnrichmentResult(
            input_domain=state["input_domain"],
            canonical_domain=domain,
            status=state["status"],  # type: ignore[arg-type]
            extracted_data=extraction,
            data_confidence_score=state["confidence_score"],
            crawl_summary=crawl_result,
            metrics=metrics,
            warnings=state.get("warnings", []),
            errors=state.get("errors", []),
        )
        return {
            "metrics": metrics.model_dump(mode="json"),
            "company_result": company.model_dump(mode="json"),
            "node_history": _record(state, "serialize_result"),
        }

    graph = StateGraph(DomainGraphState)
    graph.add_node("validate_domain", validate_domain_node)
    graph.add_node("crawl_website", crawl_website_node)
    graph.add_node("process_content", process_content_node)
    graph.add_node("extract_emails", extract_emails_node)
    graph.add_node("extract_company_data", extract_company_data_node)
    graph.add_node("validate_evidence", validate_evidence_node)
    graph.add_node("check_missing_information", check_missing_information_node)
    graph.add_node("tavily_fallback", tavily_fallback_node)
    graph.add_node("merge_enrichment", merge_enrichment_node)
    graph.add_node("calculate_confidence", calculate_confidence_node)
    graph.add_node("serialize_result", serialize_result_node)

    graph.add_edge(START, "validate_domain")
    graph.add_edge("validate_domain", "crawl_website")
    graph.add_edge("crawl_website", "process_content")
    graph.add_edge("process_content", "extract_emails")
    graph.add_edge("extract_emails", "extract_company_data")
    graph.add_edge("extract_company_data", "validate_evidence")
    graph.add_edge("validate_evidence", "check_missing_information")
    graph.add_conditional_edges(
        "check_missing_information",
        route_after_check,
        {
            "tavily_fallback": "tavily_fallback",
            "calculate_confidence": "calculate_confidence",
        },
    )
    graph.add_edge("tavily_fallback", "merge_enrichment")
    graph.add_edge("merge_enrichment", "calculate_confidence")
    graph.add_edge("calculate_confidence", "serialize_result")
    graph.add_edge("serialize_result", END)

    return graph.compile()


async def run_enrichment_pipeline(
    settings: Settings,
    raw_domains: Sequence[str],
    *,
    crawler: WebsiteCrawler | None = None,
    extractor: GeminiExtractor | None = None,
    tavily: TavilyFallbackService | None = None,
    tracing: TracingState | None = None,
) -> EnrichmentRun:
    """Run the unified Phase 5 enrichment workflow with optional LangGraph & safe fallback."""
    run_started = time.perf_counter()
    validation = validate_domains(raw_domains)
    trace_state = tracing if tracing is not None else configure_langsmith(settings)
    llm_extractor = extractor or GeminiExtractor(settings)
    tavily_service = tavily or TavilyFallbackService(settings)

    owns_crawler = crawler is None
    active_crawler = crawler or WebsiteCrawler(settings)
    companies: list[CompanyEnrichmentResult] = []
    langgraph_status = "disabled"
    langgraph_failed = False

    try:
        if owns_crawler:
            await active_crawler.__aenter__()

        compiled_graph: Any | None = None
        runtime_store: dict[str, _DomainRuntime] = {}
        processing_store: dict[str, ProcessingResult] = {}

        if settings.enable_langgraph:
            try:
                compiled_graph = build_langgraph_workflow(
                    settings,
                    active_crawler,
                    llm_extractor,
                    tavily_service,
                    trace_state,
                    runtime_store,
                    processing_store,
                )
                langgraph_status = "completed"
            except Exception as exc:
                langgraph_failed = True
                langgraph_status = f"fallback_after_init_error: {exc.__class__.__name__}"
                logger.warning(
                    "LangGraph compilation failed (%s). Falling back to deterministic runner.",
                    exc,
                )

        with trace_span(
            trace_state,
            name="enrichment_run",
            run_type="chain",
            inputs={
                "domains": [d.canonical_domain for d in validation.accepted],
                "langgraph_enabled": settings.enable_langgraph,
                "tavily_enabled": settings.is_tavily_enabled,
            },
        ) as run_span:
            for norm_domain in validation.accepted:
                domain = norm_domain.canonical_domain
                if compiled_graph is not None and not langgraph_failed:
                    try:
                        final_state = await compiled_graph.ainvoke(
                            {"input_domain": norm_domain.input_domain}
                        )
                        company_result = CompanyEnrichmentResult.model_validate(
                            final_state["company_result"]
                        )
                        companies.append(company_result)
                        continue
                    except Exception as exc:
                        langgraph_failed = True
                        langgraph_status = f"fallback_after_error: {exc.__class__.__name__}"
                        logger.warning(
                            "[%s] LangGraph execution failed (%s). Continuing unfinished domains "
                            "with deterministic orchestration while preserving completed results.",
                            domain,
                            exc,
                        )

                try:
                    company_result = await _enrich_domain_deterministic(
                        norm_domain,
                        settings,
                        active_crawler,
                        llm_extractor,
                        tavily_service,
                        trace_state,
                        langgraph_status=langgraph_status,
                    )
                except Exception as exc:
                    logger.exception(
                        "[%s] Unhandled deterministic enrichment failure: %s",
                        domain,
                        exc,
                    )
                    company_result = CompanyEnrichmentResult(
                        input_domain=norm_domain.input_domain,
                        canonical_domain=domain,
                        status="failed",
                        extracted_data=None,
                        data_confidence_score=0.0,
                        warnings=[],
                        errors=[f"Unhandled enrichment error: {exc}"],
                    )
                companies.append(company_result)

            summary = _build_execution_summary(
                total=len(raw_domains),
                companies=companies,
                rejected_count=len(validation.rejected),
            )
            run_metrics = aggregate_run_metrics(
                companies,
                langgraph_enabled=settings.enable_langgraph,
                langgraph_status=langgraph_status,
                tracing=trace_state,
                total_duration_seconds=time.perf_counter() - run_started,
            )
            run_span["execution_summary"] = summary.model_dump()
            run_span["langgraph_status"] = langgraph_status
    finally:
        if owns_crawler:
            await active_crawler.close()

    return EnrichmentRun(
        execution_summary=summary,
        companies=companies,
        rejected_domains=validation.rejected,
        metrics=run_metrics,
    )
