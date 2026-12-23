"""Command-line interface for Phase 1 validation, Phase 2 crawling, and Phase 3 enrichment."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from pathlib import Path

from lead_enrichment.confidence import calculate_confidence_score, derive_enrichment_status
from lead_enrichment.config import Settings, get_settings
from lead_enrichment.content_processor import process_crawled_pages
from lead_enrichment.crawler import CrawlRunOutput, WebsiteCrawler
from lead_enrichment.domain import validate_domains
from lead_enrichment.email_extractor import extract_email_candidates
from lead_enrichment.llm_extractor import GeminiExtractor
from lead_enrichment.logging_config import configure_logging
from lead_enrichment.schemas import (
    CompanyEnrichmentResult,
    EnrichmentRun,
    ExecutionSummary,
    ExtractionInput,
)


def build_parser(
    default_output: Path,
    default_crawl_output: Path,
    default_enrich_output: Path,
) -> argparse.ArgumentParser:
    """Create the argument parser for Phase 1, Phase 2, and Phase 3 CLI modes."""
    parser = argparse.ArgumentParser(
        prog="lead-enrichment",
        description=(
            "Validate company domains (Phase 1), crawl websites (--crawl, Phase 2), "
            "or run full crawl + content processing + Gemini enrichment (--enrich, Phase 3)."
        ),
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        required=True,
        help="One or more company domains or HTTP/HTTPS root URLs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help=f"Path to write Phase 1 JSON output (default: {default_output}).",
    )
    parser.add_argument(
        "--crawl",
        action="store_true",
        help="Enable Phase 2 website discovery and Playwright browser crawling.",
    )
    parser.add_argument(
        "--crawl-output",
        type=Path,
        default=default_crawl_output,
        help=f"Path to write Phase 2 crawl results JSON (default: {default_crawl_output}).",
    )
    parser.add_argument(
        "--enrich",
        action="store_true",
        help="Enable Phase 3 full pipeline: crawl, process, email extraction, Gemini LLM.",
    )
    parser.add_argument(
        "--enrich-output",
        type=Path,
        default=default_enrich_output,
        help=f"Path to write Phase 3 enriched JSON output (default: {default_enrich_output}).",
    )
    return parser


def build_execution_summary(
    total: int,
    companies: Sequence[CompanyEnrichmentResult],
    rejected_count: int,
) -> ExecutionSummary:
    """Compute aggregate status counts for an enrichment run."""
    counts = {
        "not_started": 0,
        "success": 0,
        "partial_success": 0,
        "failed": 0,
    }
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


def create_initial_run(raw_domains: Sequence[str]) -> EnrichmentRun:
    """Validate inputs and construct a Phase 1 EnrichmentRun with status ``not_started``."""
    validation = validate_domains(raw_domains)
    companies = [
        CompanyEnrichmentResult(
            input_domain=item.input_domain,
            canonical_domain=item.canonical_domain,
            status="not_started",
        )
        for item in validation.accepted
    ]
    summary = build_execution_summary(
        total=len(raw_domains),
        companies=companies,
        rejected_count=len(validation.rejected),
    )
    return EnrichmentRun(
        execution_summary=summary,
        companies=companies,
        rejected_domains=validation.rejected,
    )


async def _run_crawl(settings: Settings, raw_domains: Sequence[str]) -> tuple[CrawlRunOutput, list]:
    validation = validate_domains(raw_domains)
    async with WebsiteCrawler(settings) as crawler:
        results, metrics = await crawler.crawl_domains(validation.accepted)
    return CrawlRunOutput(metrics=metrics, results=results), validation.rejected


async def _run_enrich(
    settings: Settings,
    raw_domains: Sequence[str],
    extractor: GeminiExtractor | None = None,
    crawler: WebsiteCrawler | None = None,
) -> EnrichmentRun:
    validation = validate_domains(raw_domains)
    if crawler is not None:
        crawl_results, _ = await crawler.crawl_domains(validation.accepted)
    else:
        async with WebsiteCrawler(settings) as owned_crawler:
            crawl_results, _ = await owned_crawler.crawl_domains(validation.accepted)

    llm_extractor = extractor or GeminiExtractor(settings)
    companies: list[CompanyEnrichmentResult] = []

    for norm_domain, crawl_result in zip(validation.accepted, crawl_results, strict=True):
        try:
            processed = process_crawled_pages(crawl_result.pages)
            emails = extract_email_candidates(processed.pages)

            extraction_input = ExtractionInput(
                domain=crawl_result.domain,
                pages=processed.pages,
                email_candidates=emails,
            )
            llm_result = llm_extractor.extract(extraction_input)

            warnings = list(crawl_result.warnings) + list(llm_result.warnings)
            errors = list(crawl_result.errors) + list(llm_result.errors)
            confidence = calculate_confidence_score(
                extraction=llm_result.extraction,
                processed_pages=processed.pages,
                email_candidates=emails,
                crawl_result=crawl_result,
            )
            status = derive_enrichment_status(
                extraction=llm_result.extraction,
                crawl_result=crawl_result,
                errors=llm_result.errors,
            )

            companies.append(
                CompanyEnrichmentResult(
                    input_domain=norm_domain.input_domain,
                    canonical_domain=norm_domain.canonical_domain,
                    status=status,
                    extracted_data=llm_result.extraction,
                    data_confidence_score=confidence,
                    crawl_summary=crawl_result,
                    warnings=warnings,
                    errors=errors,
                )
            )
        except Exception as exc:
            companies.append(
                CompanyEnrichmentResult(
                    input_domain=norm_domain.input_domain,
                    canonical_domain=norm_domain.canonical_domain,
                    status="failed",
                    extracted_data=None,
                    data_confidence_score=0.0,
                    crawl_summary=crawl_result,
                    warnings=list(crawl_result.warnings),
                    errors=list(crawl_result.errors) + [f"Unhandled enrichment error: {exc}"],
                )
            )

    summary = build_execution_summary(
        total=len(raw_domains),
        companies=companies,
        rejected_count=len(validation.rejected),
    )
    return EnrichmentRun(
        execution_summary=summary,
        companies=companies,
        rejected_domains=validation.rejected,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Phase 1, Phase 2, or Phase 3 CLI and exit with code 0 on success."""
    settings = get_settings()
    logger = configure_logging(log_level=settings.log_level)

    parser = build_parser(
        default_output=settings.output_dir / "initial_output.json",
        default_crawl_output=settings.output_dir / "crawl_results.json",
        default_enrich_output=settings.output_dir / "enriched_output.json",
    )
    args = parser.parse_args(argv)

    if args.enrich:
        run = asyncio.run(_run_enrich(settings, args.domains))
        output_path: Path = args.enrich_output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8")

        logger.info("Wrote enrichment results to %s", output_path)
        print(f"Enriched domains ({len(run.companies)}):")
        for company in run.companies:
            print(
                f"  - {company.canonical_domain}: status={company.status} "
                f"| confidence={company.data_confidence_score}"
            )
        print(f"Rejected domains ({len(run.rejected_domains)}):")
        if not run.rejected_domains:
            print("  (none)")
        for rejected_item in run.rejected_domains:
            print(f"  - {rejected_item.input}: {rejected_item.reason}")
        print(f"Output written to: {output_path}")
        return 0

    if args.crawl:
        crawl_output, rejected = asyncio.run(_run_crawl(settings, args.domains))
        output_path = args.crawl_output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(crawl_output.model_dump_json(indent=2) + "\n", encoding="utf-8")

        print(f"Crawled domains ({len(crawl_output.results)}):")
        for res in crawl_output.results:
            print(
                f"  - {res.domain}: status={res.status} | discovered={res.pages_discovered} "
                f"| succeeded={res.pages_succeeded} | failed={res.pages_failed}"
            )
        print(f"Rejected domains ({len(rejected)}):")
        if not rejected:
            print("  (none)")
        for item in rejected:
            print(f"  - {item.input}: {item.reason}")
        metrics = crawl_output.metrics
        print(
            f"Summary: domains={metrics.total_domains_processed}, "
            f"discovered={metrics.total_pages_discovered}, "
            f"attempted={metrics.total_pages_attempted}, "
            f"succeeded={metrics.successful_pages}, "
            f"failed={metrics.failed_pages}, "
            f"duration={metrics.total_duration_seconds:.2f}s"
        )
        logger.info("Wrote crawl results to %s", output_path)
        print(f"Output written to: {output_path}")
        return 0

    run = create_initial_run(args.domains)

    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8")

    logger.info(
        "Validated %d input(s): %d accepted, %d rejected.",
        run.execution_summary.total,
        run.execution_summary.accepted,
        run.execution_summary.rejected,
    )
    print(f"Accepted domains ({len(run.companies)}):")
    for company in run.companies:
        print(f"  - {company.canonical_domain} (from: {company.input_domain})")

    print(f"Rejected domains ({len(run.rejected_domains)}):")
    if not run.rejected_domains:
        print("  (none)")
    for rejected_item in run.rejected_domains:
        print(f"  - {rejected_item.input}: {rejected_item.reason}")

    logger.info("Wrote initial enrichment output to %s", output_path)
    print(f"Output written to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
