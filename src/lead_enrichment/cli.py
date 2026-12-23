"""Command-line interface for Phase 1 domain validation and output initialization."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from lead_enrichment.config import get_settings
from lead_enrichment.domain import validate_domains
from lead_enrichment.logging_config import configure_logging
from lead_enrichment.schemas import (
    CompanyEnrichmentResult,
    EnrichmentRun,
    ExecutionSummary,
)


def build_parser(default_output: Path) -> argparse.ArgumentParser:
    """Create the argument parser for the Phase 1 CLI."""
    parser = argparse.ArgumentParser(
        prog="lead-enrichment",
        description=(
            "Validate company domains and generate an initial Phase 1 enrichment JSON artifact "
            "without performing any network or LLM calls."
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
        help=f"Path to write the JSON output file (default: {default_output}).",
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


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Phase 1 CLI and exit with code 0 on success."""
    settings = get_settings()
    logger = configure_logging(log_level=settings.log_level)

    parser = build_parser(default_output=settings.output_dir / "initial_output.json")
    args = parser.parse_args(argv)

    run = create_initial_run(args.domains)

    output_path: Path = args.output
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
    for rejected in run.rejected_domains:
        print(f"  - {rejected.input}: {rejected.reason}")

    logger.info("Wrote initial enrichment output to %s", output_path)
    print(f"Output written to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
