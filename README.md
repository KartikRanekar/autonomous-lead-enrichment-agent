# Autonomous Lead Enrichment Agent

## Objective

Autonomous Lead Enrichment Agent is a Python pipeline designed to validate company domains, gather structured text and metadata from official company websites, extract evidence-backed business intelligence, and emit deterministic, schema-validated JSON output.

## Current Scope (Phase 1 — Foundation Only)

### Implemented in Phase 1
- `src`-layout Python 3.11+ package (`lead_enrichment`) managed with `uv` and locked via `uv.lock`.
- Offline domain parsing, normalization, IDNA encoding check, syntax/safety validation, and deduplication (`domain.py`).
- Strongly typed Pydantic v2 models defining the end-to-end data contract (`schemas.py`).
- Environment-based configuration via `pydantic-settings` and `.env.example` (`config.py`), runnable with no API keys.
- Standard Python console + file logging (`logs/app.log`) without duplicate handlers or secret exposure (`logging_config.py`).
- Initial `argparse` CLI that validates inputs and exports pretty-printed JSON with `not_started` records (`cli.py`).
- Automated unit tests (`pytest`) and linting configuration (`ruff`).

### Planned for Future Phases (Not Yet Implemented)
- Web crawling and page discovery (`httpx` / `playwright`).
- HTML cleaning and email candidate extraction.
- LLM-based structured extraction (Gemini API).
- External search enrichment (Tavily API, gated by `ENABLE_TAVILY`).
- Multi-step workflow orchestration (LangGraph, gated by `ENABLE_LANGGRAPH`).
- Deterministic `data_confidence_score` calculation from verified evidence.

No network calls, DNS lookups, crawling, or AI API calls occur in Phase 1.

## Architecture & Module Responsibilities

```text
src/lead_enrichment/
├── __init__.py        # Public package exports
├── domain.py          # Offline domain validation, normalization, and deduplication
├── schemas.py         # Pydantic v2 models and crawler-to-extractor data contracts
├── config.py          # pydantic-settings configuration with safe defaults
├── logging_config.py  # Console + file logging setup (logs/app.log)
└── cli.py             # argparse CLI entrypoint for Phase 1 JSON generation
tests/
├── test_domain.py     # Domain validation, normalization, and rejection tests
└── test_schemas.py    # Schema validation, contract enforcement, and CLI run tests
```

## Crawler-to-Extractor Data Contract

The future crawler must hand off data to the extractor through `ExtractionInput`, containing only cleaned text, structured metadata, and source URLs—never raw HTML:

- **`ExtractionInput`**: `domain`, `pages: list[CrawledPage]`, `email_candidates: list[EmailCandidate]`
- **`CrawledPage`**: `domain`, `requested_url`, `final_url`, `title`, `page_category`, `retrieval_method`, `status`, `http_status_code`, `clean_text`, `discovered_from`, `fetched_at`, `error_message` (`extra="forbid"` rejects unexpected fields such as `raw_html`).
- **`EmailCandidate`**: `email`, `source_url`, `evidence`
- **`LLMExtraction`**: `company_overview`, `overview_evidence`, `target_audience`, `contact_points`, `leadership`.
  - Intentionally excludes `data_confidence_score`, which is reserved for deterministic application logic on `CompanyEnrichmentResult`.

All list fields default to `[]` (never `null`). Genuinely unavailable extracted fields are nullable (`None`).

## Installation (using `uv`)

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Environment Configuration

Copy `.env.example` to `.env` if you want to customize runtime settings (not required in Phase 1):

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | unset | Future Gemini API key (unused in Phase 1) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Future Gemini model name |
| `TAVILY_API_KEY` | unset | Future Tavily API key (unused in Phase 1) |
| `ENABLE_TAVILY` | `false` | Feature flag for future Tavily search |
| `ENABLE_LANGGRAPH` | `false` | Feature flag for future LangGraph orchestration |
| `MAX_PAGES` | `10` | Maximum pages per domain for future crawling |
| `MAX_RETRIES` | `2` | Retry limit for future HTTP/browser requests |
| `NAVIGATION_TIMEOUT_MS` | `30000` | Timeout in ms for future browser navigation |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |
| `OUTPUT_DIR` | `outputs` | Default directory for generated JSON artifacts |

API keys are stored using `SecretStr` and are never logged.

## Usage

Generate the initial Phase 1 output JSON:

```bash
uv run python -m lead_enrichment.cli --domains postman.com supabase.com vapi.ai --output outputs/initial_output.json
```

The CLI prints accepted and rejected domains, creates the output directory if needed, logs execution details to `logs/app.log`, and writes valid pretty-printed JSON with status `not_started` and no fabricated company data.

## Testing & Linting

```bash
uv run pytest
uv run ruff check .
```
