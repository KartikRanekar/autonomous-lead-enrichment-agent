# Autonomous Lead Enrichment Agent

## Objective

Autonomous Lead Enrichment Agent is a Python pipeline designed to validate company domains, discover and crawl relevant official company webpages, extract evidence-backed business intelligence, and emit deterministic, schema-validated JSON output.

## Current Scope

### Implemented in Phase 1 (Foundation)
- `src`-layout Python 3.11+ package (`lead_enrichment`) managed with `uv` and locked via `uv.lock`.
- Offline domain parsing, normalization, IDNA encoding check, syntax/safety validation, and deduplication (`domain.py`).
- Strongly typed Pydantic v2 models defining the end-to-end data contract (`schemas.py`).
- Environment-based configuration via `pydantic-settings` and `.env.example` (`config.py`), runnable with no API keys.
- Standard Python console + file logging (`logs/app.log`) without duplicate handlers or secret exposure (`logging_config.py`).
- Initial `argparse` CLI generating pretty-printed JSON with `not_started` records (`cli.py`).

### Implemented in Phase 2 (Website Discovery & Browser Automation)
- Asynchronous Playwright Chromium crawler (`crawler.py`) reusing a single browser instance across domains with isolated per-domain contexts, timeouts, bounded retries, conservative concurrency, and safe shutdown.
- Website discovery engine (`discovery.py`) covering:
  - Homepage retrieval and internal anchor link extraction.
  - `robots.txt` fetching, parsing, rule enforcement, and declared sitemap discovery.
  - Sitemap and sitemap index XML parsing with `/sitemap.xml` fallback and malformed/error handling.
  - Deterministic page categorization (`homepage`, `about`, `team`, `contact`, `product`, `pricing`, `customers`, `other`) and relevance ranking.
  - Exclusion of auth/login/signup/cart/legal/download pages, noisy subdomains, and external domains.
- HTML-to-clean-text extraction (`content_extractor.py`) using Trafilatura as primary extractor with BeautifulSoup fallback; raw HTML is never stored in Pydantic models.
- Explicit `--crawl` CLI flag emitting `CrawlRunOutput` JSON with validated `CrawlResult` and `CrawledPage` objects and run-level metrics.
- `build_extraction_input()` helper bridging `CrawlResult` to Phase 1's `ExtractionInput` contract.

### Implemented in Phase 3 (Content Processing & Gemini LLM Integration)
- Hyperlink preservation (`PreservedLink` on `CrawledPage`, backward-compatible) capturing LinkedIn profile/company URLs, `mailto:` links, and relevant contact links before raw HTML is discarded.
- Content processing pipeline (`content_processor.py`): whitespace normalization, repeated nav/footer boilerplate stripping, cookie/consent-only & low-information filtering, and duplicate/near-duplicate detection.
- Deterministic email extraction (`email_extractor.py`): regex + validation across `mailto:` links, page titles, and clean text, with placeholder filtering, deduplication, and deterministic categorization (`sales`, `support`, `press`, `general`, etc.).
- Prompt safety & grounding (`prompts.py`): untrusted-data delimiting with prompt-injection resistance, two-sentence overview rule, and strict evidence/no-hallucination instructions.
- Official `google-genai` integration (`llm_extractor.py`): structured Pydantic `LLMExtraction` output, bounded transient retries, token/duration logging, post-validation LinkedIn URL provenance check, and deterministic `contact_points` merge.
- Deterministic heuristic confidence scoring (`confidence.py`): rule-based `[0.0, 1.0]` score (not a calibrated probability) based on source coverage, verified evidence, ICP, leadership/LinkedIn provenance, and public contact coverage.
- Explicit `--enrich` / `--enrich-output` CLI mode emitting Phase 1 `EnrichmentRun` JSON.

### Implemented in Phase 4 (Resilience & Validation)
- Configurable timeouts across Playwright launch/navigation (`NAVIGATION_TIMEOUT_MS`), HTTPX requests (`HTTP_TIMEOUT_S`), and Gemini API calls (`GEMINI_TIMEOUT_S`).
- Bounded exponential backoff retries for transient failures (timeouts, 429, 5xx) with `Retry-After` support capped by `MAX_RETRY_AFTER_S`; non-retryable failures (`401`, `403`, `404`, invalid domains, auth errors) fail fast.
- Recoverable **HTTPX fallback** when Playwright fails due to timeouts, network errors, empty HTML, or 429/5xx — respecting domain boundaries and `robots.txt`, feeding HTML through the same extractor pipeline, and recording `retrieval_method: "httpx"`.
- One bounded **LLM validation recovery retry** when Gemini returns malformed JSON or Pydantic-invalid output, passing validation error details back to the model without fabricating fields.
- Reusable **evidence validator** (`evidence_validator.py`): checks `http`/`https` schemes, confirms every `source_url` was retrieved, verifies excerpt support against page content, verifies LinkedIn URLs against preserved HTML links, and populates `SourceEvidence.retrieved_at` from `CrawledPage.fetched_at`.
- Hardened deterministic confidence scorer (`confidence.py`) accounting for excerpt support and crawl completeness.
- Per-domain failure isolation across both crawling and enrichment so one failing domain never aborts the rest of the run.

### Implemented in Phase 5 (Integration, LangGraph, LangSmith & Tavily)
- Unified enrichment workflow (`pipeline.py`) connecting domain validation → crawling → content processing → deterministic email extraction → Gemini structured extraction → evidence validation → conditional Tavily fallback → merge → confidence scoring → JSON serialization.
- Optional **LangGraph** `StateGraph` orchestration (`ENABLE_LANGGRAPH`) calling existing project modules with zero logic duplication and a conditional edge to Tavily only when meaningful information is missing (e.g. missing leadership, missing LinkedIn URLs, missing contact email, or missing overview).
- Mandatory **deterministic fallback**: if LangGraph compilation or execution fails, already completed domain results are preserved and remaining domains finish via the deterministic runner.
- Optional **LangSmith** tracing (`ENABLE_LANGSMITH` / `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT`) with explicit spans around `google-genai` calls and Tavily fallback; gracefully disables tracing on auth/permission/network errors.
- Conditional **Tavily** fallback (`tavily_fallback.py`, `ENABLE_TAVILY_FALLBACK` / `ENABLE_TAVILY`) using `tavily-python` with targeted domain-scoped queries, bounded searches/results, snippet-only rejection, external provenance (`source_type="external_search"`), and `retrieved_at` timestamps.
- Backward-compatible per-domain `DomainMetrics` and aggregate `RunMetrics` (`schemas.py`) including exact Gemini `TokenUsage` from SDK metadata (never invented when unavailable).

### Planned for Future Phases (Not Yet Implemented)
- Frontend/dashboard, database/CRM persistence, or multi-agent architectures (intentionally out of scope).

## Architecture & Module Responsibilities

```text
src/lead_enrichment/
├── __init__.py           # Public package exports
├── domain.py             # Offline domain validation, normalization, and deduplication
├── schemas.py            # Pydantic v2 models and crawler-to-extractor data contracts
├── config.py             # pydantic-settings configuration with safe defaults
├── logging_config.py     # Console + file logging setup (logs/app.log)
├── content_extractor.py  # Trafilatura + BeautifulSoup clean-text & title extraction
├── discovery.py          # robots.txt, sitemaps, internal links, categorization, ranking
├── crawler.py            # Async Playwright browser engine, retries, bounded crawl
└── cli.py                # argparse CLI supporting Phase 1 and Phase 2 (--crawl)
tests/
├── test_domain.py             # Domain validation, normalization, and rejection tests
├── test_schemas.py            # Schema validation, contract enforcement, and CLI run tests
├── test_content_extractor.py  # Title, meta, and clean-text extraction tests
├── test_discovery.py          # robots.txt, sitemap, link filtering, categorization, ranking tests
└── test_crawler.py            # Mocked crawler integration and failure-isolation tests
```

## Installation & Playwright Setup

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run playwright install chromium
```

## Environment Configuration

Copy `.env.example` to `.env` if you want to customize runtime settings (no API keys required in Phases 1–2):

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | unset | Future Gemini API key (unused in Phases 1–2) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Future Gemini model name |
| `TAVILY_API_KEY` | unset | Future Tavily API key (unused in Phases 1–2) |
| `ENABLE_TAVILY` | `false` | Legacy alias for `ENABLE_TAVILY_FALLBACK` |
| `ENABLE_TAVILY_FALLBACK` | unset (uses `ENABLE_TAVILY`) | Enable conditional Tavily search fallback |
| `TAVILY_MAX_SEARCHES` | `3` | Max Tavily search queries per domain |
| `TAVILY_MAX_RESULTS` | `4` | Max Tavily results per query |
| `TAVILY_TIMEOUT_S` | `20` | Timeout in seconds for Tavily requests |
| `ENABLE_LANGGRAPH` | `false` | Enable LangGraph `StateGraph` orchestration (falls back deterministically on error) |
| `ENABLE_LANGSMITH` | unset (uses `LANGSMITH_TRACING`) | Enable LangSmith tracing |
| `LANGSMITH_TRACING` | `false` | Standard LangSmith tracing flag |
| `LANGSMITH_API_KEY` | unset | LangSmith API key (optional) |
| `LANGSMITH_PROJECT` | `autonomous-lead-enrichment-agent` | LangSmith project name |
| `LANGSMITH_ENDPOINT` | `https://api.smith.langchain.com` | LangSmith API endpoint |
| `MAX_PAGES` | `10` | Maximum pages crawled per domain |
| `MAX_CRAWL_DEPTH` | `2` | Maximum discovery link depth from homepage |
| `MAX_RETRIES` | `2` | Bounded retries for transient failures (timeouts, 429, 5xx) |
| `MAX_CONCURRENT_PAGES` | `2` | Per-domain concurrent browser page limit |
| `NAVIGATION_TIMEOUT_MS` | `30000` | Playwright navigation timeout in milliseconds |
| `HTTP_TIMEOUT_S` | `15` | Timeout in seconds for HTTPX robots/sitemap/fallback requests |
| `MAX_RETRY_AFTER_S` | `10` | Maximum sleep cap in seconds for `Retry-After` / backoff |
| `GEMINI_TIMEOUT_S` | `60` | Timeout in seconds for Gemini API requests |
| `USER_AGENT` | `Mozilla/5.0 (compatible; LeadEnrichmentBot/0.2; ...)` | HTTP and browser User-Agent string |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |
| `OUTPUT_DIR` | `outputs` | Default directory for generated JSON artifacts |

## Usage

### Phase 1 (Domain Validation Only)
```bash
uv run python -m lead_enrichment.cli --domains postman.com supabase.com vapi.ai --output outputs/initial_output.json
```

### Phase 2 (Discovery & Browser Crawling)
```bash
uv run python -m lead_enrichment.cli --domains postman.com supabase.com vapi.ai --crawl --crawl-output outputs/crawl_results.json
```

### Phase 3 (Single-Domain Enrichment with Gemini)
Requires `GEMINI_API_KEY` (and optional `GEMINI_MODEL`, `GEMINI_TIMEOUT_S`) in `.env`.
```bash
uv run python -m lead_enrichment.cli --domains postman.com --enrich --enrich-output outputs/postman_enriched.json
```

### Phase 4 (Full Three-Domain Resilient Enrichment Workflow)
```bash
uv run python -m lead_enrichment.cli --domains postman.com supabase.com vapi.ai --enrich --enrich-output outputs/enrichment_results.json
```

### Phase 5 (Unified Workflow with Optional LangGraph, LangSmith & Tavily)
```bash
uv run python -m lead_enrichment.cli --domains postman.com supabase.com vapi.ai --enrich --enrich-output outputs/enrichment_results_phase5.json
```

## Output Structure (`outputs/crawl_results.json`)

- `schema_version`: Output schema version (`"1.0.0"`)
- `generated_at`: UTC timestamp
- `metrics`: `total_domains_processed`, `total_pages_discovered`, `total_pages_attempted`, `successful_pages`, `failed_pages`, `total_duration_seconds`
- `results`: List of Phase 1-compatible `CrawlResult` objects, each containing `domain`, `status`, `pages` (`CrawledPage` without raw HTML), `pages_discovered`, `pages_succeeded`, `pages_failed`, `warnings`, and `errors`.

## Testing & Linting

```bash
uv run pytest
uv run ruff check .
```

All unit and integration tests mock browser and network calls and do not depend on live websites.

## Known Limitations
- No CAPTCHA, login, or anti-bot circumvention is implemented; sites blocking automated headless browsers are recorded honestly with their HTTP status or error message.
- Heuristic URL/anchor categorization may classify unconventional marketing slugs as `other`.
- LLM extraction, email candidate parsing, Tavily search, and LangGraph orchestration are deferred to later phases.
