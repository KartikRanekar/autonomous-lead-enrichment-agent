# Autonomous Lead Enrichment Agent

An evidence-backed company research pipeline that accepts company domains, discovers and crawls relevant webpages, extracts structured business information with Gemini, validates claims against retrieved sources, and writes JSON results.

The project is designed as a reliable, bounded enrichment workflow rather than an unrestricted autonomous scraper. Official company pages are the primary source. Tavily is used only as a conditional fallback for information that remains missing.

## What it extracts

For each company, the pipeline produces:

- **Company overview:** a concise two-sentence description.
- **Target audience / ICP:** approximately 3–6 distinct audience segments, supported by evidence.
- **Contact points:** public email addresses found on retrieved pages or preserved `mailto:` links.
- **Leadership / team:** names and roles for relevant senior leaders, with exact LinkedIn profile URLs when they can be verified. Unverified URLs are left `null` rather than guessed.
- **Data confidence score:** a deterministic score from `0.0` to `1.0`, calculated from evidence quality, completeness, and crawl/validation reliability. It is a heuristic score, not a statistically calibrated probability.

Each extracted claim includes source evidence and retrieval timestamps where available.

## Key capabilities

- Domain normalization, validation, deduplication, and safety checks.
- Website discovery through homepage links, `robots.txt`, sitemaps, and relevant internal pages.
- Asynchronous Playwright/Chromium crawling with bounded page counts, depth, concurrency, timeouts, retries, and an HTTPX fallback.
- Content normalization, boilerplate removal, duplicate detection, and consent-only/low-information page filtering.
- Deterministic public-email extraction and categorization.
- Gemini structured extraction with Pydantic validation, bounded retries, evidence grounding, and token usage capture from the Google GenAI SDK.
- Evidence validation for source URLs, excerpts, retrieval timestamps, and LinkedIn links.
- Optional LangGraph orchestration with a deterministic fallback if graph setup or execution fails.
- Optional conditional Tavily search for meaningful information gaps. Search snippets alone are not accepted as evidence.
- Optional LangSmith tracing for workflow and Gemini LLM runs. Gemini token usage is attached to individual LLM runs; LangSmith calculates estimated cost when it can match the model to a pricing entry.
- Per-domain and run-level execution metrics, including crawl statistics, token usage, retries, and durations.
- Interactive CLI mode and backward-compatible command-line domain input.

## Architecture

The enrichment flow is:

```text
Domain input
    ↓
Domain validation and normalization
    ↓
Website discovery and crawling
    ↓
Content processing and filtering
    ↓
Deterministic email extraction
    ↓
Gemini structured extraction
    ↓
Evidence and LinkedIn validation
    ↓
Conditional Tavily fallback (only for meaningful gaps)
    ↓
Merge, confidence scoring, and metrics
    ↓
JSON output
```

LangGraph can orchestrate the workflow when enabled. If LangGraph cannot initialize or execute, the pipeline falls back to the deterministic runner and preserves completed domain results. LangSmith tracing is optional and must not prevent enrichment from completing. Tavily is also optional and is called only when the configured gap assessment identifies missing information.

### Main modules

```text
src/lead_enrichment/
├── config.py                 # Environment-based settings and feature flags
├── domain.py                 # Domain validation, normalization, and deduplication
├── schemas.py                # Pydantic data contracts and output models
├── logging_config.py         # Console/file logging; console logs use stderr
├── discovery.py              # robots.txt, sitemap, and internal-link discovery
├── content_extractor.py      # HTML title and clean-text extraction
├── crawler.py                # Playwright crawler, retries, and HTTPX fallback
├── content_processor.py      # Normalization, filtering, and deduplication
├── email_extractor.py        # Deterministic email extraction and categorization
├── prompts.py                # Structured extraction prompts and grounding rules
├── llm_extractor.py          # Gemini extraction, retries, and token accounting
├── evidence_validator.py     # Claim, source, excerpt, and LinkedIn validation
├── tavily_fallback.py        # Conditional external search fallback
├── tracing.py                # Optional LangSmith tracing and usage metadata
├── confidence.py              # Weighted deterministic confidence scoring
├── pipeline.py                # LangGraph and deterministic orchestration
└── cli.py                     # Interactive and argument-based CLI

tests/                        # Mocked unit and integration tests
outputs/                      # Generated JSON artifacts
logs/                         # Application log file
```

## Requirements

- Python **3.11 or newer** (use the Python version required by `pyproject.toml` if it is more restrictive).
- [`uv`](https://docs.astral.sh/uv/) for dependency and environment management.
- Internet access for crawling company websites and calling configured APIs.
- A Gemini API key for full LLM enrichment.
- Chromium installed through Playwright for browser crawling.

## Local setup

Run the following from the repository root.

### 1. Install dependencies

```bash
uv sync
uv run playwright install chromium
```

On Windows PowerShell, the same commands work in the project directory.

### 2. Create the environment file

Copy the example environment file:

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux**

```bash
cp .env.example .env
```

Open `.env` in your editor and add the credentials you intend to use. Do not paste API keys into source files or commit `.env` to GitHub. The real `.env` file should be ignored by `.gitignore`; commit `.env.example` with placeholder values only.

### 3. Configure API keys and optional services

The full enrichment pipeline requires Gemini. Tavily and LangSmith are optional integrations.

Example `.env` configuration:

```dotenv
# Required for LLM enrichment
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=your_configured_gemini_model

# LangGraph orchestration
ENABLE_LANGGRAPH=true

# Optional Tavily fallback
ENABLE_TAVILY_FALLBACK=true
TAVILY_API_KEY=your_tavily_api_key
TAVILY_MAX_SEARCHES=3
TAVILY_MAX_RESULTS=4
TAVILY_TIMEOUT_S=20

# Optional LangSmith tracing
ENABLE_LANGSMITH=true
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com.
LANGSMITH_AGENT_ID=your_project_id
LANGSMITH_AGENT_ENVIRONMENT=development

# Optional runtime settings
LOG_LEVEL=INFO
OUTPUT_DIR=outputs
```

Replace the placeholders with your own credentials and the Gemini model identifier available to your account. Do not commit the populated `.env` file.

#### Environment variable reference

| Variable | Required? | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | Yes for enrichment | Authenticates Gemini requests. |
| `GEMINI_MODEL` | Yes for enrichment configuration | Gemini model identifier used for extraction and LangSmith model attribution. |
| `GEMINI_TIMEOUT_S` | Optional | Gemini request timeout. |
| `ENABLE_LANGGRAPH` | Optional | Enables LangGraph orchestration. The deterministic fallback remains available. |
| `ENABLE_TAVILY_FALLBACK` | Optional | Enables conditional Tavily searches when material information gaps are detected. |
| `ENABLE_TAVILY` | Legacy alias | Retained for compatibility where supported by the configuration. Prefer `ENABLE_TAVILY_FALLBACK`. |
| `TAVILY_API_KEY` | Only when Tavily is enabled | Authenticates Tavily search requests. |
| `TAVILY_MAX_SEARCHES` | Optional | Maximum Tavily queries per domain. |
| `TAVILY_MAX_RESULTS` | Optional | Maximum results per Tavily query. |
| `TAVILY_TIMEOUT_S` | Optional | Tavily request timeout. |
| `ENABLE_LANGSMITH` | Optional | Enables project-level LangSmith tracing. |
| `LANGSMITH_TRACING` | Optional | Standard LangSmith tracing switch. |
| `LANGSMITH_API_KEY` | Only when LangSmith is enabled | Authenticates LangSmith tracing. |
| `LANGSMITH_PROJECT` | Optional | LangSmith project name for traces. |
| `LANGSMITH_ENDPOINT` | Optional | LangSmith API endpoint; use the endpoint configured for your workspace. |
| `MAX_PAGES` | Optional | Maximum pages attempted per domain. |
| `MAX_CRAWL_DEPTH` | Optional | Maximum discovery depth from the homepage. |
| `MAX_RETRIES` | Optional | Bounded retries for transient failures. |
| `MAX_CONCURRENT_PAGES` | Optional | Maximum concurrent page operations per domain. |
| `NAVIGATION_TIMEOUT_MS` | Optional | Playwright navigation timeout in milliseconds. |
| `HTTP_TIMEOUT_S` | Optional | HTTPX timeout for robots, sitemap, and fallback requests. |
| `MAX_RETRY_AFTER_S` | Optional | Maximum wait applied to retry/backoff handling. |
| `USER_AGENT` | Optional | HTTP/browser User-Agent string. |
| `LOG_LEVEL` | Optional | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL`). |
| `OUTPUT_DIR` | Optional | Default output directory. |

The checked-in `.env.example` is the source of truth for the current defaults. You only need to override settings that differ from your intended run. Optional integrations can be disabled; missing optional credentials should not prevent the core enrichment workflow from running.

## Run the project

### Recommended: interactive mode

The interactive mode displays the project banner and prompts for one or more domains. The following command also saves the assignment-ready JSON to `outputs/test_output.json` and the detailed diagnostic run to `outputs/test_run_diagnostics.json`:

```bash
uv run python -m lead_enrichment.cli --enrich --enrich-output outputs/test_run_diagnostics.json --compact-output outputs/test_output.json
```

When prompted, enter domains separated by commas or spaces, for example:

```text
postman.com, supabase.com, vapi.ai
```

The final JSON is printed in the terminal. The compact, assignment-ready result is saved to `outputs/test_output.json`; detailed crawl and execution diagnostics are saved separately to `outputs/test_run_diagnostics.json`.

### Non-interactive mode

To pass domains directly, retain the existing `--domains` interface:

```bash
uv run python -m lead_enrichment.cli --domains postman.com supabase.com vapi.ai --enrich --enrich-output outputs/enrichment_results.json --compact-output outputs/test_output.json
```

### Crawl-only mode

To run website discovery and crawling without LLM enrichment:

```bash
uv run python -m lead_enrichment.cli --domains postman.com supabase.com vapi.ai --crawl --crawl-output outputs/crawl_results.json
```

### Single-domain enrichment

```bash
uv run python -m lead_enrichment.cli --domains postman.com --enrich --enrich-output outputs/postman_enriched.json
```

## Output files

The CLI supports detailed run output and compact assignment-ready output.

| File | Contents |
|---|---|
| `outputs/test_output.json` | Compact final JSON containing the required company fields and supporting evidence. This is the recommended file to share for the assignment. |
| `outputs/test_run_diagnostics.json` | Detailed run data, including crawl summaries, execution metrics, token usage, confidence breakdowns, and diagnostic information. |
| `outputs/crawl_results.json` | Crawl-only output when `--crawl` is used. |

The compact JSON includes a schema version, generation timestamp, execution summary, and a `companies` array. Each company record contains its domain, status, confidence score, two-sentence overview and evidence, ICP segments, public contact points, leadership records, and material warnings.

The detailed diagnostics retain operational information that is intentionally omitted from the compact assignment output. Do not edit the generated JSON manually when evaluating pipeline output.

## Token usage, cost, and tracing

Gemini token counts are read from the Google GenAI SDK's returned usage metadata; they are not estimated from prompt or response character lengths. Each actual Gemini invocation is represented as an LLM child run in LangSmith, with provider/model identity and normalized usage metadata. Retry attempts are tracked as separate calls when they actually invoke the model.

LangSmith can calculate an **estimated model cost** when its pricing catalog recognizes the configured model. If token counts are present but cost is missing, check the exact `GEMINI_MODEL` / resolved model name and the model's pricing entry in LangSmith. A calculated LangSmith cost is an estimate based on model pricing, not a copy of the provider's invoice.

Local token and execution metrics are maintained separately from LangSmith, so a tracing outage should not stop enrichment.

## Confidence score

The confidence score is a deterministic weighted heuristic built from seven dimensions:

| Dimension | Weight |
|---|---:|
| Company overview quality and evidence | 20% |
| ICP relevance, distinctness, and evidence | 20% |
| Public email validity and provenance | 15% |
| Leadership name and role verification | 20% |
| LinkedIn URL verification, where discoverable | 10% |
| Evidence source quality | 10% |
| Crawl and validation reliability | 5% |

The diagnostic output includes the component breakdown used to calculate the score. A score of `1.0` is possible when all applicable dimensions achieve full marks; the scorer does not force every company below `1.0`. Scores should be interpreted as relative, rule-based quality indicators rather than calibrated probabilities.

## Tests and linting

Run the test suite and style checks:

```bash
uv run pytest
uv run ruff check .
```

The automated tests mock network and API interactions where appropriate. They verify domain validation, crawling behavior, extraction contracts, evidence validation, retries and fallback paths, LangGraph orchestration, LangSmith resilience and usage mapping, confidence scoring, and interactive/non-interactive CLI behavior. Passing mocked tests does not replace a live end-to-end run with valid API credentials.

## Operational notes and limitations

- The crawler does not bypass CAPTCHA, authentication, or anti-bot protections. Blocked or inaccessible pages are recorded rather than circumvented.
- Website structures and page categories vary; relevant content can be missed when a site uses unusual navigation or rendering patterns.
- Leadership and LinkedIn information may not be published on official pages. External search is conditional, and unavailable profile URLs remain `null` rather than being guessed.
- Public email addresses are only returned when supported by retrieved evidence. A company may not publish a general-purpose contact email.
- Confidence scores are heuristic and are not calibrated probabilities.
- LangSmith token tracking is independent of pricing availability. Cost remains unavailable when the configured model has no matching pricing entry.
- Frontend/dashboard development, database or CRM persistence, vector databases, embeddings, and additional multi-agent architectures are outside the current project scope.

## Security

- Keep `.env` out of version control.
- Commit `.env.example` with placeholders only.
- Never place API keys in source code, prompts, screenshots, Loom recordings, or generated JSON.
- Review terminal recordings and logs for accidental credential exposure before publishing them.
