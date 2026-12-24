"""Google Gemini structured extraction client with transient and validation retries."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import ValidationError

from lead_enrichment.config import Settings
from lead_enrichment.email_extractor import build_contact_points
from lead_enrichment.evidence_validator import validate_and_enrich_evidence
from lead_enrichment.prompts import SYSTEM_INSTRUCTION, build_extraction_prompt
from lead_enrichment.schemas import CrawledPage, ExtractionInput, LLMExtraction
from lead_enrichment.tracing import TracingState, normalize_gemini_usage, trace_span

logger = logging.getLogger("lead_enrichment.llm_extractor")

_RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}
_MAX_VALIDATION_CORRECTION_ATTEMPTS = 1


@dataclass
class GeminiExtractionResult:
    """Outcome of a single domain extraction call with observability metadata."""

    extraction: LLMExtraction | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    llm_calls: int = 0
    validation_retried: bool = False
    validation_retry_count: int = 0
    evidence_accepted: int = 0
    evidence_rejected: int = 0


def _strip_additional_properties(node: Any) -> Any:
    """Recursively strip ``additionalProperties`` for Gemini response_schema compatibility."""
    if isinstance(node, dict):
        return {
            key: _strip_additional_properties(value)
            for key, value in node.items()
            if key != "additionalProperties"
        }
    if isinstance(node, list):
        return [_strip_additional_properties(item) for item in node]
    return node


def _gemini_response_schema() -> dict[str, Any]:
    """Build a Gemini-compatible JSON schema from ``LLMExtraction``."""
    return _strip_additional_properties(LLMExtraction.model_json_schema())


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    if isinstance(exc, genai_errors.ServerError):
        return True
    if isinstance(exc, genai_errors.APIError):
        status = getattr(exc, "code", None)
        return status in _RETRYABLE_HTTP_CODES
    return False


def _accumulate_usage(result: GeminiExtractionResult, response: Any) -> None:
    usage = getattr(response, "usage_metadata", None)
    normalized = normalize_gemini_usage(usage)
    if normalized is None:
        return
    input_tokens = normalized.get("input_tokens")
    output_tokens = normalized.get("output_tokens")
    total_tokens = normalized.get("total_tokens")

    if isinstance(input_tokens, int):
        result.input_tokens = (result.input_tokens or 0) + input_tokens
    if isinstance(output_tokens, int):
        result.output_tokens = (result.output_tokens or 0) + output_tokens
    if isinstance(total_tokens, int):
        result.total_tokens = (result.total_tokens or 0) + total_tokens


class GeminiExtractor:
    """Calls Gemini with structured Pydantic output, transient retries, and validation recovery."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._settings = settings
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self._settings.gemini_api_key is None:
            raise ValueError("GEMINI_API_KEY is not configured.")
        api_key = self._settings.gemini_api_key.get_secret_value().strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise ValueError("GEMINI_API_KEY is missing or still set to a placeholder value.")
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(self._settings.gemini_timeout_s * 1000)),
        )
        return self._client

    def _call_with_transient_retries(
        self,
        client: Any,
        domain: str,
        prompt: str,
        config: types.GenerateContentConfig,
        result: GeminiExtractionResult,
        tracing: TracingState | None = None,
    ) -> tuple[Any | None, str | None]:
        attempts = self._settings.max_retries + 1
        for attempt in range(attempts):
            try:
                result.llm_calls += 1
                with trace_span(
                    tracing,
                    name="gemini_generate_content",
                    run_type="llm",
                    inputs={
                        "domain": domain,
                        "model": self._settings.gemini_model,
                        "attempt": attempt + 1,
                    },
                    metadata={
                        "domain": domain,
                        "ls_provider": "google_genai",
                        "ls_model_name": self._settings.gemini_model,
                        "configured_model": self._settings.gemini_model,
                    },
                ) as span_out:
                    response = client.models.generate_content(
                        model=self._settings.gemini_model,
                        contents=prompt,
                        config=config,
                    )
                    model_version = getattr(response, "model_version", None)
                    if isinstance(model_version, str) and model_version.strip():
                        span_out["model_version"] = model_version.strip()
                        span_out["_metadata_update"] = {
                            "domain": domain,
                            "ls_provider": "google_genai",
                            "ls_model_name": model_version.strip(),
                            "configured_model": self._settings.gemini_model,
                        }
                    normalized_usage = normalize_gemini_usage(
                        getattr(response, "usage_metadata", None)
                    )
                    if normalized_usage is not None:
                        span_out["_usage_metadata"] = normalized_usage
                return response, None
            except Exception as exc:
                if attempt < attempts - 1 and _is_transient_error(exc):
                    delay = min(1.0 * (2**attempt), self._settings.max_retry_after_s)
                    logger.warning(
                        "[%s] Transient Gemini API error (attempt %d/%d): %s. Retrying in %.1fs",
                        domain,
                        attempt + 1,
                        attempts,
                        exc.__class__.__name__,
                        delay,
                    )
                    time.sleep(delay)
                    continue

                err_msg = f"Gemini API error ({exc.__class__.__name__}): {exc}"
                logger.error("[%s] %s", domain, err_msg)
                return None, err_msg

        return None, "Gemini API failed after exhausting retries."

    def extract(
        self,
        extraction_input: ExtractionInput,
        *,
        external_pages: list[CrawledPage] | None = None,
        tracing: TracingState | None = None,
    ) -> GeminiExtractionResult:
        """Run structured extraction for one domain with validation recovery and evidence checks."""
        result = GeminiExtractionResult()
        domain = extraction_input.domain

        if not extraction_input.pages:
            result.errors.append("No usable crawled pages available for LLM extraction.")
            return result

        try:
            client = self._get_client()
        except ValueError as exc:
            logger.error("[%s] Gemini configuration error: %s", domain, exc)
            result.errors.append(str(exc))
            return result

        base_prompt = build_extraction_prompt(extraction_input)
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=_gemini_response_schema(),
            temperature=0.1,
        )

        started = time.perf_counter()
        prompt = base_prompt
        extraction: LLMExtraction | None = None
        last_validation_error: str | None = None

        for val_attempt in range(_MAX_VALIDATION_CORRECTION_ATTEMPTS + 1):
            if val_attempt > 0:
                result.validation_retried = True
                result.validation_retry_count += 1
                logger.warning(
                    "[%s] Retrying Gemini extraction once to recover from validation error: %s",
                    domain,
                    last_validation_error,
                )

            response, api_error = self._call_with_transient_retries(
                client,
                domain,
                prompt,
                config,
                result,
                tracing=tracing,
            )
            if api_error is not None:
                result.errors.append(api_error)
                break

            _accumulate_usage(result, response)
            raw_text = getattr(response, "text", None) or ""
            if not raw_text.strip():
                last_validation_error = "Gemini returned an empty response."
                logger.warning("[%s] %s", domain, last_validation_error)
            else:
                try:
                    extraction = LLMExtraction.model_validate_json(raw_text)
                    last_validation_error = None
                    break
                except ValidationError as exc:
                    error_details = "; ".join(
                        f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
                        for err in exc.errors()[:5]
                    )
                    last_validation_error = (
                        f"Pydantic validation failed ({exc.error_count()} error(s)): "
                        f"{error_details}"
                    )
                    logger.warning("[%s] %s", domain, last_validation_error)

            if val_attempt < _MAX_VALIDATION_CORRECTION_ATTEMPTS:
                prompt = (
                    f"{base_prompt}\n\n"
                    "<validation_correction>\n"
                    "Your previous JSON output failed strict schema validation with:\n"
                    f"{last_validation_error}\n"
                    "Return a corrected JSON object that strictly satisfies the schema. "
                    "Do not invent or fabricate facts; use null or [] for unavailable fields.\n"
                    "</validation_correction>"
                )

        result.duration_seconds = round(time.perf_counter() - started, 3)

        if extraction is None:
            if last_validation_error and last_validation_error not in result.errors:
                result.errors.append(last_validation_error)
            return result

        # Populate contact_points deterministically from Python-extracted emails.
        extraction.contact_points = build_contact_points(extraction_input.email_candidates)

        # Validate all source URLs, excerpts, LinkedIn provenance, and populate retrieved_at.
        extraction, evidence_report = validate_and_enrich_evidence(
            extraction,
            extraction_input.pages,
            external_pages=external_pages or (),
        )
        result.evidence_accepted = evidence_report.retained
        result.evidence_rejected = evidence_report.removed + evidence_report.linkedin_removed
        result.warnings.extend(evidence_report.warnings)

        logger.info(
            "[%s] Gemini extraction succeeded in %.2fs | model=%s | "
            "tokens(in=%s, out=%s, total=%s) | validation_retried=%s | "
            "icp=%d | leadership=%d | contacts=%d | evidence_removed=%d",
            domain,
            result.duration_seconds,
            self._settings.gemini_model,
            result.input_tokens,
            result.output_tokens,
            result.total_tokens,
            result.validation_retried,
            len(extraction.target_audience),
            len(extraction.leadership),
            len(extraction.contact_points),
            evidence_report.removed + evidence_report.linkedin_removed,
        )
        result.extraction = extraction
        return result
