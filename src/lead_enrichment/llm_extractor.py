"""Google Gemini structured extraction client using the official ``google-genai`` SDK."""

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
from lead_enrichment.prompts import SYSTEM_INSTRUCTION, build_extraction_prompt
from lead_enrichment.schemas import ExtractionInput, LLMExtraction

logger = logging.getLogger("lead_enrichment.llm_extractor")

_RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}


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


def _collect_allowed_linkedin_urls(extraction_input: ExtractionInput) -> set[str]:
    """Collect every LinkedIn URL genuinely present in preserved links or source text."""
    allowed: set[str] = set()
    for page in extraction_input.pages:
        for link in page.preserved_links:
            if link.link_type in {"linkedin_profile", "linkedin_company"}:
                allowed.add(link.url.rstrip("/").lower())
    return allowed


def _sanitize_linkedin_urls(
    extraction: LLMExtraction,
    extraction_input: ExtractionInput,
    warnings: list[str],
) -> LLMExtraction:
    """Ensure no guessed or hallucinated LinkedIn URLs survive post-validation."""
    allowed = _collect_allowed_linkedin_urls(extraction_input)
    all_text = "\n".join(page.clean_text.lower() for page in extraction_input.pages)

    for member in extraction.leadership:
        if not member.linkedin_url:
            continue
        candidate = member.linkedin_url.rstrip("/").lower()
        if candidate not in allowed and candidate not in all_text:
            warnings.append(
                f"Removed unverified LinkedIn URL for '{member.name}' "
                "(not present in preserved links or crawled text)."
            )
            member.linkedin_url = None
            member.linkedin_evidence = []
    return extraction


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


class GeminiExtractor:
    """Calls Gemini with structured Pydantic output and bounded retries."""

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

    def extract(self, extraction_input: ExtractionInput) -> GeminiExtractionResult:
        """Run structured extraction for one domain without crashing on API/validation errors."""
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

        prompt = build_extraction_prompt(extraction_input)
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=_gemini_response_schema(),
            temperature=0.1,
        )

        attempts = self._settings.max_retries + 1
        started = time.perf_counter()
        response: Any | None = None

        for attempt in range(attempts):
            try:
                response = client.models.generate_content(
                    model=self._settings.gemini_model,
                    contents=prompt,
                    config=config,
                )
                break
            except Exception as exc:
                if attempt < attempts - 1 and _is_transient_error(exc):
                    delay = 1.0 * (attempt + 1)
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
                result.errors.append(err_msg)
                result.duration_seconds = round(time.perf_counter() - started, 3)
                return result

        result.duration_seconds = round(time.perf_counter() - started, 3)

        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            result.input_tokens = getattr(usage, "prompt_token_count", None)
            result.output_tokens = getattr(usage, "candidates_token_count", None)
            result.total_tokens = getattr(usage, "total_token_count", None)

        raw_text = getattr(response, "text", None) or ""
        if not raw_text.strip():
            msg = "Gemini returned an empty response."
            logger.error("[%s] %s", domain, msg)
            result.errors.append(msg)
            return result

        try:
            extraction = LLMExtraction.model_validate_json(raw_text)
        except ValidationError as exc:
            msg = f"Pydantic validation failed for Gemini response: {exc.error_count()} error(s)."
            logger.error("[%s] %s", domain, msg)
            result.errors.append(msg)
            return result

        extraction = _sanitize_linkedin_urls(extraction, extraction_input, result.warnings)

        # Always populate contact_points deterministically from Python-extracted emails.
        extraction.contact_points = build_contact_points(extraction_input.email_candidates)

        logger.info(
            "[%s] Gemini extraction succeeded in %.2fs | model=%s | "
            "tokens(in=%s, out=%s, total=%s) | icp=%d | leadership=%d | contacts=%d",
            domain,
            result.duration_seconds,
            self._settings.gemini_model,
            result.input_tokens,
            result.output_tokens,
            result.total_tokens,
            len(extraction.target_audience),
            len(extraction.leadership),
            len(extraction.contact_points),
        )
        result.extraction = extraction
        return result
