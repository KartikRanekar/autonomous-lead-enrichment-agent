"""Optional LangSmith tracing helpers with graceful degradation on errors."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from lead_enrichment.config import Settings

logger = logging.getLogger("lead_enrichment.tracing")


@dataclass
class TracingState:
    """Tracks whether LangSmith tracing is active for the current run."""

    enabled: bool = False
    disabled_reason: str | None = None
    errors: list[str] = field(default_factory=list)
    client: Any | None = None

    def disable(self, reason: str) -> None:
        if self.enabled:
            logger.warning("Disabling LangSmith tracing for this run: %s", reason)
        self.enabled = False
        self.disabled_reason = reason
        if reason not in self.errors:
            self.errors.append(reason)


def configure_langsmith(
    settings: Settings,
    *,
    client: Any | None = None,
) -> TracingState:
    """Configure LangSmith tracing from settings without crashing on bad credentials."""
    state = TracingState()
    if not settings.is_langsmith_enabled:
        return state

    if client is not None:
        state.enabled = True
        state.client = client
        return state

    if settings.langsmith_api_key is None:
        state.disable("LANGSMITH_API_KEY is not configured.")
        return state

    api_key = settings.langsmith_api_key.get_secret_value().strip()
    if not api_key or api_key.startswith("your_"):
        state.disable("LANGSMITH_API_KEY is missing or still set to a placeholder.")
        return state

    endpoint = settings.langsmith_endpoint or "https://api.smith.langchain.com"
    try:
        from langsmith import Client as LangSmithClient

        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
        os.environ["LANGSMITH_API_KEY"] = api_key
        os.environ["LANGSMITH_ENDPOINT"] = endpoint

        state.client = LangSmithClient(api_url=endpoint, api_key=api_key)
        state.enabled = True
        logger.info(
            "LangSmith tracing enabled (project=%s, endpoint=%s).",
            settings.langsmith_project,
            endpoint,
        )
    except Exception as exc:
        state.disable(f"LangSmith initialization failed ({exc.__class__.__name__}): {exc}")

    return state


def _read_usage_int(usage: Any, field_name: str) -> int | None:
    if isinstance(usage, dict):
        val = usage.get(field_name)
    else:
        val = getattr(usage, field_name, None)
    if isinstance(val, bool):
        return None
    if isinstance(val, int) and val >= 0:
        return val
    return None


def normalize_gemini_usage(usage_metadata: Any) -> dict[str, Any] | None:
    """Normalize ``google-genai`` usage metadata into LangSmith ``usage_metadata`` format.

    Returns ``None`` if no integer token fields are present (never estimates or invents counts).
    """
    if usage_metadata is None:
        return None

    prompt_tokens = _read_usage_int(usage_metadata, "prompt_token_count")
    candidate_tokens = _read_usage_int(usage_metadata, "candidates_token_count")
    thoughts_tokens = _read_usage_int(usage_metadata, "thoughts_token_count")
    tool_use_tokens = _read_usage_int(usage_metadata, "tool_use_prompt_token_count")
    total_tokens = _read_usage_int(usage_metadata, "total_token_count")

    if (
        prompt_tokens is None
        and candidate_tokens is None
        and thoughts_tokens is None
        and tool_use_tokens is None
        and total_tokens is None
    ):
        return None

    normalized: dict[str, Any] = {}

    if prompt_tokens is not None or tool_use_tokens is not None:
        normalized["input_tokens"] = (prompt_tokens or 0) + (tool_use_tokens or 0)
    if candidate_tokens is not None or thoughts_tokens is not None:
        normalized["output_tokens"] = (candidate_tokens or 0) + (thoughts_tokens or 0)
    if total_tokens is not None:
        normalized["total_tokens"] = total_tokens

    if tool_use_tokens is not None:
        normalized["input_token_details"] = {"tool_use_prompt": tool_use_tokens}
    if thoughts_tokens is not None:
        normalized["output_token_details"] = {"reasoning": thoughts_tokens}

    return normalized


def _sanitize_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    if not payload:
        return {}
    redacted_keys = {"api_key", "key", "token", "secret", "password", "authorization"}
    cleaned: dict[str, Any] = {}
    for k, v in payload.items():
        if any(bad in k.lower() for bad in redacted_keys):
            continue
        cleaned[k] = v
    return cleaned


@contextmanager
def trace_span(
    tracing: TracingState | None,
    name: str,
    *,
    run_type: str = "chain",
    inputs: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Emit a LangSmith span if active; gracefully disables tracing on auth/network errors."""
    outputs_holder: dict[str, Any] = {}
    if tracing is None or not tracing.enabled:
        yield outputs_holder
        return

    entered = False
    try:
        from langsmith import trace

        cm = trace(
            name=name,
            run_type=run_type,  # type: ignore[arg-type]
            inputs=_sanitize_payload(inputs),
            metadata=_sanitize_payload(metadata),
            client=tracing.client,
        )
        run_tree = cm.__enter__()
        entered = True
    except Exception as exc:
        msg = f"LangSmith span '{name}' failed ({exc.__class__.__name__}): {exc}"
        lowered = msg.lower()
        if any(tok in lowered for tok in ("401", "403", "unauthorized", "forbidden", "invalid")):
            tracing.disable(msg)
        else:
            if msg not in tracing.errors:
                tracing.errors.append(msg)
            logger.warning("%s", msg)
        yield outputs_holder
        return

    body_exc: BaseException | None = None
    try:
        yield outputs_holder
    except BaseException as exc:
        body_exc = exc
        raise
    finally:
        if entered:
            try:
                usage_meta = outputs_holder.pop("_usage_metadata", None)
                meta_update = outputs_holder.pop("_metadata_update", None)
                set_kwargs: dict[str, Any] = {}
                if outputs_holder:
                    set_kwargs["outputs"] = _sanitize_payload(outputs_holder)
                if isinstance(usage_meta, dict) and usage_meta:
                    set_kwargs["usage_metadata"] = usage_meta
                if isinstance(meta_update, dict) and meta_update:
                    set_kwargs["metadata"] = _sanitize_payload(meta_update)
                if set_kwargs:
                    run_tree.set(**set_kwargs)
                cm.__exit__(
                    type(body_exc) if body_exc else None,
                    body_exc,
                    body_exc.__traceback__ if body_exc else None,
                )
            except Exception as exc:
                msg = f"LangSmith span '{name}' close failed ({exc.__class__.__name__}): {exc}"
                if msg not in tracing.errors:
                    tracing.errors.append(msg)
                logger.warning("%s", msg)
