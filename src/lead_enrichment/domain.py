"""Offline domain parsing, normalization, and validation utilities."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

from lead_enrichment.schemas import RejectedDomain

_ALLOWED_SCHEMES = {"http", "https"}
_SCHEME_PREFIX_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_CONTROL_OR_SPACE_RE = re.compile(r"[\s\x00-\x1f\x7f]")


@dataclass(frozen=True)
class NormalizedDomain:
    """Validated, normalized domain and its canonical HTTPS base URL."""

    input_domain: str
    canonical_domain: str
    canonical_url: str


@dataclass(frozen=True)
class DomainValidationResult:
    """Result of validating a batch of candidate company domains."""

    accepted: list[NormalizedDomain]
    rejected: list[RejectedDomain]


def _parse_candidate_url(raw: str) -> tuple[str, str]:
    """Parse a bare domain or HTTP/HTTPS root URL and return (hostname, original)."""
    candidate = raw.strip()
    if not candidate:
        raise ValueError("Domain input must not be empty.")
    if _CONTROL_OR_SPACE_RE.search(candidate):
        raise ValueError("Domain must not contain whitespace or control characters.")

    if "://" in candidate:
        parsed = urlsplit(candidate)
        if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
            raise ValueError(
                f"Unsupported URL scheme '{parsed.scheme}'. Only HTTP and HTTPS are allowed."
            )
    else:
        if _SCHEME_PREFIX_RE.match(candidate) and not _looks_like_host_port(candidate):
            scheme = candidate.split(":", 1)[0]
            raise ValueError(f"Unsupported URL scheme '{scheme}'. Only HTTP and HTTPS are allowed.")
        parsed = urlsplit(f"https://{candidate}")

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("URLs containing credentials are not allowed.")

    if "[" in parsed.netloc or "]" in parsed.netloc:
        raise ValueError("IP address literals are not allowed.")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Malformed port in URL.") from exc
    if port is not None:
        raise ValueError("URLs with explicit ports are not allowed.")

    if parsed.path not in ("", "/"):
        raise ValueError(f"URL must not contain a path (got '{parsed.path}').")
    if parsed.query or candidate.endswith("?"):
        raise ValueError("URL must not contain query parameters.")
    if parsed.fragment or candidate.endswith("#"):
        raise ValueError("URL must not contain a fragment.")

    if not parsed.hostname:
        raise ValueError("Missing hostname.")

    return parsed.hostname, raw


def _looks_like_host_port(candidate: str) -> bool:
    """Return True if candidate matches ``host:digits`` rather than ``scheme:...``."""
    host_part, _, rest = candidate.partition(":")
    if not host_part or not rest:
        return False
    port_part = rest.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    return port_part.isdigit()


def _validate_and_normalize_hostname(hostname: str) -> str:
    """Normalize hostname casing, trailing dot, and leading ``www.``, then validate."""
    lowered = hostname.lower()

    if ".." in lowered:
        raise ValueError("Domain must not contain consecutive dots.")

    stripped = lowered.rstrip(".")
    if not stripped:
        raise ValueError("Domain must not be empty.")

    if stripped == "localhost" or stripped.endswith(".localhost"):
        raise ValueError("localhost is not allowed.")

    try:
        ip_obj = ipaddress.ip_address(stripped)
    except ValueError:
        ip_obj = None
    if ip_obj is not None:
        if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local:
            raise ValueError("Private or local IP addresses are not allowed.")
        raise ValueError("IP address literals are not allowed.")

    if stripped.startswith("www."):
        stripped = stripped.removeprefix("www.")

    if "." not in stripped:
        raise ValueError("Domain must include a valid top-level domain (e.g. example.com).")

    try:
        ascii_host = stripped.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise ValueError(f"Invalid IDNA hostname encoding: {exc}") from exc

    if len(ascii_host) > 253:
        raise ValueError("Domain exceeds maximum length of 253 characters.")

    labels = ascii_host.split(".")
    for label in labels:
        if not _LABEL_RE.match(label):
            raise ValueError(f"Malformed hostname label '{label}'.")

    tld = labels[-1]
    if len(tld) < 2 or tld.isdigit():
        raise ValueError(f"Invalid top-level domain '{tld}'.")

    return ascii_host


def normalize_domain(raw_input: str) -> NormalizedDomain:
    """Validate and normalize a single company domain or HTTP/HTTPS root URL.

    Raises:
        ValueError: With a human-readable rejection reason if invalid.
    """
    hostname, original = _parse_candidate_url(raw_input)
    canonical = _validate_and_normalize_hostname(hostname)
    return NormalizedDomain(
        input_domain=original,
        canonical_domain=canonical,
        canonical_url=f"https://{canonical}",
    )


def validate_domains(raw_domains: Sequence[str]) -> DomainValidationResult:
    """Validate and deduplicate a sequence of domain inputs without network access."""
    accepted: list[NormalizedDomain] = []
    rejected: list[RejectedDomain] = []
    seen_canonical: set[str] = set()

    for raw in raw_domains:
        try:
            normalized = normalize_domain(raw)
        except ValueError as exc:
            rejected.append(RejectedDomain(input=raw, reason=str(exc)))
            continue

        if normalized.canonical_domain in seen_canonical:
            rejected.append(
                RejectedDomain(
                    input=raw,
                    reason=f"Duplicate domain (matches '{normalized.canonical_domain}').",
                )
            )
            continue

        seen_canonical.add(normalized.canonical_domain)
        accepted.append(normalized)

    return DomainValidationResult(accepted=accepted, rejected=rejected)
