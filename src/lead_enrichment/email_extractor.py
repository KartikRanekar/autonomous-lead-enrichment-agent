"""Deterministic email extraction, validation, deduplication, and categorization."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from lead_enrichment.schemas import ContactPoint, CrawledPage, EmailCandidate, SourceEvidence

logger = logging.getLogger("lead_enrichment.email_extractor")

_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"([A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24})"
    r"(?![A-Za-z0-9._%+-])"
)

_INVALID_DOMAINS = {
    "example.com",
    "example.org",
    "example.net",
    "domain.com",
    "yourdomain.com",
    "company.com",
    "email.com",
    "test.com",
    "localhost",
    "sentry.io",
    "wixpress.com",
}

_INVALID_LOCAL_PARTS = {
    "example",
    "test",
    "user",
    "name",
    "yourname",
    "you",
    "email",
    "someone",
    "placeholder",
    "noreply",
    "no-reply",
    "donotreply",
    "do-not-reply",
}

_ASSET_TLDS = {"png", "jpg", "jpeg", "gif", "svg", "webp", "css", "js", "ico", "woff", "woff2"}

_EMAIL_CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("sales", ("sales", "enterprise", "business", "bizdev", "partnerships", "partner", "demo")),
    ("support", ("support", "help", "helpdesk", "care", "customer", "customers", "success")),
    ("press", ("press", "media", "pr", "news", "communications", "comms")),
    ("security", ("security", "vuln", "abuse", "trust", "bugbounty")),
    ("legal", ("legal", "privacy", "dpo", "gdpr", "compliance", "terms")),
    ("careers", ("careers", "jobs", "recruiting", "talent", "hr")),
    ("general", ("info", "hello", "hi", "contact", "team", "office", "general", "inquiries")),
]


def _normalize_email(raw: str) -> str:
    return raw.strip().strip(".,;:!?()[]{}<>\"'").lower()


def is_valid_public_email(email: str) -> bool:
    """Validate email syntax and reject obvious placeholders or asset-like matches."""
    normalized = _normalize_email(email)
    if "@" not in normalized or normalized.count("@") != 1:
        return False

    local, domain = normalized.split("@", 1)
    if not local or not domain or len(normalized) > 254:
        return False
    if local.startswith(".") or local.endswith(".") or ".." in local:
        return False
    if domain.startswith(".") or domain.endswith(".") or ".." in domain:
        return False
    if local in _INVALID_LOCAL_PARTS:
        return False
    if domain in _INVALID_DOMAINS or any(domain.endswith(f".{d}") for d in _INVALID_DOMAINS):
        return False

    tld = domain.rsplit(".", 1)[-1]
    if len(tld) < 2 or not tld.isalpha() or tld in _ASSET_TLDS:
        return False

    return True


def categorize_email(email: str, evidence: str = "") -> str:
    """Deterministically categorize a public email address."""
    local = email.split("@", 1)[0].lower()
    hint = f"{local} {evidence.lower()}"

    for category, keywords in _EMAIL_CATEGORY_RULES:
        if any(
            local == kw or local.startswith(f"{kw}.") or local.startswith(f"{kw}-")
            for kw in keywords
        ):
            return category
    for category, keywords in _EMAIL_CATEGORY_RULES:
        if any(re.search(rf"\b{re.escape(kw)}\b", hint) for kw in keywords):
            return category
    return "other"


def _excerpt_around(text: str, start: int, end: int, window: int = 80) -> str:
    lo = max(0, start - window)
    hi = min(len(text), end + window)
    return " ".join(text[lo:hi].split())


def extract_email_candidates(pages: Sequence[CrawledPage]) -> list[EmailCandidate]:
    """Deterministically extract and deduplicate valid public emails from crawled pages."""
    candidates: list[EmailCandidate] = []
    seen_emails: set[str] = set()

    for page in pages:
        source_url = page.final_url or page.requested_url

        # 1. Preserved mailto: links (highest precision)
        for link in page.preserved_links:
            if link.link_type != "mailto":
                continue
            raw_email = link.url.removeprefix("mailto:").split("?", 1)[0]
            email = _normalize_email(raw_email)
            if not is_valid_public_email(email) or email in seen_emails:
                continue
            seen_emails.add(email)
            evidence = f"mailto link: {link.text or link.url}"
            candidates.append(
                EmailCandidate(email=email, source_url=source_url, evidence=evidence)
            )

        # 2. Clean text & title metadata
        for field_name, content in (("title", page.title), ("text", page.clean_text)):
            if not content:
                continue
            for match in _EMAIL_RE.finditer(content):
                email = _normalize_email(match.group(1))
                if not is_valid_public_email(email) or email in seen_emails:
                    continue
                seen_emails.add(email)
                snippet = _excerpt_around(content, match.start(1), match.end(1))
                evidence = snippet if field_name == "text" else f"Page title: {snippet}"
                candidates.append(
                    EmailCandidate(email=email, source_url=source_url, evidence=evidence)
                )

    logger.info("Deterministically extracted %d unique public email(s).", len(candidates))
    return candidates


def build_contact_points(candidates: Sequence[EmailCandidate]) -> list[ContactPoint]:
    """Convert deterministic EmailCandidates into schema-validated ContactPoints."""
    return [
        ContactPoint(
            email=item.email,
            category=categorize_email(item.email, evidence=item.evidence),
            evidence=[
                SourceEvidence(
                    source_url=item.source_url,
                    excerpt=item.evidence,
                    source_type="official_website",
                )
            ],
        )
        for item in candidates
    ]
