"""HTML-to-clean-text extraction using Trafilatura with BeautifulSoup fallback."""

from __future__ import annotations

import re
from urllib.parse import urljoin, urlsplit, urlunsplit

import trafilatura
from bs4 import BeautifulSoup

from lead_enrichment.schemas import PreservedLink, PreservedLinkType

_BOILERPLATE_TAGS = (
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "nav",
    "footer",
    "aside",
    "form",
)
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Normalize horizontal whitespace and collapse excessive blank lines."""
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    collapsed = "\n".join(line for line in lines if line)
    return _MULTI_NEWLINE_RE.sub("\n\n", collapsed).strip()


def extract_title(html: str) -> str:
    """Extract the page title from ``<title>``, falling back to the first ``<h1>``."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    if soup.title and soup.title.string:
        title = normalize_text(soup.title.string)
        if title:
            return title
    h1 = soup.find("h1")
    if h1 is not None:
        return normalize_text(h1.get_text(" ", strip=True))
    return ""


def extract_meta_description(html: str) -> str:
    """Extract the meta description content if present."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    tag = soup.find("meta", attrs={"name": re.compile(r"^description$", re.IGNORECASE)})
    if tag and tag.get("content"):
        return normalize_text(str(tag["content"]))
    return ""


def _extract_with_beautifulsoup(html: str) -> str:
    """Fallback clean-text extractor that strips boilerplate tags and keeps readable blocks."""
    soup = BeautifulSoup(html, "html.parser")
    for tag_name in _BOILERPLATE_TAGS:
        for element in soup.find_all(tag_name):
            element.decompose()

    container = soup.find("main") or soup.find("article") or soup.body or soup
    raw_text = container.get_text(separator="\n", strip=True)
    return normalize_text(raw_text)


def extract_clean_text(html: str, url: str | None = None) -> str:
    """Extract clean, LLM-ready text from HTML using Trafilatura with BeautifulSoup fallback."""
    if not html or not html.strip():
        return ""

    extracted: str | None = None
    try:
        extracted = trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            include_tables=True,
            favor_recall=True,
            deduplicate=True,
        )
    except Exception:
        extracted = None

    if extracted:
        normalized = normalize_text(extracted)
        if len(normalized) >= 40:
            return normalized

    return _extract_with_beautifulsoup(html)


_CONTACT_LINK_RE = re.compile(
    r"(?:^|/)(?:contact|contact-us|sales|support|press|media|team|leadership|about)(?:/|$)",
    re.IGNORECASE,
)


def _classify_preserved_link(
    href: str,
    base_url: str | None,
) -> tuple[str, PreservedLinkType] | None:
    """Return ``(normalized_url, link_type)`` for relevant links, else ``None``."""
    raw = href.strip()
    if not raw or raw.startswith(("#", "javascript:", "data:", "tel:")):
        return None

    if raw.lower().startswith("mailto:"):
        address_part = raw[7:].split("?", 1)[0].strip()
        if not address_part or "@" not in address_part:
            return None
        return f"mailto:{address_part.lower()}", "mailto"

    resolved = urljoin(base_url, raw) if base_url else raw
    try:
        parsed = urlsplit(resolved)
    except ValueError:
        return None

    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return None

    host = parsed.hostname.lower().removeprefix("www.")
    path = parsed.path or "/"
    clean_url = urlunsplit((parsed.scheme.lower(), parsed.hostname.lower(), path, "", ""))

    if host == "linkedin.com" or host.endswith(".linkedin.com"):
        if "/in/" in path.lower() or "/pub/" in path.lower():
            return clean_url.rstrip("/"), "linkedin_profile"
        if "/company/" in path.lower():
            return clean_url.rstrip("/"), "linkedin_company"
        return None

    if _CONTACT_LINK_RE.search(path):
        return clean_url, "contact"

    return None


def extract_preserved_links(html: str, base_url: str | None = None) -> list[PreservedLink]:
    """Extract LinkedIn, ``mailto:``, and relevant contact/leadership links from HTML."""
    if not html:
        return []

    soup = BeautifulSoup(html, "html.parser")
    preserved: list[PreservedLink] = []
    seen: set[tuple[str, PreservedLinkType]] = set()

    for anchor in soup.find_all("a", href=True):
        classified = _classify_preserved_link(str(anchor["href"]), base_url=base_url)
        if classified is None:
            continue
        url, link_type = classified
        key = (url, link_type)
        if key in seen:
            continue
        seen.add(key)
        text = normalize_text(anchor.get_text(" ", strip=True))[:120]
        preserved.append(PreservedLink(url=url, text=text, link_type=link_type))

    return preserved


def extract_page_content(html: str, url: str | None = None) -> tuple[str, str]:
    """Return ``(title, clean_text)`` extracted from raw HTML without keeping HTML."""
    return extract_title(html), extract_clean_text(html, url=url)
