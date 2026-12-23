"""Website discovery: robots.txt, sitemaps, internal links, categorization, and ranking."""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

from lead_enrichment.schemas import PageCategory

logger = logging.getLogger("lead_enrichment.discovery")

_ALLOWED_SCHEMES = {"http", "https"}

_BINARY_EXTENSIONS = {
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".rar",
    ".7z",
    ".exe",
    ".dmg",
    ".pkg",
    ".msi",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".bmp",
    ".tiff",
    ".mp4",
    ".webm",
    ".mov",
    ".mp3",
    ".wav",
    ".ogg",
    ".css",
    ".js",
    ".mjs",
    ".map",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
    ".xml",
    ".json",
    ".csv",
    ".xlsx",
    ".xls",
    ".docx",
    ".doc",
    ".pptx",
    ".rss",
    ".atom",
}

_EXCLUDED_PATH_RE = re.compile(
    r"(?:^|/)(?:"
    r"login|log-in|signin|sign-in|signup|sign-up|register|logout|log-out|"
    r"auth|oauth|sso|account|settings|profile|password|reset-password|forgot-password|"
    r"cart|checkout|basket|order|billing|invoice|payment|"
    r"download|downloads|installer|"
    r"privacy|privacy-policy|terms|terms-of-service|tos|cookie|cookies|legal|gdpr|dpa|"
    r"security-advisories|unsubscribe|wp-admin|wp-login|cgi-bin|feed|search|"
    r"tag|tags|author|authors|page/\d+|category"
    r")(?:/|$)",
    re.IGNORECASE,
)

_EXCLUDED_SUBDOMAINS = {
    "auth",
    "login",
    "sso",
    "app",
    "dashboard",
    "console",
    "admin",
    "status",
    "forum",
    "community",
    "discord",
    "mail",
    "cdn",
    "static",
    "assets",
    "media",
    "img",
    "images",
}

_TRACKING_PARAM_PREFIXES = ("utm_",)
_TRACKING_PARAM_EXACT = {"fbclid", "gclid", "msclkid", "mc_cid", "mc_eid", "ref"}

_CATEGORY_KEYWORDS: list[tuple[PageCategory, tuple[str, ...], int]] = [
    (
        "about",
        ("about", "about-us", "company", "our-story", "mission", "who-we-are", "overview"),
        95,
    ),
    (
        "team",
        ("team", "leadership", "executives", "founders", "management", "people", "board"),
        92,
    ),
    (
        "contact",
        ("contact", "contact-us", "get-in-touch", "sales", "talk-to-sales", "book-demo", "demo"),
        90,
    ),
    (
        "pricing",
        ("pricing", "plans", "plan", "cost", "subscriptions", "enterprise-pricing"),
        88,
    ),
    (
        "customers",
        ("customers", "customer-stories", "case-studies", "case-study", "stories", "testimonials"),
        86,
    ),
    (
        "product",
        ("product", "products", "platform", "solutions", "features", "capabilities", "enterprise"),
        84,
    ),
]

_LOW_VALUE_PATH_RE = re.compile(
    r"(?:^|/)(?:blog|news|press|changelog|release-notes|docs|documentation|api-reference|reference|tutorials|guides|careers|jobs|events|webinars|podcasts)(?:/|$)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DiscoveredLink:
    """A candidate internal link discovered from a page or sitemap."""

    url: str
    anchor_text: str = ""
    discovered_from: str = ""
    depth: int = 1
    source: str = "internal_link"


@dataclass(frozen=True)
class RankedPage:
    """A filtered, categorized, and deterministically scored crawl candidate."""

    url: str
    category: PageCategory
    score: int
    depth: int
    discovered_from: str
    anchor_text: str
    source: str


@dataclass
class RobotsInfo:
    """Parsed robots.txt rules and declared sitemap URLs."""

    parser: RobotFileParser | None = None
    sitemaps: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class SitemapDiscoveryResult:
    """Result of fetching and parsing robots/default sitemaps."""

    urls: list[str] = field(default_factory=list)
    sitemaps_checked: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def normalize_url(
    raw_url: str,
    base_url: str | None = None,
    *,
    allow_xml: bool = False,
) -> str | None:
    """Resolve, clean, and normalize an HTTP/HTTPS URL, removing fragments and tracking params."""
    candidate = raw_url.strip()
    if not candidate:
        return None
    if candidate.startswith(("#", "mailto:", "tel:", "javascript:", "data:")):
        return None

    resolved = urljoin(base_url, candidate) if base_url else candidate
    try:
        parsed = urlsplit(resolved)
    except ValueError:
        return None

    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        return None
    if not parsed.hostname:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None

    hostname = parsed.hostname.lower().rstrip(".")
    netloc = hostname
    if parsed.port is not None:
        default_port = 443 if scheme == "https" else 80
        if parsed.port != default_port:
            netloc = f"{hostname}:{parsed.port}"

    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    lower_path = path.lower()
    if any(
        lower_path.endswith(ext)
        for ext in _BINARY_EXTENSIONS
        if not (allow_xml and ext == ".xml")
    ):
        return None

    if path != "/":
        path = path.rstrip("/")

    filtered_query = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=False)
        if not key.lower().startswith(_TRACKING_PARAM_PREFIXES)
        and key.lower() not in _TRACKING_PARAM_EXACT
    ]
    query = urlencode(sorted(filtered_query)) if filtered_query else ""

    return urlunsplit((scheme, netloc, path, query, ""))


def is_same_root_domain(url: str, root_domain: str) -> bool:
    """Return True if ``url`` belongs to ``root_domain`` or a subdomain of it."""
    try:
        hostname = (urlsplit(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    canonical_root = root_domain.lower().removeprefix("www.").rstrip(".")
    if not hostname or not canonical_root:
        return False
    return hostname == canonical_root or hostname.endswith(f".{canonical_root}")


def is_excluded_url(url: str, anchor_text: str = "") -> bool:
    """Return True for auth, signup, cart, legal, noisy subdomain, or irrelevant URLs."""
    try:
        parsed = urlsplit(url)
    except ValueError:
        return True

    hostname = (parsed.hostname or "").lower()
    first_label = hostname.split(".", 1)[0] if hostname else ""
    if first_label in _EXCLUDED_SUBDOMAINS:
        return True

    path = parsed.path or "/"
    if _EXCLUDED_PATH_RE.search(path):
        return True

    if len(path.split("/")) > 6:
        return True

    anchor_lower = anchor_text.strip().lower()
    if anchor_lower in {"log in", "login", "sign in", "sign up", "signup", "register", "logout"}:
        return True

    return False


def is_homepage_url(url: str, root_domain: str) -> bool:
    """Return True if the URL represents the root homepage of ``root_domain``."""
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    hostname = (parsed.hostname or "").lower().removeprefix("www.").rstrip(".")
    canonical_root = root_domain.lower().removeprefix("www.").rstrip(".")
    return hostname == canonical_root and parsed.path in ("", "/") and not parsed.query


def parse_robots_txt(robots_url: str, content: str) -> RobotsInfo:
    """Parse robots.txt content and extract declared sitemap URLs."""
    parser = RobotFileParser()
    parser.set_url(robots_url)
    lines = content.splitlines()
    parser.parse(lines)

    sitemaps: list[str] = []
    seen: set[str] = set()
    for line in lines:
        stripped = line.strip()
        if stripped.lower().startswith("sitemap:"):
            raw_sitemap = stripped.split(":", 1)[1].strip()
            normalized = normalize_url(raw_sitemap, allow_xml=True)
            if normalized and normalized not in seen:
                seen.add(normalized)
                sitemaps.append(normalized)

    return RobotsInfo(parser=parser, sitemaps=sitemaps)


def is_url_allowed(robots: RobotsInfo | None, url: str, user_agent: str) -> bool:
    """Return True if robots.txt allows fetching ``url`` for ``user_agent``."""
    if robots is None or robots.parser is None:
        return True
    try:
        return robots.parser.can_fetch(user_agent, url)
    except Exception:
        return True


async def fetch_robots_txt(
    client: httpx.AsyncClient,
    canonical_url: str,
    timeout_s: float = 10.0,
) -> RobotsInfo:
    """Fetch and parse ``/robots.txt`` without raising on network or HTTP errors."""
    robots_url = f"{canonical_url.rstrip('/')}/robots.txt"
    try:
        response = await client.get(robots_url, timeout=timeout_s)
        if response.status_code == 200 and response.text:
            info = parse_robots_txt(robots_url, response.text)
            logger.info(
                "Fetched robots.txt from %s (declared sitemaps: %d).",
                robots_url,
                len(info.sitemaps),
            )
            return info
        return RobotsInfo(error=f"robots.txt returned HTTP {response.status_code}")
    except Exception as exc:
        logger.warning("Failed to fetch robots.txt from %s: %s", robots_url, exc)
        return RobotsInfo(error=str(exc))


def _strip_xml_namespace(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def parse_sitemap_xml(xml_text: str) -> tuple[list[str], list[str]]:
    """Parse a sitemap or sitemap index XML document.

    Returns:
        ``(page_urls, child_sitemap_urls)``
    """
    if not xml_text or not xml_text.strip():
        return [], []

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return [], []

    root_name = _strip_xml_namespace(root.tag)
    page_urls: list[str] = []
    child_sitemaps: list[str] = []

    if root_name == "sitemapindex":
        for sitemap_el in root:
            if _strip_xml_namespace(sitemap_el.tag) != "sitemap":
                continue
            for child in sitemap_el:
                if _strip_xml_namespace(child.tag) == "loc" and child.text:
                    child_sitemaps.append(child.text.strip())
    elif root_name == "urlset":
        for url_el in root:
            if _strip_xml_namespace(url_el.tag) != "url":
                continue
            for child in url_el:
                if _strip_xml_namespace(child.tag) == "loc" and child.text:
                    page_urls.append(child.text.strip())

    return page_urls, child_sitemaps


async def discover_sitemap_urls(
    client: httpx.AsyncClient,
    canonical_url: str,
    root_domain: str,
    declared_sitemaps: Sequence[str] = (),
    max_sitemaps: int = 5,
    max_urls: int = 200,
    timeout_s: float = 15.0,
) -> SitemapDiscoveryResult:
    """Discover normalized internal URLs from declared sitemaps or ``/sitemap.xml``."""
    result = SitemapDiscoveryResult()
    queue: list[str] = list(declared_sitemaps)
    default_sitemap = f"{canonical_url.rstrip('/')}/sitemap.xml"
    if not queue:
        queue.append(default_sitemap)

    visited_sitemaps: set[str] = set()
    seen_urls: set[str] = set()

    while queue and len(visited_sitemaps) < max_sitemaps and len(result.urls) < max_urls:
        sitemap_url = queue.pop(0)
        if sitemap_url in visited_sitemaps:
            continue
        visited_sitemaps.add(sitemap_url)
        result.sitemaps_checked.append(sitemap_url)

        try:
            response = await client.get(sitemap_url, timeout=timeout_s)
        except Exception as exc:
            msg = f"Failed to fetch sitemap {sitemap_url}: {exc}"
            logger.warning(msg)
            result.warnings.append(msg)
            continue

        if response.status_code != 200 or not response.text:
            msg = f"Sitemap {sitemap_url} returned HTTP {response.status_code}"
            logger.info(msg)
            result.warnings.append(msg)
            continue

        page_urls, child_sitemaps = parse_sitemap_xml(response.text)
        if not page_urls and not child_sitemaps:
            msg = f"Sitemap {sitemap_url} was empty or malformed XML."
            logger.warning(msg)
            result.warnings.append(msg)
            continue

        for child in child_sitemaps:
            normalized_child = normalize_url(child, allow_xml=True)
            if (
                normalized_child
                and normalized_child not in visited_sitemaps
                and is_same_root_domain(normalized_child, root_domain)
            ):
                queue.append(normalized_child)

        for raw_url in page_urls:
            normalized = normalize_url(raw_url)
            if not normalized or normalized in seen_urls:
                continue
            if not is_same_root_domain(normalized, root_domain):
                continue
            seen_urls.add(normalized)
            result.urls.append(normalized)
            if len(result.urls) >= max_urls:
                break

    logger.info(
        "Sitemap discovery for %s checked %d sitemap(s) and found %d internal URL(s).",
        root_domain,
        len(result.sitemaps_checked),
        len(result.urls),
    )
    return result


def extract_internal_links(
    html: str,
    base_url: str,
    root_domain: str,
    depth: int = 1,
) -> list[DiscoveredLink]:
    """Extract normalized, deduplicated internal anchor links from HTML."""
    if not html:
        return []

    soup = BeautifulSoup(html, "html.parser")
    links: list[DiscoveredLink] = []
    seen: set[str] = set()

    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"])
        normalized = normalize_url(href, base_url=base_url)
        if not normalized or normalized in seen:
            continue
        if not is_same_root_domain(normalized, root_domain):
            continue
        seen.add(normalized)
        anchor_text = " ".join(anchor.get_text(" ", strip=True).split())
        links.append(
            DiscoveredLink(
                url=normalized,
                anchor_text=anchor_text[:120],
                discovered_from=base_url,
                depth=depth,
                source="internal_link",
            )
        )

    return links


def categorize_page(
    url: str,
    anchor_text: str = "",
    title: str = "",
    root_domain: str = "",
) -> PageCategory:
    """Classify a discovered URL into one of the standard lead-enrichment categories."""
    if root_domain and is_homepage_url(url, root_domain):
        return "homepage"

    try:
        parsed = urlsplit(url)
    except ValueError:
        return "other"

    path_segments = [seg.lower() for seg in parsed.path.split("/") if seg]
    if not path_segments and not parsed.query:
        if not root_domain:
            return "homepage"
        return "other"

    text_hint = f"{anchor_text} {title}".lower()

    # Prefer most-specific path segments first (e.g. /company/leadership -> team).
    for seg in reversed(path_segments):
        for category, keywords, _ in _CATEGORY_KEYWORDS:
            if any(
                seg == kw or seg.startswith(f"{kw}-") or seg.endswith(f"-{kw}")
                for kw in keywords
            ):
                return category

    # Fall back to anchor/title keywords.
    for category, keywords, _ in _CATEGORY_KEYWORDS:
        for kw in keywords:
            phrase = kw.replace("-", " ")
            if re.search(rf"\b{re.escape(phrase)}\b", text_hint):
                return category

    return "other"


def score_candidate(
    url: str,
    anchor_text: str = "",
    metadata: str = "",
    root_domain: str = "",
    source: str = "internal_link",
) -> int:
    """Compute a deterministic relevance score for prioritizing discovered pages."""
    category = categorize_page(
        url,
        anchor_text=anchor_text,
        title=metadata,
        root_domain=root_domain,
    )
    if category == "homepage":
        return 100

    base_score = 20
    for cat, _, cat_score in _CATEGORY_KEYWORDS:
        if cat == category:
            base_score = cat_score
            break

    try:
        parsed = urlsplit(url)
    except ValueError:
        return 0

    path = parsed.path or "/"
    segments = [seg for seg in path.split("/") if seg]
    path_depth = len(segments)

    if _LOW_VALUE_PATH_RE.search(path):
        base_score -= 45

    if path_depth == 1:
        base_score += 8
    elif path_depth >= 3:
        base_score -= (path_depth - 2) * 10

    if parsed.query:
        base_score -= 15

    if source == "internal_link" and anchor_text:
        base_score += 4

    # Slight preference for apex domain over subdomains unless it's a core category.
    hostname = (parsed.hostname or "").lower().removeprefix("www.")
    if root_domain and hostname != root_domain.lower().removeprefix("www."):
        base_score -= 12

    return max(base_score, 0)


def rank_candidates(
    candidates: Sequence[DiscoveredLink],
    root_domain: str,
    max_candidates: int = 50,
    robots: RobotsInfo | None = None,
    user_agent: str = "*",
) -> list[RankedPage]:
    """Filter, deduplicate, categorize, and deterministically rank discovered URLs."""
    best_by_url: dict[str, RankedPage] = {}

    for candidate in candidates:
        normalized = normalize_url(candidate.url)
        if not normalized:
            continue
        if not is_same_root_domain(normalized, root_domain):
            continue
        if is_homepage_url(normalized, root_domain):
            continue
        if is_excluded_url(normalized, anchor_text=candidate.anchor_text):
            continue
        if not is_url_allowed(robots, normalized, user_agent=user_agent):
            continue

        category = categorize_page(
            normalized,
            anchor_text=candidate.anchor_text,
            root_domain=root_domain,
        )
        score = score_candidate(
            normalized,
            anchor_text=candidate.anchor_text,
            root_domain=root_domain,
            source=candidate.source,
        )

        ranked = RankedPage(
            url=normalized,
            category=category,
            score=score,
            depth=candidate.depth,
            discovered_from=candidate.discovered_from,
            anchor_text=candidate.anchor_text,
            source=candidate.source,
        )

        existing = best_by_url.get(normalized)
        if existing is None or ranked.score > existing.score:
            best_by_url[normalized] = ranked

    ordered = sorted(
        best_by_url.values(),
        key=lambda item: (-item.score, item.depth, item.url),
    )
    return ordered[:max_candidates]
