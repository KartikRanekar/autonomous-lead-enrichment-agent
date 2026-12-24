"""Unit tests for content processing, filtering, deduplication, and link preservation."""

from __future__ import annotations

from lead_enrichment.content_extractor import extract_preserved_links
from lead_enrichment.content_processor import (
    is_consent_or_cookie_only,
    is_duplicate_content,
    normalize_page_text,
    process_crawled_pages,
)
from lead_enrichment.schemas import CrawledPage


def _make_page(
    url: str,
    text: str,
    category: str = "other",
    status: str = "success",
    title: str = "Page",
    preserved_links: list | None = None,
) -> CrawledPage:
    return CrawledPage(
        domain="acme.com",
        requested_url=url,
        final_url=url,
        title=title,
        page_category=category,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        clean_text=text,
        preserved_links=preserved_links or [],
    )


def test_normalize_page_text() -> None:
    raw = "  Hello   world \t\n\n\n   Second\tline  \n"
    assert normalize_page_text(raw) == "Hello world\nSecond line"


def test_consent_and_cookie_banner_detection() -> None:
    cookie_text = (
        "We use cookies to improve your experience. Accept all cookies or manage cookie "
        "preferences in our privacy preference center. Reject all cookies."
    )
    assert is_consent_or_cookie_only(cookie_text) is True

    vapi_cookie_text = (
        "Opens in a new window Opens an external website Opens an external website in a new window "
        "This website utilizes technologies such as cookies to enable essential site "
        "functionality, as well as for analytics, personalization, and targeted advertising. "
        "To learn more, view the following link: Privacy Policy"
    )
    assert is_consent_or_cookie_only(vapi_cookie_text) is True

    real_text = (
        "Acme builds developer APIs used by engineering teams worldwide to automate testing, "
        "collaborate on specifications, and ship reliable software faster."
    )
    assert is_consent_or_cookie_only(real_text) is False


def test_duplicate_content_detection() -> None:
    a = "Acme Corporation helps engineering teams build, test, and monitor cloud APIs at scale."
    b = "Acme Corporation helps engineering teams build test and monitor cloud APIs at scale!"
    c = "Pricing plans include free developer tiers and enterprise annual subscriptions."
    assert is_duplicate_content(a, b) is True
    assert is_duplicate_content(a, c) is False


def test_process_crawled_pages_filters_strips_boilerplate_and_dedups() -> None:
    boiler = "Cookie settings | Privacy policy | All rights reserved"
    pages = [
        _make_page(
            "https://acme.com/",
            f"{boiler}\n"
            "Acme builds API collaboration tools for modern engineering teams shipping reliable "
            "cloud software across distributed environments.",
            category="homepage",
        ),
        _make_page(
            "https://acme.com/about",
            f"{boiler}\n"
            "Founded in 2020, Acme serves developers across 100 countries globally with fast "
            "API design and testing workflows.",
            category="about",
        ),
        _make_page(
            "https://acme.com/about-copy",
            f"{boiler}\n"
            "Founded in 2020, Acme serves developers across 100 countries globally with fast "
            "API design and testing workflows.",
            category="other",
        ),
        _make_page(
            "https://acme.com/cookies",
            "We use cookies. Accept all cookies. Manage cookie preferences.",
            category="other",
        ),
        _make_page(
            "https://acme.com/tiny",
            "Loading...",
            category="other",
        ),
        _make_page(
            "https://acme.com/failed",
            "Should not be included.",
            status="failed",
        ),
    ]

    result = process_crawled_pages(pages)
    kept_urls = [page.final_url for page in result.pages]
    assert kept_urls == ["https://acme.com/", "https://acme.com/about"]
    assert result.duplicates_removed == 1
    assert result.boilerplate_lines_removed >= 3
    for page in result.pages:
        assert boiler not in page.clean_text


def test_extract_preserved_links_linkedin_mailto_and_contact() -> None:
    html = """
    <html><body>
      <a href="https://www.linkedin.com/in/jane-doe-123/?trk=nav">Jane Doe</a>
      <a href="https://linkedin.com/company/acme-inc/">Acme LinkedIn</a>
      <a href="mailto:Sales@Acme.com?subject=Hi">Email Sales</a>
      <a href="/company/contact">Contact Us</a>
      <a href="https://twitter.com/acme">Twitter</a>
    </body></html>
    """
    links = extract_preserved_links(html, base_url="https://acme.com/")
    by_type = {(link.link_type, link.url) for link in links}
    assert ("linkedin_profile", "https://www.linkedin.com/in/jane-doe-123") in by_type
    assert ("linkedin_company", "https://linkedin.com/company/acme-inc") in by_type
    assert ("mailto", "mailto:sales@acme.com") in by_type
    assert ("contact", "https://acme.com/company/contact") in by_type
    assert len(links) == 4
