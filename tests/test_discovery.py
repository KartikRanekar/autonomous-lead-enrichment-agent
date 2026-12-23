"""Unit tests for URL normalization, robots.txt, sitemaps, categorization, and ranking."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from lead_enrichment.discovery import (
    DiscoveredLink,
    categorize_page,
    discover_sitemap_urls,
    extract_internal_links,
    is_excluded_url,
    is_same_root_domain,
    is_url_allowed,
    normalize_url,
    parse_robots_txt,
    parse_sitemap_xml,
    rank_candidates,
)


def test_normalize_url_resolves_strips_fragments_and_tracking() -> None:
    assert (
        normalize_url("/about/#team", base_url="https://example.com/")
        == "https://example.com/about"
    )
    assert (
        normalize_url("https://EXAMPLE.com/pricing/?utm_source=x&plan=pro#top")
        == "https://example.com/pricing?plan=pro"
    )
    assert normalize_url("mailto:sales@example.com") is None
    assert normalize_url("javascript:void(0)") is None
    assert normalize_url("https://example.com/assets/brochure.pdf") is None
    assert normalize_url("https://example.com/logo.png") is None


def test_internal_vs_external_domain_filtering() -> None:
    assert is_same_root_domain("https://example.com/about", "example.com") is True
    assert is_same_root_domain("https://www.example.com/pricing", "example.com") is True
    assert is_same_root_domain("https://docs.example.com/intro", "example.com") is True
    assert is_same_root_domain("https://evil-example.com", "example.com") is False
    assert is_same_root_domain("https://linkedin.com/company/example", "example.com") is False


def test_excluded_urls() -> None:
    assert is_excluded_url("https://example.com/login") is True
    assert is_excluded_url("https://example.com/signup") is True
    assert is_excluded_url("https://example.com/cart") is True
    assert is_excluded_url("https://auth.example.com/") is True
    assert is_excluded_url("https://example.com/privacy-policy") is True
    assert is_excluded_url("https://example.com/about") is False
    assert is_excluded_url("https://example.com/pricing") is False


def test_robots_txt_parsing_and_restrictions() -> None:
    content = """
    User-agent: *
    Disallow: /private/
    Allow: /public/
    Sitemap: https://example.com/sitemap.xml
    """
    info = parse_robots_txt("https://example.com/robots.txt", content)
    assert info.sitemaps == ["https://example.com/sitemap.xml"]
    assert is_url_allowed(info, "https://example.com/about", "LeadEnrichmentBot") is True
    assert is_url_allowed(info, "https://example.com/private/secret", "LeadEnrichmentBot") is False


def test_parse_sitemap_urlset_and_index() -> None:
    urlset = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://example.com/about</loc></url>
      <url><loc>https://example.com/pricing</loc></url>
    </urlset>"""
    pages, children = parse_sitemap_xml(urlset)
    assert pages == ["https://example.com/about", "https://example.com/pricing"]
    assert children == []

    index = """<?xml version="1.0" encoding="UTF-8"?>
    <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <sitemap><loc>https://example.com/sitemap-pages.xml</loc></sitemap>
    </sitemapindex>"""
    pages, children = parse_sitemap_xml(index)
    assert pages == []
    assert children == ["https://example.com/sitemap-pages.xml"]

    assert parse_sitemap_xml("<broken><xml") == ([], [])


def test_discover_sitemap_urls_handles_index_and_external_filtering() -> None:
    responses = {
        "https://example.com/sitemap.xml": httpx.Response(
            200,
            text=(
                '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                "<sitemap><loc>https://example.com/sitemap-pages.xml</loc></sitemap>"
                "</sitemapindex>"
            ),
        ),
        "https://example.com/sitemap-pages.xml": httpx.Response(
            200,
            text=(
                '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                "<url><loc>https://example.com/about/</loc></url>"
                "<url><loc>https://example.com/about#dup</loc></url>"
                "<url><loc>https://other.com/stolen</loc></url>"
                "</urlset>"
            ),
        ),
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        return responses.get(str(request.url), httpx.Response(404))

    async def run() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            result = await discover_sitemap_urls(
                client,
                canonical_url="https://example.com",
                root_domain="example.com",
            )
        assert result.urls == ["https://example.com/about"]
        assert len(result.sitemaps_checked) == 2

    asyncio.run(run())


def test_extract_internal_links_deduplicates_and_filters() -> None:
    html = """
    <html><body>
      <a href="/about">About Us</a>
      <a href="/about#mission">About Mission</a>
      <a href="https://example.com/pricing/">Pricing</a>
      <a href="https://external.org/page">External</a>
      <a href="/whitepaper.pdf">PDF</a>
    </body></html>
    """
    links = extract_internal_links(html, base_url="https://example.com/", root_domain="example.com")
    assert [link.url for link in links] == [
        "https://example.com/about",
        "https://example.com/pricing",
    ]


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://example.com/", "homepage"),
        ("https://blog.example.com/", "other"),
        ("https://example.com/about", "about"),
        ("https://example.com/company/leadership", "team"),
        ("https://example.com/contact-us", "contact"),
        ("https://example.com/pricing", "pricing"),
        ("https://example.com/customers", "customers"),
        ("https://example.com/product/platform", "product"),
        ("https://example.com/blog/random-post", "other"),
    ],
)
def test_categorize_page(url: str, expected: str) -> None:
    assert categorize_page(url, root_domain="example.com") == expected


def test_rank_candidates_prioritizes_core_pages_and_respects_robots() -> None:
    robots = parse_robots_txt(
        "https://example.com/robots.txt",
        "User-agent: *\nDisallow: /contact\n",
    )
    candidates = [
        DiscoveredLink(url="https://example.com/blog/2026/update", anchor_text="Update"),
        DiscoveredLink(url="https://example.com/about", anchor_text="About"),
        DiscoveredLink(url="https://example.com/pricing", anchor_text="Pricing"),
        DiscoveredLink(url="https://example.com/contact", anchor_text="Contact"),
        DiscoveredLink(url="https://example.com/login", anchor_text="Login"),
        DiscoveredLink(url="https://example.com/about/", anchor_text="About Duplicate"),
        DiscoveredLink(url="https://example.com/", anchor_text="Home"),
    ]
    ranked = rank_candidates(candidates, root_domain="example.com", robots=robots)
    urls = [item.url for item in ranked]
    assert urls[0] == "https://example.com/about"
    assert urls[1] == "https://example.com/pricing"
    assert "https://example.com/contact" not in urls
    assert "https://example.com/login" not in urls
    assert "https://example.com/" not in urls
    assert urls[-1] == "https://example.com/blog/2026/update"
