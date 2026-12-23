"""Unit tests for deterministic email extraction, validation, and categorization."""

from __future__ import annotations

from lead_enrichment.email_extractor import (
    build_contact_points,
    categorize_email,
    extract_email_candidates,
    is_valid_public_email,
)
from lead_enrichment.schemas import CrawledPage, PreservedLink


def test_is_valid_public_email_rejects_placeholders_and_assets() -> None:
    assert is_valid_public_email("sales@postman.com") is True
    assert is_valid_public_email("help@supabase.io") is True
    assert is_valid_public_email("example@example.com") is False
    assert is_valid_public_email("info@example.org") is False
    assert is_valid_public_email("noreply@acme.com") is False
    assert is_valid_public_email("logo@2x.png") is False
    assert is_valid_public_email("test@yourdomain.com") is False


def test_categorize_email() -> None:
    assert categorize_email("sales@acme.com") == "sales"
    assert categorize_email("support@acme.com") == "support"
    assert categorize_email("press@acme.com") == "press"
    assert categorize_email("hello@acme.com") == "general"
    assert categorize_email("security@acme.com") == "security"
    assert categorize_email("alice@acme.com") == "other"


def test_extract_email_candidates_deduplicates_across_mailto_and_text() -> None:
    page = CrawledPage(
        domain="acme.com",
        requested_url="https://acme.com/contact",
        final_url="https://acme.com/contact",
        title="Contact Acme - press@acme.com",
        page_category="contact",
        status="success",
        clean_text=(
            "Reach our sales team at SALES@acme.com. "
            "Ignore placeholder example@example.com and noreply@acme.com."
        ),
        preserved_links=[
            PreservedLink(url="mailto:sales@acme.com", text="Email Sales", link_type="mailto"),
            PreservedLink(url="mailto:support@acme.com", text="Support", link_type="mailto"),
        ],
    )

    candidates = extract_email_candidates([page])
    assert [c.email for c in candidates] == [
        "sales@acme.com",
        "support@acme.com",
        "press@acme.com",
    ]
    contacts = build_contact_points(candidates)
    assert [c.category for c in contacts] == ["sales", "support", "press"]
    assert all(c.evidence for c in contacts)
