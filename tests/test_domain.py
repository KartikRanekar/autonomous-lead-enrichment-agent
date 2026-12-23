"""Unit tests for offline domain parsing, normalization, and validation."""

from __future__ import annotations

import pytest

from lead_enrichment.domain import normalize_domain, validate_domains


@pytest.mark.parametrize(
    ("raw_input", "expected_domain", "expected_url"),
    [
        ("postman.com", "postman.com", "https://postman.com"),
        ("supabase.com", "supabase.com", "https://supabase.com"),
        ("vapi.ai", "vapi.ai", "https://vapi.ai"),
        ("www.postman.com", "postman.com", "https://postman.com"),
        ("HTTP://WWW.Postman.COM/", "postman.com", "https://postman.com"),
        ("https://supabase.com.", "supabase.com", "https://supabase.com"),
        ("  VAPI.AI.  ", "vapi.ai", "https://vapi.ai"),
    ],
)
def test_normalize_domain_valid(raw_input: str, expected_domain: str, expected_url: str) -> None:
    result = normalize_domain(raw_input)
    assert result.input_domain == raw_input
    assert result.canonical_domain == expected_domain
    assert result.canonical_url == expected_url


@pytest.mark.parametrize(
    "bad_input",
    [
        "",
        "   ",
        "invalid",
        "not a domain",
        "postman..com",
        "-postman.com",
        "postman-.com",
        "postman.123",
        "www.com",
        "localhost",
        "LOCALHOST.",
        "api.localhost",
        "127.0.0.1",
        "10.0.0.1",
        "192.168.1.10",
        "8.8.8.8",
        "http://[::1]/",
        "https://user:pass@postman.com",
        "https://user@postman.com",
        "ftp://postman.com",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "https://postman.com/pricing",
        "https://postman.com?ref=home",
        "https://postman.com#section",
        "https://postman.com?",
        "https://postman.com#",
        "https://postman.com:8443",
        "postman.com:8080",
    ],
)
def test_normalize_domain_rejects_invalid_inputs(bad_input: str) -> None:
    with pytest.raises(ValueError):
        normalize_domain(bad_input)


def test_normalize_domain_idna_punycode() -> None:
    result = normalize_domain("münchen.de")
    assert result.canonical_domain == "xn--mnchen-3ya.de"
    assert result.canonical_url == "https://xn--mnchen-3ya.de"


def test_validate_domains_deduplicates_and_tracks_rejections() -> None:
    result = validate_domains(
        [
            "postman.com",
            "www.postman.com",
            "https://POSTMAN.COM/",
            "supabase.com",
            "vapi.ai",
            "localhost",
            "192.168.1.1",
            "not_a_valid_domain",
        ]
    )

    assert [item.canonical_domain for item in result.accepted] == [
        "postman.com",
        "supabase.com",
        "vapi.ai",
    ]
    rejected_inputs = [item.input for item in result.rejected]
    assert rejected_inputs == [
        "www.postman.com",
        "https://POSTMAN.COM/",
        "localhost",
        "192.168.1.1",
        "not_a_valid_domain",
    ]
    assert "Duplicate" in result.rejected[0].reason
    assert "Duplicate" in result.rejected[1].reason
    assert "localhost" in result.rejected[2].reason.lower()
    assert "ip" in result.rejected[3].reason.lower()
