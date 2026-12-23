"""Unit tests for clean-text and title extraction."""

from __future__ import annotations

from lead_enrichment.content_extractor import (
    extract_clean_text,
    extract_meta_description,
    extract_page_content,
    extract_title,
)


def test_extract_title_prefers_title_tag_and_falls_back_to_h1() -> None:
    html = "<html><head><title>  Acme  |  Home </title></head><body><h1>Heading</h1></body></html>"
    assert extract_title(html) == "Acme | Home"

    no_title = "<html><body><h1>Welcome to Acme</h1></body></html>"
    assert extract_title(no_title) == "Welcome to Acme"


def test_extract_meta_description() -> None:
    html = (
        '<html><head><meta name="description" content="We build developer APIs."></head></html>'
    )
    assert extract_meta_description(html) == "We build developer APIs."


def test_extract_clean_text_removes_boilerplate_and_keeps_content() -> None:
    html = """
    <html>
      <head>
        <title>About Acme</title>
        <style>.hidden { display: none; }</style>
        <script>console.log("secret-script-noise");</script>
      </head>
      <body>
        <nav><a href="/login">Login</a> <a href="/signup">Sign Up</a></nav>
        <main>
          <h1>About Acme Corporation</h1>
          <p>Acme Corporation builds reliable API infrastructure for modern engineering teams.</p>
          <p>Founded in 2020, Acme serves thousands of developers with fast global tools.</p>
        </main>
        <footer>Copyright 2026 Acme</footer>
      </body>
    </html>
    """
    title, text = extract_page_content(html, url="https://acme.com/about")
    assert title == "About Acme"
    assert "reliable API infrastructure" in text
    assert "Founded in 2020" in text
    assert "secret-script-noise" not in text
    assert ".hidden" not in text


def test_extract_clean_text_handles_empty_or_minimal_html() -> None:
    assert extract_clean_text("") == ""
    minimal = "<html><body><main><p>Short text.</p></main></body></html>"
    assert extract_clean_text(minimal) == "Short text."
