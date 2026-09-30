"""Tests for researchclaw.literature.gutenberg_client — primary-source search."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from researchclaw.literature.gutenberg_client import _pick_text_url, search_gutenberg


# ---------------------------------------------------------------------------
# _pick_text_url
# ---------------------------------------------------------------------------


class TestPickTextUrl:
    def test_prefers_utf8_plain_text(self):
        formats = {
            "text/plain; charset=utf-8": "https://example.org/utf8.txt",
            "text/html": "https://example.org/book.html",
        }
        assert _pick_text_url(formats) == "https://example.org/utf8.txt"

    def test_falls_back_to_any_plain_text_variant(self):
        formats = {"text/plain; charset=iso-8859-1": "https://example.org/latin1.txt"}
        assert _pick_text_url(formats) == "https://example.org/latin1.txt"

    def test_returns_empty_when_no_text_format(self):
        formats = {"application/epub+zip": "https://example.org/book.epub"}
        assert _pick_text_url(formats) == ""


# ---------------------------------------------------------------------------
# search_gutenberg
# ---------------------------------------------------------------------------


def _fake_response(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.read.return_value = json.dumps(payload).encode("utf-8")
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


class TestSearchGutenberg:
    def test_parses_results_into_papers(self):
        payload = {
            "results": [
                {
                    "id": 4280,
                    "title": "Critique of Pure Reason",
                    "authors": [{"name": "Kant, Immanuel"}],
                    "subjects": ["Knowledge, Theory of"],
                    "formats": {
                        "text/plain; charset=utf-8": "https://gutenberg.org/files/4280/4280-0.txt",
                        "text/html": "https://gutenberg.org/files/4280/4280-h/4280-h.htm",
                    },
                }
            ]
        }
        with patch("urllib.request.urlopen", return_value=_fake_response(payload)):
            results = search_gutenberg("critique of pure reason")

        assert len(results) == 1
        paper = results[0]
        assert paper.title == "Critique of Pure Reason"
        assert paper.source == "gutenberg"
        assert paper.doi == ""
        assert paper.url == "https://gutenberg.org/files/4280/4280-0.txt"
        assert paper.authors[0].name == "Kant, Immanuel"
        assert paper.paper_id == "gutenberg-4280"

    def test_skips_entries_with_no_text_format(self):
        payload = {
            "results": [
                {"id": 1, "title": "Audio Only Book", "authors": [],
                 "formats": {"audio/mpeg": "https://gutenberg.org/1.mp3"}},
            ]
        }
        with patch("urllib.request.urlopen", return_value=_fake_response(payload)):
            results = search_gutenberg("audio")
        assert results == []

    def test_respects_limit(self):
        payload = {
            "results": [
                {"id": i, "title": f"Book {i}", "authors": [],
                 "formats": {"text/plain": f"https://gutenberg.org/{i}.txt"}}
                for i in range(5)
            ]
        }
        with patch("urllib.request.urlopen", return_value=_fake_response(payload)):
            results = search_gutenberg("book", limit=2)
        assert len(results) == 2

    def test_network_error_returns_empty_list(self):
        import urllib.error
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("boom")):
            results = search_gutenberg("anything")
        assert results == []

    def test_blocked_ssrf_url_returns_empty(self):
        with patch(
            "researchclaw.literature.gutenberg_client.check_url_ssrf",
            return_value="blocked",
        ):
            results = search_gutenberg("anything")
        assert results == []

    def test_malformed_json_returns_empty_list(self):
        resp = MagicMock()
        resp.read.return_value = b"not json"
        resp.__enter__.return_value = resp
        resp.__exit__.return_value = False
        with patch("urllib.request.urlopen", return_value=resp):
            results = search_gutenberg("anything")
        assert results == []
