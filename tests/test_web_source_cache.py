"""Tests for researchclaw.web.source_cache — SourceCache."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from researchclaw.web.pdf_extractor import PDFContent
from researchclaw.web.crawler import CrawlResult
from researchclaw.web.source_cache import CachedSource, SourceCache, _cache_key, _normalize_url


# ---------------------------------------------------------------------------
# Key derivation
# ---------------------------------------------------------------------------


class TestCacheKey:
    def test_doi_preferred_over_url(self):
        k1 = _cache_key("https://example.com/a", doi="10.1234/Foo.Bar")
        k2 = _cache_key("https://example.com/b", doi="10.1234/Foo.Bar")
        assert k1 == k2
        assert k1.startswith("doi_")

    def test_doi_url_form_normalized(self):
        k1 = _cache_key("https://example.com/a", doi="10.1234/x")
        k2 = _cache_key("https://example.com/a", doi="https://doi.org/10.1234/x")
        assert k1 == k2

    def test_url_fallback_when_no_doi(self):
        k = _cache_key("https://example.com/paper.pdf", doi=None)
        assert k.startswith("url_")

    def test_same_url_same_key(self):
        k1 = _cache_key("https://example.com/paper", doi=None)
        k2 = _cache_key("https://example.com/paper", doi=None)
        assert k1 == k2

    def test_different_url_different_key(self):
        k1 = _cache_key("https://example.com/a", doi=None)
        k2 = _cache_key("https://example.com/b", doi=None)
        assert k1 != k2

    def test_normalize_url_drops_fragment(self):
        assert _normalize_url("https://x.com/a#frag") == _normalize_url("https://x.com/a")

    def test_normalize_url_trailing_slash(self):
        assert _normalize_url("https://x.com/a/") == _normalize_url("https://x.com/a")


# ---------------------------------------------------------------------------
# SourceCache.lookup (no network)
# ---------------------------------------------------------------------------


class TestLookup:
    def test_lookup_miss_when_absent(self, tmp_path):
        cache = SourceCache(tmp_path)
        assert cache.lookup("https://example.com/a") is None

    def test_sources_dir_created(self, tmp_path):
        SourceCache(tmp_path)
        assert (tmp_path / "sources").is_dir()

    def test_lookup_hit_after_manual_write(self, tmp_path):
        cache = SourceCache(tmp_path)
        key = _cache_key("https://example.com/a", None)
        entry_dir = cache.sources_dir / key
        entry_dir.mkdir(parents=True)
        (entry_dir / "fulltext.txt").write_text("hello world", encoding="utf-8")
        (entry_dir / "meta.json").write_text(json.dumps({"url": "https://example.com/a"}), encoding="utf-8")

        result = cache.lookup("https://example.com/a")
        assert result is not None
        assert result.cache_hit
        assert result.success
        assert result.fulltext == "hello world"

    def test_lookup_corrupt_meta_returns_none(self, tmp_path):
        cache = SourceCache(tmp_path)
        key = _cache_key("https://example.com/a", None)
        entry_dir = cache.sources_dir / key
        entry_dir.mkdir(parents=True)
        (entry_dir / "meta.json").write_text("not json", encoding="utf-8")
        assert cache.lookup("https://example.com/a") is None


# ---------------------------------------------------------------------------
# SourceCache.get_or_fetch — SSRF guard
# ---------------------------------------------------------------------------


class TestGetOrFetchSSRF:
    def test_blocks_private_url(self, tmp_path):
        cache = SourceCache(tmp_path)
        result = cache.get_or_fetch("http://127.0.0.1/secret")
        assert not result.success
        assert "internal" in result.error.lower() or "private" in result.error.lower() or result.error

    def test_blocked_url_not_cached(self, tmp_path):
        cache = SourceCache(tmp_path)
        cache.get_or_fetch("http://127.0.0.1/secret")
        key = _cache_key("http://127.0.0.1/secret", None)
        assert not (cache.sources_dir / key / "meta.json").is_file()


# ---------------------------------------------------------------------------
# SourceCache.get_or_fetch — PDF path (mocked network + extraction)
# ---------------------------------------------------------------------------


class TestGetOrFetchPdf:
    def test_fetch_and_extract_pdf(self, tmp_path):
        cache = SourceCache(tmp_path)
        with patch.object(SourceCache, "_download", return_value=(True, b"%PDF-fake", "application/pdf")):
            with patch(
                "researchclaw.web.source_cache.PDFExtractor.extract",
                return_value=PDFContent(path="x", text="Full paper text " * 20, title="A Paper", success=True),
            ):
                result = cache.get_or_fetch("https://example.com/paper.pdf", doi="10.1/x", run_id="run-1")

        assert result.success
        assert not result.cache_hit
        assert result.fulltext_path is not None
        assert "Full paper text" in result.fulltext
        assert result.meta["doi"] == "10.1/x"
        assert result.meta["fetched_by_run"] == "run-1"

    def test_second_call_is_cache_hit(self, tmp_path):
        cache = SourceCache(tmp_path)
        with patch.object(SourceCache, "_download", return_value=(True, b"%PDF-fake", "application/pdf")):
            with patch(
                "researchclaw.web.source_cache.PDFExtractor.extract",
                return_value=PDFContent(path="x", text="Full paper text " * 20, success=True),
            ) as mock_extract:
                cache.get_or_fetch("https://example.com/paper.pdf", doi="10.1/x")
                result2 = cache.get_or_fetch("https://example.com/paper.pdf", doi="10.1/x")

        assert result2.cache_hit
        mock_extract.assert_called_once()

    def test_extraction_failure_returns_unsuccessful(self, tmp_path):
        cache = SourceCache(tmp_path)
        with patch.object(SourceCache, "_download", return_value=(True, b"%PDF-fake", "application/pdf")):
            with patch(
                "researchclaw.web.source_cache.PDFExtractor.extract",
                return_value=PDFContent(path="x", text="", success=False, error="broken"),
            ):
                result = cache.get_or_fetch("https://example.com/paper.pdf")
        assert not result.success


# ---------------------------------------------------------------------------
# SourceCache.get_or_fetch — HTML path (mocked network + crawler)
# ---------------------------------------------------------------------------


class TestGetOrFetchHtml:
    def test_fetch_and_extract_html(self, tmp_path):
        cache = SourceCache(tmp_path)
        html = (
            b"<html><head><title>Page</title></head><body><p>"
            + b"Extracted body text " * 10
            + b"</p></body></html>"
        )
        with patch.object(SourceCache, "_download", return_value=(False, html, "text/html")):
            result = cache.get_or_fetch("https://example.com/a", source_kind="primary")

        assert result.success
        assert "Extracted body text" in result.fulltext
        assert result.meta["source_kind"] == "primary"
        assert result.meta["title"] == "Page"
        assert (result.raw_path).name == "raw.html"

    def test_html_is_not_fetched_a_second_time(self, tmp_path):
        """Text comes from the downloaded bytes, not a second crawl."""
        cache = SourceCache(tmp_path)
        html = b"<html><body><p>" + b"Body text " * 20 + b"</p></body></html>"
        with patch.object(SourceCache, "_download", return_value=(False, html, "text/html")):
            with patch("researchclaw.web.source_cache.WebCrawler.crawl_sync") as crawl:
                result = cache.get_or_fetch("https://example.com/a")
        assert result.success
        crawl.assert_not_called()

    def test_html_with_no_usable_text_is_unsuccessful(self, tmp_path):
        cache = SourceCache(tmp_path)
        with patch.object(SourceCache, "_download", return_value=(False, b"<html>hi</html>", "text/html")):
            result = cache.get_or_fetch("https://example.com/a")
        assert not result.success


# ---------------------------------------------------------------------------
# Download hardening: redirect re-validation and size cap
# ---------------------------------------------------------------------------


class TestDownloadHardening:
    def test_redirect_to_private_address_is_blocked(self):
        from urllib.error import URLError
        from urllib.request import Request

        from researchclaw.web.source_cache import _SSRFSafeRedirectHandler

        handler = _SSRFSafeRedirectHandler()
        req = Request("https://example.com/a")
        with pytest.raises(URLError, match="redirect blocked"):
            handler.redirect_request(
                req, None, 302, "Found", {}, "http://127.0.0.1:8080/admin"
            )

    def test_redirect_to_public_address_is_allowed(self):
        from urllib.request import Request

        from researchclaw.web.source_cache import _SSRFSafeRedirectHandler

        handler = _SSRFSafeRedirectHandler()
        req = Request("https://example.com/a")
        with patch("researchclaw.web.source_cache.check_url_ssrf", return_value=None):
            new_req = handler.redirect_request(
                req, None, 302, "Found", {}, "https://example.org/b"
            )
        assert new_req is not None and new_req.full_url == "https://example.org/b"

    def test_oversized_download_is_rejected(self, tmp_path):
        class _Resp:
            headers = {"Content-Type": "text/html"}

            def read(self, n=-1):
                return b"x" * n

        class _Opener:
            def open(self, req, timeout=0):
                return _Resp()

        cache = SourceCache(tmp_path)
        with patch("researchclaw.web.source_cache.build_opener", return_value=_Opener()):
            with patch("researchclaw.web.source_cache._MAX_DOWNLOAD_BYTES", 1000):
                with pytest.raises(ValueError, match="exceeds"):
                    cache._download("https://example.com/big")

    def test_slow_trickle_download_hits_the_wall_clock_deadline(self, tmp_path):
        class _Resp:
            headers = {"Content-Type": "text/html"}

            def read(self, n=-1):
                return b"x"  # never ends, never large

        class _Opener:
            def open(self, req, timeout=0):
                return _Resp()

        cache = SourceCache(tmp_path)
        with patch("researchclaw.web.source_cache.build_opener", return_value=_Opener()):
            with patch("researchclaw.web.source_cache._DOWNLOAD_DEADLINE_SEC", -1.0):
                with pytest.raises(TimeoutError, match="wall-clock"):
                    cache._download("https://example.com/slow")

    def test_blocked_url_does_not_create_cache_dir(self, tmp_path):
        cache = SourceCache(tmp_path)
        result = cache.get_or_fetch("http://127.0.0.1/x")
        assert not result.success
        assert not (tmp_path / "sources" / result.key).exists()


# ---------------------------------------------------------------------------
# Cross-run reuse via a fresh SourceCache instance pointed at the same root
# ---------------------------------------------------------------------------


class TestCrossRunReuse:
    def test_new_instance_same_root_reuses_cache(self, tmp_path):
        with patch.object(SourceCache, "_download", return_value=(True, b"%PDF-fake", "application/pdf")):
            with patch(
                "researchclaw.web.source_cache.PDFExtractor.extract",
                return_value=PDFContent(path="x", text="Shared text " * 20, success=True),
            ) as mock_extract:
                SourceCache(tmp_path).get_or_fetch("https://example.com/shared.pdf", doi="10.1/shared", run_id="run-A")
                result = SourceCache(tmp_path).get_or_fetch("https://example.com/shared.pdf", doi="10.1/shared", run_id="run-B")

        assert result.cache_hit
        mock_extract.assert_called_once()
        # metadata still reflects the first run that actually fetched it
        assert result.meta["fetched_by_run"] == "run-A"
