"""Shared, cross-run cache of fetched source material.

Runs that share one artifacts directory (the parent of each run dir)
also share this cache. This module stores fetched full text under
``<artifacts_dir>/sources/<key>/`` so that:

- Cards produced by ``KNOWLEDGE_EXTRACT`` can reference full text on disk
  instead of embedding it, keeping the LLM-facing card cheap.
- ``VerifiedRegistry.from_evidence`` can check that a quoted passage
  actually appears in the source it's attributed to.
- A second pipeline run (a different paper, possibly citing the same
  secondary literature or the same primary text) reuses the fetch instead
  of hitting the network and re-extracting text again.

Usage::

    cache = SourceCache(Path("artifacts"))
    cached = cache.get_or_fetch(url="https://example.org/paper.pdf", doi="10.1234/x")
    if cached.success:
        text = cached.fulltext_path.read_text(encoding="utf-8")
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from researchclaw.web._ssrf import check_url_ssrf
from researchclaw.web.pdf_extractor import PDFExtractor
from researchclaw.web.crawler import WebCrawler

logger = logging.getLogger(__name__)

_USER_AGENT = "ResearchClaw/0.5 (Academic Research Bot)"

# Fetched HTML/text sources are capped to keep disk/token usage bounded;
# PDFs are not capped here since PDFExtractor already page-limits.
_MAX_TEXT_CHARS = 2_000_000

# Hard cap on a single download, so a hostile or mislabelled URL can't fill
# memory or disk.
_MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024

# Wall-clock cap on one download. The per-socket-operation timeout alone
# lets a server that trickles bytes hold a worker for as long as it likes.
_DOWNLOAD_DEADLINE_SEC = 120.0


class _SSRFSafeRedirectHandler(HTTPRedirectHandler):
    """Re-validate every redirect hop against the SSRF rules.

    ``check_url_ssrf`` on the initial URL alone isn't enough: a public URL
    can answer with a redirect to an internal address, which urllib would
    otherwise follow without any further check.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        err = check_url_ssrf(newurl)
        if err:
            raise URLError(f"redirect blocked: {err}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _html_to_text(raw: bytes, content_type: str) -> tuple[str, str]:
    """Extract ``(markdown, title)`` from already-downloaded HTML bytes."""
    encoding = "utf-8"
    if "charset=" in content_type.lower():
        encoding = content_type.lower().split("charset=")[-1].split(";")[0].strip() or "utf-8"
    try:
        html = raw.decode(encoding, errors="replace")
    except LookupError:
        html = raw.decode("utf-8", errors="replace")
    m = re.search(r"<title[^>]*>(.*?)</title>", html, re.DOTALL | re.IGNORECASE)
    title = m.group(1).strip() if m else ""
    return WebCrawler._html_to_markdown(html), title


@dataclass
class CachedSource:
    """Result of a cache lookup or fetch."""

    key: str
    url: str
    success: bool = False
    cache_hit: bool = False
    error: str = ""
    fulltext_path: Path | None = None
    raw_path: Path | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def fulltext(self) -> str:
        """Read the cached full text (empty string if unavailable)."""
        if not self.fulltext_path:
            return ""
        try:
            return self.fulltext_path.read_text(encoding="utf-8")
        except OSError:
            return ""


def _normalize_url(url: str) -> str:
    """Normalize a URL for stable hashing (drop fragment, lowercase host)."""
    parts = urlsplit(url.strip())
    netloc = parts.netloc.lower()
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), netloc, path, parts.query, ""))


def _slugify_doi(doi: str) -> str:
    slug = doi.strip().lower()
    slug = re.sub(r"^https?://(dx\.)?doi\.org/", "", slug)
    slug = re.sub(r"[^a-z0-9._-]+", "_", slug)
    return f"doi_{slug.strip('_')}"


def _cache_key(url: str, doi: str | None) -> str:
    if doi and doi.strip():
        return _slugify_doi(doi)
    normalized = _normalize_url(url)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]
    return f"url_{digest}"


class SourceCache:
    """Content-addressed, cross-run cache of fetched source material.

    Parameters
    ----------
    root:
        The shared artifacts root: the directory that holds the per-run (or
        per-paper) run directories. A ``sources/`` subdirectory is created
        under it, as a sibling to each run directory, so every run sharing
        that parent shares the cache.
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.sources_dir = self.root / "sources"
        self.sources_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.sources_dir / "index.jsonl"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def lookup(self, url: str, doi: str | None = None) -> CachedSource | None:
        """Return a cached entry if one already exists, without fetching."""
        key = _cache_key(url, doi)
        entry_dir = self.sources_dir / key
        meta_path = entry_dir / "meta.json"
        if not meta_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        fulltext_path = entry_dir / "fulltext.txt"
        return CachedSource(
            key=key,
            url=meta.get("url", url),
            success=fulltext_path.is_file(),
            cache_hit=True,
            fulltext_path=fulltext_path if fulltext_path.is_file() else None,
            raw_path=self._raw_path_from_meta(entry_dir, meta),
            meta=meta,
        )

    def get_or_fetch(
        self,
        url: str,
        *,
        doi: str | None = None,
        run_id: str = "",
        source_kind: str = "secondary",
    ) -> CachedSource:
        """Return a cached entry, fetching and extracting text if needed.

        Parameters
        ----------
        source_kind:
            ``"secondary"`` (a paper/article about the topic) or
            ``"primary"`` (the primary text itself — book, archival
            document). Recorded in metadata only; fetch/extraction logic
            is the same for both.
        """
        cached = self.lookup(url, doi)
        if cached is not None:
            return cached

        key = _cache_key(url, doi)
        entry_dir = self.sources_dir / key

        err = check_url_ssrf(url)
        if err:
            return CachedSource(key=key, url=url, success=False, error=err)
        entry_dir.mkdir(parents=True, exist_ok=True)

        try:
            is_pdf, raw_bytes, content_type = self._download(url)
        except Exception as exc:  # noqa: BLE001
            logger.warning("SourceCache: fetch failed for %s: %s", url, exc)
            return CachedSource(key=key, url=url, success=False, error=str(exc))

        raw_path: Path
        fulltext = ""
        title = ""
        extracted_ok = False

        if is_pdf:
            raw_path = entry_dir / "raw.pdf"
            raw_path.write_bytes(raw_bytes)
            content = PDFExtractor().extract(raw_path)
            if content.success and content.has_content:
                fulltext = content.text
                title = content.title
                extracted_ok = True
        else:
            raw_path = entry_dir / "raw.html"
            raw_path.write_bytes(raw_bytes)
            # Extract from the bytes already downloaded (and saved above)
            # instead of fetching the page a second time, which could also
            # return a different snapshot than the one stored as raw.html.
            markdown, title = _html_to_text(raw_bytes, content_type)
            if len(markdown.strip()) > 50:
                fulltext = markdown
                extracted_ok = True

        if not extracted_ok:
            return CachedSource(
                key=key, url=url, success=False,
                error="fetched but text extraction produced no usable content",
                raw_path=raw_path,
            )

        if len(fulltext) > _MAX_TEXT_CHARS:
            fulltext = fulltext[:_MAX_TEXT_CHARS] + "\n\n[... truncated]"

        fulltext_path = entry_dir / "fulltext.txt"
        self._atomic_write_text(fulltext_path, fulltext)

        sha256 = hashlib.sha256(fulltext.encode("utf-8")).hexdigest()
        meta = {
            "key": key,
            "url": url,
            "doi": doi or "",
            "title": title,
            "content_type": content_type,
            "source_kind": source_kind,
            "sha256": sha256,
            "fetched_by_run": run_id,
        }
        self._atomic_write_text(entry_dir / "meta.json", json.dumps(meta, indent=2))
        self._append_index(key, meta)

        return CachedSource(
            key=key, url=url, success=True, cache_hit=False,
            fulltext_path=fulltext_path, raw_path=raw_path, meta=meta,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _download(self, url: str) -> tuple[bool, bytes, str]:
        # SSRF note: the URL and every redirect hop are checked before the
        # request, but urllib resolves DNS again when it connects, so a host
        # that changes its answer between the two (DNS rebinding) is not
        # caught. Closing that needs the connection pinned to the checked IP.
        req = Request(url, headers={"User-Agent": _USER_AGENT})
        opener = build_opener(_SSRFSafeRedirectHandler)
        resp = opener.open(req, timeout=30)  # noqa: S310
        content_type = resp.headers.get("Content-Type", "")
        declared = resp.headers.get("Content-Length", "")
        if declared.isdigit() and int(declared) > _MAX_DOWNLOAD_BYTES:
            raise ValueError(
                f"download too large ({declared} bytes > {_MAX_DOWNLOAD_BYTES})"
            )
        deadline = time.monotonic() + _DOWNLOAD_DEADLINE_SEC
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = resp.read(64 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_DOWNLOAD_BYTES:
                raise ValueError(f"download exceeds {_MAX_DOWNLOAD_BYTES} bytes")
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"download exceeded {_DOWNLOAD_DEADLINE_SEC:.0f}s wall-clock limit"
                )
            chunks.append(chunk)
        data = b"".join(chunks)
        is_pdf = "pdf" in content_type.lower() or url.lower().split("?", 1)[0].endswith(".pdf")
        return is_pdf, data, content_type

    def _raw_path_from_meta(self, entry_dir: Path, meta: dict[str, Any]) -> Path | None:
        for name in ("raw.pdf", "raw.html"):
            candidate = entry_dir / name
            if candidate.is_file():
                return candidate
        return None

    @staticmethod
    def _atomic_write_text(path: Path, text: str) -> None:
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=path.suffix)
        try:
            with open(fd, "w", encoding="utf-8") as f:
                f.write(text)
            Path(tmp_name).replace(path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def _append_index(self, key: str, meta: dict[str, Any]) -> None:
        line = json.dumps({"key": key, **meta}) + "\n"
        try:
            with open(self._index_path, "a", encoding="utf-8") as f:
                f.write(line)
        except OSError:
            logger.debug("SourceCache: failed to append index entry for %s", key, exc_info=True)
