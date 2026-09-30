"""Internet Archive primary-source client (via the archive.org Advanced
Search + Metadata APIs).

Complements ``gutenberg_client.py``: Gutenberg's catalog skews toward
well-known, already-digitized literary works. Internet Archive additionally
holds large runs of digitized archival/academic editions — multi-volume
primary-source collections, ecclesiastical/legal record series, out-of-print
monographs — the kind of item a specific citation like "Wilkins' Concilia
III, 314-319" points at. No API key required.

Public API
----------
- ``search_archive(query, limit)`` → ``list[Paper]``

Each result's ``url`` points at the item's OCR plain-text transcript
(the "DjVuTXT" derivative), the same kind of plain-text URL Gutenberg's
``Paper`` objects carry. An item with no DjVuTXT derivative is skipped
rather than returned with an unfetchable URL, since the pipeline's
full-text fetch path has no other way to turn it into text.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from researchclaw.literature.models import Author, Paper
from researchclaw.web._ssrf import check_url_ssrf

logger = logging.getLogger(__name__)

_SEARCH_URL = "https://archive.org/advancedsearch.php"
_METADATA_URL = "https://archive.org/metadata"
_TIMEOUT_SEC = 20
_USER_AGENT = "ResearchClaw/0.5 (Academic Research Bot)"
_TEXT_FORMATS = ("DjVuTXT",)
_OVERFETCH_CAP = 10  # bound worst-case metadata calls per query


def _get_json(url: str) -> dict[str, Any] | None:
    err = check_url_ssrf(url)
    if err:
        logger.warning("Internet Archive request blocked: %s", err)
        return None
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT_SEC) as resp:  # noqa: S310
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        logger.warning("Internet Archive request failed for %r: %s", url, exc)
        return None


def _fulltext_url(identifier: str) -> str:
    """Return the item's DjVuTXT full-text download URL, or "" if none."""
    meta = _get_json(f"{_METADATA_URL}/{identifier}")
    if not meta:
        return ""
    for f in meta.get("files") or []:
        if f.get("format") in _TEXT_FORMATS:
            name = f.get("name", "")
            if name:
                return f"https://archive.org/download/{identifier}/{name}"
    return ""


def search_archive(query: str, *, limit: int = 5) -> list[Paper]:
    """Search Internet Archive for primary-source texts matching *query*.

    Matches against item titles (mirrors Gutenberg's title/author
    matching), restricted to ``mediatype:texts``. Only items with an OCR
    plain-text (DjVuTXT) derivative are returned — see module docstring.
    """
    q = f"title:({query}) AND mediatype:texts"
    rows = min(limit * 3, _OVERFETCH_CAP)
    params = [
        ("q", q),
        ("fl[]", "identifier"),
        ("fl[]", "title"),
        ("fl[]", "creator"),
        ("fl[]", "year"),
        ("rows", str(rows)),
        ("output", "json"),
    ]
    url = f"{_SEARCH_URL}?{urllib.parse.urlencode(params)}"
    data = _get_json(url)
    if not data:
        return []
    docs = (data.get("response") or {}).get("docs") or []

    results: list[Paper] = []
    for doc in docs:
        if len(results) >= limit:
            break
        identifier = doc.get("identifier", "")
        if not identifier:
            continue
        text_url = _fulltext_url(identifier)
        if not text_url:
            continue
        creator = doc.get("creator", "")
        creator_list = creator if isinstance(creator, list) else [creator]
        authors = tuple(
            Author(name=str(c).strip()) for c in creator_list if c
        )
        try:
            year = int(str(doc.get("year", ""))[:4])
        except ValueError:
            year = 0
        results.append(Paper(
            paper_id=f"archive-{identifier}",
            title=str(doc.get("title", "")).strip(),
            authors=authors,
            year=year,
            abstract="",
            venue="Internet Archive",
            citation_count=0,
            doi="",
            arxiv_id="",
            url=text_url,
            source="archive_org",
        ))
    return results
