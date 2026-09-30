"""Project Gutenberg primary-source client (via the Gutendex API).

Unlike the other clients in this package (arXiv, OpenAlex, CrossRef, PubMed,
Semantic Scholar), which discover *secondary* literature — papers and books
*about* a topic — this client discovers *primary* sources: public-domain
full texts of the works themselves (e.g. Kant's actual writings, not a
commentary on them). Philosophy/history evidence-gathering needs both; see
``domains/profiles/philosophy.yaml`` / ``history.yaml``.

Gutendex (https://gutendex.com) is a free, keyless, community-run REST API
over the Project Gutenberg catalog — no scraping of gutenberg.org itself.

Public API
----------
- ``search_gutenberg(query, limit)`` → ``list[Paper]``

Each result's ``url`` points at the plain-text edition, so the pipeline's
ordinary full-text fetch path used for secondary literature works for
primary texts too.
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

_BASE_URL = "https://gutendex.com/books"
_TIMEOUT_SEC = 20
_USER_AGENT = "ResearchClaw/0.5 (Academic Research Bot)"

# Preference order for which Gutenberg-provided format to use as the
# fetchable full text — plain text is directly usable, no PDF parsing needed.
_FORMAT_PREFERENCE = (
    "text/plain; charset=utf-8",
    "text/plain; charset=us-ascii",
    "text/plain",
)


def _pick_text_url(formats: dict[str, str]) -> str:
    for key in _FORMAT_PREFERENCE:
        if key in formats:
            return formats[key]
    for mime, url in formats.items():
        if mime.startswith("text/plain"):
            return url
    return ""


def search_gutenberg(query: str, *, limit: int = 10) -> list[Paper]:
    """Search Project Gutenberg (via Gutendex) for primary-source texts.

    Parameters
    ----------
    query:
        Free-text search (matched against title and author by Gutendex).
    limit:
        Maximum number of results to return.

    Returns
    -------
    list[Paper]
        Reuses the ``Paper`` model for pipeline compatibility. ``source``
        is ``"gutenberg"``; ``doi`` is always empty (public-domain texts
        have none); ``url`` points at the plain-text edition.
    """
    params = urllib.parse.urlencode({"search": query})
    url = f"{_BASE_URL}/?{params}"
    err = check_url_ssrf(url)
    if err:
        logger.warning("Gutenberg search blocked: %s", err)
        return []

    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT_SEC) as resp:  # noqa: S310
            data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        logger.warning("Gutenberg search failed for %r: %s", query, exc)
        return []

    results: list[Paper] = []
    for entry in (data.get("results") or [])[:limit]:
        formats = entry.get("formats") or {}
        text_url = _pick_text_url(formats)
        if not text_url:
            continue
        authors = tuple(
            Author(name=str(a.get("name", "")).strip())
            for a in (entry.get("authors") or [])
            if a.get("name")
        )
        results.append(Paper(
            paper_id=f"gutenberg-{entry.get('id', '')}",
            title=str(entry.get("title", "")).strip(),
            authors=authors,
            year=0,
            abstract="",
            venue="Project Gutenberg",
            citation_count=0,
            doi="",
            arxiv_id="",
            url=text_url,
            source="gutenberg",
            categories=tuple(str(s) for s in (entry.get("subjects") or [])[:5]),
        ))
    return results
