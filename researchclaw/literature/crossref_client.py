"""CrossRef REST API client.

Uses stdlib ``urllib`` + ``json`` — zero extra dependencies.

CrossRef indexes ~150M scholarly works keyed by DOI, with strong
coverage of journal articles and books across the humanities and
social sciences — areas where OpenAlex has notable gaps (book
monographs, philosophy classics, foreign-language scholarship). It is
the canonical source for DOI metadata.

Public API
----------
- ``search_crossref(query, limit, year_min)`` → ``list[Paper]``

Rate limits:
  - Polite pool (with mailto): ~50 req/sec/IP, higher daily quota
  - Anonymous: lower limits, deprioritized

CrossRef has no API key; the polite-pool email is sent as both a
query parameter (``mailto=``) and a User-Agent component, and is the
only behavior change required to opt into the higher tier.
"""

from __future__ import annotations

import json
import logging
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from researchclaw.literature.models import Author, Paper

logger = logging.getLogger(__name__)

_BASE_URL = "https://api.crossref.org/works"
_POLITE_EMAIL = "researchclaw@users.noreply.github.com"
_MAX_PER_REQUEST = 100  # CrossRef allows up to 1000; 100 is plenty per query
_MAX_RETRIES = 3
_MAX_WAIT_SEC = 60
_TIMEOUT_SEC = 20
_RATE_LIMIT_SEC = 0.05  # polite-pool ~50/sec; we stay well under

_last_request_time: float = 0.0
_rate_lock = threading.Lock()


def search_crossref(
    query: str,
    *,
    limit: int = 20,
    year_min: int = 0,
    email: str = _POLITE_EMAIL,
) -> list[Paper]:
    """Search CrossRef for works matching *query*.

    Parameters
    ----------
    query:
        Free-text search query (matched against title, abstract, author).
    limit:
        Maximum number of results (capped at 100 per request).
    year_min:
        If >0, restrict to works published in this year or later.
    email:
        Polite-pool contact email for the higher rate-limit tier.

    Returns
    -------
    list[Paper]
        Parsed papers.  Empty list on network failure.
    """
    global _last_request_time  # noqa: PLW0603

    with _rate_lock:
        now = time.monotonic()
        elapsed = now - _last_request_time
        if elapsed < _RATE_LIMIT_SEC:
            time.sleep(_RATE_LIMIT_SEC - elapsed)
        _last_request_time = time.monotonic()

    limit = min(limit, _MAX_PER_REQUEST)

    params: dict[str, str] = {
        "query": query,
        "rows": str(limit),
        "mailto": email,
        # Request only the fields we map onto Paper to keep responses small.
        "select": (
            "DOI,title,author,issued,container-title,publisher,"
            "type,abstract,is-referenced-by-count,subject,short-container-title"
        ),
    }
    if year_min > 0:
        params["filter"] = f"from-pub-date:{year_min}"

    url = f"{_BASE_URL}?{urllib.parse.urlencode(params)}"
    data = _request_with_retry(url, email)
    if data is None:
        return []

    message = data.get("message") or {}
    items = message.get("items") or []
    if not isinstance(items, list):
        return []

    papers: list[Paper] = []
    for item in items:
        try:
            papers.append(_parse_crossref_work(item))
        except Exception:  # noqa: BLE001
            logger.debug(
                "Failed to parse CrossRef work: %s",
                item.get("DOI", "?"),
            )
    return papers


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _request_with_retry(url: str, email: str) -> dict[str, Any] | None:
    """GET *url* with exponential back-off retries."""
    for attempt in range(_MAX_RETRIES):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Accept": "application/json",
                    "User-Agent": f"ResearchClaw/1.0 (mailto:{email})",
                },
            )
            with urllib.request.urlopen(req, timeout=_TIMEOUT_SEC) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body)
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait = _MAX_WAIT_SEC
                if retry_after:
                    try:
                        wait = min(float(retry_after), _MAX_WAIT_SEC)
                    except (ValueError, TypeError):
                        wait = 2 ** (attempt + 1)
                else:
                    wait = 2 ** (attempt + 1)
                jitter = random.uniform(0, wait * 0.2)
                logger.warning(
                    "[rate-limit] CrossRef 429 (Retry-After: %s). "
                    "Waiting %.1fs (attempt %d/%d)...",
                    retry_after or "none",
                    wait + jitter,
                    attempt + 1,
                    _MAX_RETRIES,
                )
                time.sleep(wait + jitter)
                continue
            if exc.code in (500, 502, 503, 504):
                wait = min(2 ** attempt, _MAX_WAIT_SEC)
                jitter = random.uniform(0, wait * 0.2)
                logger.warning(
                    "CrossRef HTTP %d. Retry %d/%d in %.0fs...",
                    exc.code, attempt + 1, _MAX_RETRIES, wait + jitter,
                )
                time.sleep(wait + jitter)
                continue
            logger.warning("CrossRef HTTP %d for %s", exc.code, url)
            return None
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            wait = min(2 ** attempt, _MAX_WAIT_SEC)
            jitter = random.uniform(0, wait * 0.2)
            logger.warning(
                "CrossRef request failed (%s). Retry %d/%d in %ds...",
                exc, attempt + 1, _MAX_RETRIES, wait,
            )
            time.sleep(wait + jitter)
    logger.error("CrossRef request exhausted retries for: %s", url)
    return None


_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def _clean_text(value: Any) -> str:
    """Normalize whitespace and strip stray HTML/JATS tags from a string."""
    if not value:
        return ""
    if isinstance(value, list):
        value = " ".join(str(v) for v in value if v)
    text = str(value)
    text = _HTML_TAG_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def _parse_crossref_work(item: dict[str, Any]) -> Paper:
    """Convert a CrossRef ``works`` item to a ``Paper``."""
    # DOI
    doi = str(item.get("DOI") or "").strip()

    # Title: CrossRef titles are arrays — first non-empty wins.
    title_list = item.get("title") or []
    title = _clean_text(title_list[0] if title_list else "")

    # Authors — list of dicts with given/family/affiliation.
    authors_raw = item.get("author") or []
    authors: list[Author] = []
    for a in authors_raw:
        if not isinstance(a, dict):
            continue
        given = str(a.get("given") or "").strip()
        family = str(a.get("family") or "").strip()
        name = f"{given} {family}".strip() or str(a.get("name") or "").strip()
        if not name:
            continue
        affil_list = a.get("affiliation") or []
        affiliation = ""
        if affil_list and isinstance(affil_list, list):
            first = affil_list[0]
            if isinstance(first, dict):
                affiliation = str(first.get("name") or "").strip()
        authors.append(Author(name=name, affiliation=affiliation))

    # Year — issued.date-parts[0][0] is the canonical "published" year for
    # CrossRef. Fall back to "published-print" / "published-online" if absent.
    year = _extract_year(item.get("issued"))
    if not year:
        year = _extract_year(item.get("published-print"))
    if not year:
        year = _extract_year(item.get("published-online"))

    # Venue — container-title is the journal/book name; short-container
    # often holds the abbreviated form which is more compact.
    container = item.get("container-title") or []
    short_container = item.get("short-container-title") or []
    venue = _clean_text(container[0] if container else "")
    if not venue and short_container:
        venue = _clean_text(short_container[0])

    # Abstract (often contains JATS XML tags like <jats:p>).
    abstract = _clean_text(item.get("abstract"))

    # Citation count
    citation_count = int(item.get("is-referenced-by-count") or 0)

    # Subject keywords — CrossRef supplies a list of broad subject areas.
    subjects = item.get("subject") or []
    categories = tuple(
        str(s).strip() for s in subjects if isinstance(s, str) and s.strip()
    ) if isinstance(subjects, list) else ()

    # URL — DOI is canonical.
    url = f"https://doi.org/{doi}" if doi else ""

    # Paper ID — DOI-derived for stability.
    paper_id = f"crossref-{doi}" if doi else f"crossref-{title[:30]}"

    return Paper(
        paper_id=paper_id,
        title=title,
        authors=tuple(authors),
        year=year,
        abstract=abstract,
        venue=venue,
        citation_count=citation_count,
        doi=doi,
        url=url,
        source="crossref",
        categories=categories,
    )


def _extract_year(issued: Any) -> int:
    """Extract a 4-digit year from a CrossRef date-parts structure."""
    if not isinstance(issued, dict):
        return 0
    parts = issued.get("date-parts") or []
    if not isinstance(parts, list) or not parts:
        return 0
    first = parts[0]
    if not isinstance(first, list) or not first:
        return 0
    try:
        y = int(first[0])
    except (TypeError, ValueError):
        return 0
    return y if 1500 <= y <= 2100 else 0
