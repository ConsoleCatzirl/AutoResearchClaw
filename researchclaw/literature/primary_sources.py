"""Primary-source discovery: Project Gutenberg first, Internet Archive as fallback.

Both backends index *public-domain* texts, which skew heavily toward
pre-1970 works. The search is therefore only triggered when the caller's
``year_min`` (the same lower bound passed to ``search_papers``; 0 =
unrestricted) reaches back before ``PRIMARY_SOURCE_YEAR_THRESHOLD``. Once
triggered, no year filter is applied to either backend. Internet Archive is
only consulted when Gutenberg returns nothing — Gutenberg's curated catalog
is the higher-precision source, and this keeps the external request count
down.

Public API
----------
- ``search_primary_sources(query, year_min, limit)`` → ``list[Paper]``
"""

from __future__ import annotations

import logging

from researchclaw.literature.archive_client import search_archive
from researchclaw.literature.gutenberg_client import search_gutenberg
from researchclaw.literature.models import Paper

logger = logging.getLogger(__name__)

PRIMARY_SOURCE_YEAR_THRESHOLD = 1970


def search_primary_sources(
    query: str,
    *,
    year_min: int = 0,
    limit: int = 3,
) -> list[Paper]:
    """Search Gutenberg; fall back to Internet Archive only if it finds nothing.

    Returns ``[]`` without any request when *year_min* is at or after
    ``PRIMARY_SOURCE_YEAR_THRESHOLD``. A backend that raises is treated the
    same as one that returns no results, so a Gutenberg outage still lets
    Internet Archive answer.
    """
    if year_min >= PRIMARY_SOURCE_YEAR_THRESHOLD:
        return []
    try:
        results = search_gutenberg(query, limit=limit)
    except Exception:  # noqa: BLE001
        logger.debug("Gutenberg search failed for %r", query, exc_info=True)
        results = []
    if results:
        return results
    return search_archive(query, limit=limit)
