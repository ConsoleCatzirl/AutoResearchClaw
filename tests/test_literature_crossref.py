# pyright: reportPrivateUsage=false
"""CrossRef backend: response parsing, query construction, search dispatch."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

from researchclaw.literature import crossref_client
from researchclaw.literature.crossref_client import _parse_crossref_work, search_crossref
from researchclaw.literature.models import Paper
from researchclaw.literature.search import _dicts_to_papers, _papers_to_dicts, search_papers

_ITEM: dict[str, Any] = {
    "DOI": "10.1000/xyz123",
    "title": ["On the <i>Critique</i> of Pure Reason"],
    "author": [
        {"given": "Immanuel", "family": "Kant", "affiliation": [{"name": "Königsberg"}]},
        {"name": "Anonymous Collective"},
        {"given": "", "family": ""},
    ],
    "issued": {"date-parts": [[1781, 5]]},
    "container-title": ["Journal of Philosophy"],
    "abstract": "<jats:p>An  abstract\nwith   markup.</jats:p>",
    "is-referenced-by-count": 42,
    "subject": ["Philosophy", " ", "History"],
}


class TestParseCrossrefWork:
    def test_maps_fields(self) -> None:
        p = _parse_crossref_work(_ITEM)
        assert p.doi == "10.1000/xyz123"
        assert p.paper_id == "crossref-10.1000/xyz123"
        assert p.title == "On the Critique of Pure Reason"
        assert p.year == 1781
        assert p.venue == "Journal of Philosophy"
        assert p.citation_count == 42
        assert p.url == "https://doi.org/10.1000/xyz123"
        assert p.source == "crossref"
        assert p.abstract == "An abstract with markup."
        assert p.categories == ("Philosophy", "History")

    def test_authors_skip_empty_and_fall_back_to_name(self) -> None:
        p = _parse_crossref_work(_ITEM)
        assert [a.name for a in p.authors] == ["Immanuel Kant", "Anonymous Collective"]
        assert p.authors[0].affiliation == "Königsberg"

    def test_year_falls_back_to_print_date(self) -> None:
        p = _parse_crossref_work({"DOI": "10.1/a", "title": ["T"], "published-print": {"date-parts": [[1999]]}})
        assert p.year == 1999

    def test_implausible_year_rejected(self) -> None:
        p = _parse_crossref_work({"DOI": "10.1/a", "title": ["T"], "issued": {"date-parts": [[12]]}})
        assert p.year == 0


class TestSearchCrossref:
    def test_builds_query_and_parses(self) -> None:
        seen: dict[str, str] = {}

        def fake_request(url: str, email: str) -> dict[str, Any]:
            seen["url"] = url
            return {"message": {"items": [_ITEM, {"DOI": "10.1/bad", "title": ["Ok"]}]}}

        with patch.object(crossref_client, "_request_with_retry", side_effect=fake_request):
            papers = search_crossref("kant epistemology", limit=500, year_min=1900)

        assert len(papers) == 2
        assert "query=kant+epistemology" in seen["url"]
        assert "rows=100" in seen["url"]  # capped
        assert "filter=from-pub-date%3A1900" in seen["url"]

    def test_network_failure_returns_empty(self) -> None:
        with patch.object(crossref_client, "_request_with_retry", return_value=None):
            assert search_crossref("anything") == []


class TestSearchPapersDispatch:
    def test_crossref_is_dispatched_by_default(self, tmp_path: Path) -> None:
        paper = Paper(paper_id="c1", title="Crossref Hit", doi="10.1/c1", source="crossref")
        with (
            patch("researchclaw.literature.search.search_openalex", return_value=[]),
            patch("researchclaw.literature.search.search_crossref", return_value=[paper]) as cr,
            patch("researchclaw.literature.search.search_semantic_scholar", return_value=[]),
            patch("researchclaw.literature.search.search_arxiv", return_value=[]),
            patch("researchclaw.literature.cache._DEFAULT_CACHE_DIR", tmp_path),
            patch("time.sleep"),
        ):
            papers = search_papers("query", limit=5)
        assert cr.called
        assert [p.title for p in papers] == ["Crossref Hit"]

    def test_categories_survive_cache_roundtrip(self) -> None:
        paper = Paper(paper_id="c1", title="T", categories=("Philosophy", "History"))
        restored = _dicts_to_papers(_papers_to_dicts([paper]))
        assert restored[0].categories == ("Philosophy", "History")
