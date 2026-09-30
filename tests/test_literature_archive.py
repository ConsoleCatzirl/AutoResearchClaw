# pyright: reportPrivateUsage=false
"""Internet Archive primary-source client."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

from researchclaw.literature import archive_client
from researchclaw.literature.archive_client import search_archive


def _fake_get_json(search_docs: list[dict[str, Any]], files_by_id: dict[str, list[dict[str, str]]]):
    def fake(url: str) -> dict[str, Any] | None:
        if "advancedsearch" in url:
            return {"response": {"docs": search_docs}}
        ident = url.rsplit("/", 1)[-1]
        return {"files": files_by_id.get(ident, [])}
    return fake


def test_returns_items_with_fulltext_and_skips_those_without() -> None:
    docs = [
        {"identifier": "kant-critique", "title": " Critique of Pure Reason ", "creator": ["Kant"], "year": "1781"},
        {"identifier": "scan-only", "title": "Scan Only", "creator": "Nobody", "year": "1900"},
        {"title": "no identifier"},
    ]
    files = {
        "kant-critique": [{"format": "JPEG", "name": "p.jpg"}, {"format": "DjVuTXT", "name": "kant_djvu.txt"}],
        "scan-only": [{"format": "JPEG", "name": "p.jpg"}],
    }
    with patch.object(archive_client, "_get_json", side_effect=_fake_get_json(docs, files)):
        papers = search_archive("critique of pure reason", limit=5)

    assert len(papers) == 1
    p = papers[0]
    assert p.paper_id == "archive-kant-critique"
    assert p.title == "Critique of Pure Reason"
    assert p.year == 1781
    assert p.source == "archive_org"
    assert p.url == "https://archive.org/download/kant-critique/kant_djvu.txt"
    assert [a.name for a in p.authors] == ["Kant"]


def test_limit_bounds_results_and_request_size() -> None:
    docs = [{"identifier": f"i{n}", "title": f"T{n}"} for n in range(6)]
    files = {f"i{n}": [{"format": "DjVuTXT", "name": f"{n}.txt"}] for n in range(6)}
    seen: list[str] = []

    def spy(url: str) -> dict[str, Any] | None:
        seen.append(url)
        return _fake_get_json(docs, files)(url)

    with patch.object(archive_client, "_get_json", side_effect=spy):
        papers = search_archive("q", limit=2)

    assert len(papers) == 2
    assert "rows=6" in seen[0]  # limit * 3 over-fetch, capped at 10


def test_search_failure_returns_empty() -> None:
    with patch.object(archive_client, "_get_json", return_value=None):
        assert search_archive("q") == []


def test_blocked_url_returns_none() -> None:
    with patch.object(archive_client, "check_url_ssrf", return_value="blocked"):
        assert archive_client._get_json("http://169.254.169.254/x") is None
