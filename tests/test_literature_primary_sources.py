"""Tests for the year_min-gated Gutenberg→Internet Archive primary-source search."""

from __future__ import annotations

from unittest.mock import patch

from researchclaw.literature import primary_sources
from researchclaw.literature.models import Paper


def _paper(src: str) -> Paper:
    return Paper(paper_id=f"{src}-1", title=src, authors=(), year=0, source=src)


class TestSearchPrimarySources:
    def test_archive_not_called_when_gutenberg_has_results(self) -> None:
        with patch.object(
            primary_sources, "search_gutenberg", return_value=[_paper("gutenberg")]
        ) as g, patch.object(primary_sources, "search_archive") as a:
            results = primary_sources.search_primary_sources("q")
        assert [p.source for p in results] == ["gutenberg"]
        a.assert_not_called()

    def test_archive_used_when_gutenberg_empty(self) -> None:
        with patch.object(primary_sources, "search_gutenberg", return_value=[]), patch.object(
            primary_sources, "search_archive", return_value=[_paper("archive_org")]
        ) as a:
            results = primary_sources.search_primary_sources("q")
        assert [p.source for p in results] == ["archive_org"]

    def test_archive_used_when_gutenberg_raises(self) -> None:
        with patch.object(
            primary_sources, "search_gutenberg", side_effect=RuntimeError("down")
        ), patch.object(
            primary_sources, "search_archive", return_value=[_paper("archive_org")]
        ):
            assert len(primary_sources.search_primary_sources("q")) == 1

    def test_year_min_at_or_after_cutoff_skips_both_backends(self) -> None:
        with patch.object(primary_sources, "search_gutenberg") as g, patch.object(
            primary_sources, "search_archive"
        ) as a:
            assert primary_sources.search_primary_sources("q", year_min=1970) == []
            assert primary_sources.search_primary_sources("q", year_min=2010) == []
        g.assert_not_called()
        a.assert_not_called()

    def test_year_min_below_cutoff_or_unset_still_searches(self) -> None:
        for ym in (0, 1850, 1969):
            with patch.object(
                primary_sources, "search_gutenberg", return_value=[_paper("gutenberg")]
            ) as g:
                assert primary_sources.search_primary_sources("q", year_min=ym)
            g.assert_called_once()
