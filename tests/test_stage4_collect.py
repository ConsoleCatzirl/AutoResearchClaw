"""Stage 4 (LITERATURE_COLLECT): year_min reconciliation, post-collect filters, search wiring."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from researchclaw.literature.models import Paper


class TestResolveCollectYearMin:
    """Stage 4 reconciles year_min from search_plan.yaml vs queries.json.

    The plan is the canonical editable artifact and must win on disagreement
    so post-stage manual edits (or LLM-set filters that didn't make it into
    queries.json) propagate to the OpenAlex/S2/arXiv search.
    """

    def test_no_plan_text_uses_queries_value_silently(self) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _resolve_collect_year_min,
        )
        year_min, warning = _resolve_collect_year_min(None, 2020)
        assert year_min == 2020
        assert warning is None

    def test_empty_plan_text_uses_queries_value_silently(self) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _resolve_collect_year_min,
        )
        year_min, warning = _resolve_collect_year_min("", 2020)
        assert year_min == 2020
        assert warning is None

    def test_plan_min_year_overrides_queries_value(self) -> None:
        """The exact bug from a real run: plan says 1980,
        queries.json says 2020 — plan wins, warning emitted."""
        from researchclaw.pipeline.stage_impls._literature import (
            _resolve_collect_year_min,
        )
        plan_text = "filters:\n  min_year: 1980\n  language: [en]\n"
        year_min, warning = _resolve_collect_year_min(plan_text, 2020)
        assert year_min == 1980
        assert warning is not None
        assert "1980" in warning and "2020" in warning
        assert "canonical" in warning.lower() or "stale" in warning.lower()

    def test_plan_min_year_agreement_no_warning(self) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _resolve_collect_year_min,
        )
        plan_text = "filters:\n  min_year: 2020\n"
        year_min, warning = _resolve_collect_year_min(plan_text, 2020)
        assert year_min == 2020
        assert warning is None

    def test_malformed_plan_yaml_falls_back_to_queries_with_warning(self) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _resolve_collect_year_min,
        )
        plan_text = "filters:\n  min_year: [unclosed\n"
        year_min, warning = _resolve_collect_year_min(plan_text, 2020)
        assert year_min == 2020
        assert warning is not None
        assert "unparseable" in warning.lower()

    def test_plan_without_filters_section_returns_queries_value(self) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _resolve_collect_year_min,
        )
        plan_text = "topic: test\nsearch_strategies: []\n"
        year_min, warning = _resolve_collect_year_min(plan_text, 2020)
        assert year_min == 2020
        assert warning is None

    def test_plan_date_window_lower_bound_also_overrides(self) -> None:
        """Older plan shape using date_window: YYYY-YYYY should also win
        over queries.json if it disagrees."""
        from researchclaw.pipeline.stage_impls._literature import (
            _resolve_collect_year_min,
        )
        plan_text = "date_window: '1985-2025'\n"
        year_min, warning = _resolve_collect_year_min(plan_text, 2020)
        assert year_min == 1985
        assert warning is not None


class TestApplyPostCollectFilters:
    @staticmethod
    def _paper(title: str, abstract: str, cites: int) -> Paper:
        return Paper(
            paper_id=title, title=title, authors=(), year=2020, abstract=abstract,
            citation_count=cites, source="openalex",
        )

    def test_drops_missing_abstract_and_over_cap(self) -> None:
        from researchclaw.config import LiteratureFiltersConfig
        from researchclaw.pipeline.stage_impls._literature import (
            _apply_post_collect_filters,
        )

        papers = [
            self._paper("keep", "has abstract", 10),
            self._paper("no-abstract", "  ", 10),
            self._paper("too-cited", "abstract", 5000),
        ]
        lf = LiteratureFiltersConfig(require_abstract=True, max_citation_count=3000)
        cands, bib, stats = _apply_post_collect_filters(papers, lf)
        assert [c["title"] for c in cands] == ["keep"]
        assert len(bib) == 1
        assert stats["dropped_no_abstract"] == 1
        assert stats["dropped_citation_cap"] == 1

    def test_defaults_keep_everything(self) -> None:
        from researchclaw.config import LiteratureFiltersConfig
        from researchclaw.pipeline.stage_impls._literature import (
            _apply_post_collect_filters,
        )

        papers = [self._paper("a", "", 99999)]
        cands, _bib, stats = _apply_post_collect_filters(
            papers, LiteratureFiltersConfig()
        )
        assert len(cands) == 1 and stats["kept"] == 1


def _collect_config(tmp_path: Path, **filters: Any) -> Any:
    import dataclasses

    from researchclaw.config import LiteratureFiltersConfig, RCConfig

    data = {
        "project": {"name": "rc-test", "mode": "docs-first"},
        "research": {"topic": "kantian transcendental arguments", "domains": [],
                     "daily_paper_count": 2, "quality_threshold": 8.2},
        "runtime": {"timezone": "UTC"},
        "notifications": {"channel": "local"},
        "knowledge_base": {"backend": "markdown", "root": str(tmp_path / "kb")},
        "openclaw_bridge": {"use_memory": True, "use_message": True},
        "llm": {"provider": "openai-compatible", "base_url": "http://localhost:1234/v1",
                "api_key_env": "RC_TEST_KEY", "api_key": "inline-test-key",
                "primary_model": "fake-model", "fallback_models": []},
        "security": {"hitl_required_stages": [5, 9, 20]},
        "experiment": {"mode": "sandbox"},
    }
    cfg = RCConfig.from_dict(data, project_root=tmp_path, check_paths=False)
    return dataclasses.replace(
        cfg,
        web_search=dataclasses.replace(cfg.web_search, enabled=False),
        literature_filters=LiteratureFiltersConfig(**filters),
    )


def _run_collect(tmp_path: Path, cfg: Any, *, plan: str | None, year_min: int, papers: list[Paper]):
    from researchclaw.adapters import AdapterBundle
    from researchclaw.pipeline.stage_impls._literature import _execute_literature_collect

    run_dir = tmp_path / "run"
    s3 = run_dir / "stage-03"
    s3.mkdir(parents=True)
    (s3 / "queries.json").write_text(
        json.dumps({"queries": ["transcendental arguments"], "year_min": year_min}), encoding="utf-8"
    )
    if plan is not None:
        (s3 / "search_plan.yaml").write_text(plan, encoding="utf-8")
    stage_dir = run_dir / "stage-04"
    stage_dir.mkdir()
    with patch(
        "researchclaw.literature.search.search_papers_multi_query", return_value=papers
    ) as mock_search, patch(
        "researchclaw.pipeline.stage_impls._literature.search_primary_sources",
        return_value=[],
    ):
        _execute_literature_collect(stage_dir, run_dir, cfg, AdapterBundle(), llm=None)
    # A total failure writes no candidates.jsonl (the stage fails instead).
    cand = stage_dir / "candidates.jsonl"
    text = cand.read_text(encoding="utf-8") if cand.exists() else ""
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return rows, mock_search


class TestCollectSearchWiring:
    def test_plan_categories_year_and_config_filters_reach_search(self, tmp_path: Path) -> None:
        cfg = _collect_config(tmp_path, openalex_concept_ids=("C138885662",))
        plan = textwrap.dedent(
            """
            arxiv_categories: [cs.CL, " ", q-bio.NC]
            filters:
              min_year: 1990
            """
        )
        _, search = _run_collect(tmp_path, cfg, plan=plan, year_min=2020, papers=[])
        kw = search.call_args.kwargs
        assert kw["arxiv_categories"] == ("cs.CL", "q-bio.NC")
        assert kw["year_min"] == 1990  # plan beats stale queries.json
        assert kw["openalex_concept_ids"] == ("C138885662",)
        assert "sources" in kw and "limit_per_query" in kw

    def test_filters_applied_to_collected_papers(self, tmp_path: Path) -> None:
        cfg = _collect_config(tmp_path, require_abstract=True, max_citation_count=3000)
        papers = [
            Paper(paper_id="a", title="Keep", abstract="x", citation_count=5, source="openalex"),
            Paper(paper_id="b", title="No abstract", abstract="", citation_count=5, source="openalex"),
            Paper(paper_id="c", title="Too cited", abstract="x", citation_count=9999, source="openalex"),
        ]
        rows, _ = _run_collect(tmp_path, cfg, plan=None, year_min=2020, papers=papers)
        assert [r["title"] for r in rows if r["source"] == "openalex"] == ["Keep"]

    def test_null_year_min_in_queries_json_is_unrestricted(self, tmp_path: Path) -> None:
        cfg = _collect_config(tmp_path)
        rows, search = _run_collect(tmp_path, cfg, plan=None, year_min=None, papers=[])  # type: ignore[arg-type]
        assert search.call_args.kwargs["year_min"] == 0

    def test_seed_file_replaces_global_seeds_and_keeps_url(self, tmp_path: Path) -> None:
        seeds = tmp_path / "seeds.yaml"
        seeds.write_text(
            "seeds:\n  - id: kant1781\n    title: Critique of Pure Reason\n"
            "    url: https://example.org/kant.txt\n    keywords: [transcendental]\n",
            encoding="utf-8",
        )
        cfg = _collect_config(tmp_path, seed_file=str(seeds))
        rows, _ = _run_collect(tmp_path, cfg, plan=None, year_min=2020, papers=[])
        seeded = [r for r in rows if r["source"] == "seminal_library"]
        assert [r["cite_key"] for r in seeded] == ["kant1781"]
        assert seeded[0]["url"] == "https://example.org/kant.txt"
