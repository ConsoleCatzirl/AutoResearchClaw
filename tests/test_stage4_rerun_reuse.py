"""Stage 4 re-runs: reuse candidates and front-load new queries from the stage's own previous version."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch


class TestMergePreviousVersionCandidates:
    """_merge_previous_version_candidates() lets a Stage 4 re-run reuse
    candidates fetched by real API calls in the stage's own previous
    version (snapshotted to stage-04_v{k}/ by auto_version_completed_stage)
    instead of paying to re-fetch them — but only when they still satisfy
    the CURRENT year_min filter, so a deliberately tightened filter isn't
    silently defeated by the reuse path."""

    def test_reuses_candidates_still_valid_under_current_filter(
        self, tmp_path: Any,
    ) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _merge_previous_version_candidates,
        )
        run_dir = tmp_path / "run"
        prev_dir = run_dir / "stage-04_v1"
        prev_dir.mkdir(parents=True)
        prev_candidates = [
            {"title": "Old Paper A", "year": 1990, "cite_key": "a1990old"},
            {"title": "Old Paper B", "year": 2022, "cite_key": "b2022old"},
        ]
        (prev_dir / "candidates.jsonl").write_text(
            "\n".join(json.dumps(c) for c in prev_candidates) + "\n",
            encoding="utf-8",
        )

        candidates: list[dict[str, Any]] = []
        reused = _merge_previous_version_candidates(
            run_dir, candidates, year_min=0,
        )

        assert reused == 2
        assert {c["title"] for c in candidates} == {"Old Paper A", "Old Paper B"}
        assert all(c["reused_from_previous_version"] for c in candidates)

    def test_does_not_reuse_candidates_excluded_by_current_filter(
        self, tmp_path: Any,
    ) -> None:
        """A tightened year_min must not be defeated by reuse — an old
        candidate that fails the current filter stays excluded."""
        from researchclaw.pipeline.stage_impls._literature import (
            _merge_previous_version_candidates,
        )
        run_dir = tmp_path / "run"
        prev_dir = run_dir / "stage-04_v1"
        prev_dir.mkdir(parents=True)
        prev_candidates = [
            {"title": "Too Old Paper", "year": 1990, "cite_key": "old1990"},
            {"title": "Recent Paper", "year": 2022, "cite_key": "recent2022"},
        ]
        (prev_dir / "candidates.jsonl").write_text(
            "\n".join(json.dumps(c) for c in prev_candidates) + "\n",
            encoding="utf-8",
        )

        candidates: list[dict[str, Any]] = []
        reused = _merge_previous_version_candidates(
            run_dir, candidates, year_min=2020,
        )

        assert reused == 1
        assert candidates[0]["title"] == "Recent Paper"

    def test_does_not_duplicate_a_freshly_fetched_candidate(
        self, tmp_path: Any,
    ) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _merge_previous_version_candidates,
        )
        run_dir = tmp_path / "run"
        prev_dir = run_dir / "stage-04_v1"
        prev_dir.mkdir(parents=True)
        (prev_dir / "candidates.jsonl").write_text(
            json.dumps({"title": "Shared Paper", "year": 2021}) + "\n",
            encoding="utf-8",
        )

        candidates: list[dict[str, Any]] = [
            {"title": "Shared Paper", "year": 2021, "source": "fresh_fetch"},
        ]
        reused = _merge_previous_version_candidates(
            run_dir, candidates, year_min=0,
        )

        assert reused == 0
        assert len(candidates) == 1

    def test_noop_when_no_previous_version(self, tmp_path: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _merge_previous_version_candidates,
        )
        run_dir = tmp_path / "run"
        run_dir.mkdir()

        candidates: list[dict[str, Any]] = []
        reused = _merge_previous_version_candidates(
            run_dir, candidates, year_min=0,
        )

        assert reused == 0
        assert candidates == []

    def test_carries_forward_matching_bibtex_entry(self, tmp_path: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _merge_previous_version_candidates,
        )
        run_dir = tmp_path / "run"
        prev_dir = run_dir / "stage-04_v1"
        prev_dir.mkdir(parents=True)
        (prev_dir / "candidates.jsonl").write_text(
            json.dumps(
                {"title": "Cited Paper", "year": 2019, "cite_key": "cited2019"}
            ) + "\n",
            encoding="utf-8",
        )
        (prev_dir / "references.bib").write_text(
            "@article{cited2019,\n  title={Cited Paper},\n  year={2019},\n}\n",
            encoding="utf-8",
        )

        candidates: list[dict[str, Any]] = []
        bibtex_entries: list[str] = []
        reused = _merge_previous_version_candidates(
            run_dir, candidates, year_min=0, bibtex_entries=bibtex_entries,
        )

        assert reused == 1
        assert len(bibtex_entries) == 1
        assert "cited2019" in bibtex_entries[0]


class TestFrontLoadNewQueries:
    def _run(self, tmp_path: Path, queries: list[str], prev_queries: list[str] | None) -> list[str]:
        import dataclasses

        from researchclaw.adapters import AdapterBundle
        from researchclaw.config import RCConfig
        from researchclaw.pipeline.stage_impls._literature import _execute_literature_collect

        cfg = RCConfig.from_dict(
            {
                "project": {"name": "t", "mode": "docs-first"},
                "research": {"topic": "topic", "domains": []},
                "runtime": {"timezone": "UTC"},
                "notifications": {"channel": "local"},
                "knowledge_base": {"backend": "markdown", "root": str(tmp_path / "kb")},
                "openclaw_bridge": {},
                "llm": {"provider": "openai-compatible", "base_url": "http://x/v1",
                        "api_key_env": "K", "api_key": "k"},
            },
            project_root=tmp_path, check_paths=False,
        )
        cfg = dataclasses.replace(cfg, web_search=dataclasses.replace(cfg.web_search, enabled=False))
        run_dir = tmp_path / "run"
        s3 = run_dir / "stage-03"
        s3.mkdir(parents=True)
        (s3 / "queries.json").write_text(
            json.dumps({"queries": queries, "year_min": 2020}), encoding="utf-8"
        )
        if prev_queries is not None:
            prev = run_dir / "stage-04_v1"
            prev.mkdir()
            (prev / "search_meta.json").write_text(
                json.dumps({"queries_used": prev_queries}), encoding="utf-8"
            )
        stage_dir = run_dir / "stage-04"
        stage_dir.mkdir()
        with patch(
            "researchclaw.literature.search.search_papers_multi_query", return_value=[]
        ) as search, patch(
            "researchclaw.pipeline.stage_impls._literature.search_primary_sources",
            return_value=[],
        ):
            _execute_literature_collect(stage_dir, run_dir, cfg, AdapterBundle(), llm=None)
        return list(search.call_args.args[0])

    def test_new_queries_run_first_on_a_rerun(self, tmp_path: Path) -> None:
        ran = self._run(tmp_path, ["old a", "old b", "new c"], prev_queries=["old a", "old b"])
        assert ran[0] == "new c" and set(ran) >= {"old a", "old b", "new c"}

    def test_first_run_keeps_query_order(self, tmp_path: Path) -> None:
        ran = self._run(tmp_path, ["q1", "q2"], prev_queries=None)
        assert ran[:2] == ["q1", "q2"]
