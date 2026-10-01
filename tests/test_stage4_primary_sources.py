# pyright: reportPrivateUsage=false
"""Stage 4 injects Gutenberg/Internet Archive candidates only when the
resolved year_min reaches back before the public-domain cutoff."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from researchclaw.adapters import AdapterBundle
from researchclaw.config import RCConfig
from researchclaw.literature.models import Author, Paper
from researchclaw.pipeline.stage_impls._literature import _execute_literature_collect


def _config(tmp_path: Path) -> RCConfig:
    data = {
        "project": {"name": "rc-test", "mode": "docs-first"},
        "research": {"topic": "critique of pure reason", "domains": [], "daily_paper_count": 2,
                     "quality_threshold": 8.2},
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
    # Keep the web-search augmentation (real network) out of these tests.
    return dataclasses.replace(cfg, web_search=dataclasses.replace(cfg.web_search, enabled=False))


def _run(tmp_path: Path, year_min: Any) -> tuple[list[dict[str, Any]], list[Any]]:
    run_dir = tmp_path / "run"
    (run_dir / "stage-03").mkdir(parents=True)
    (run_dir / "stage-03" / "queries.json").write_text(
        json.dumps({"queries": ["critique of pure reason"], "year_min": year_min}),
        encoding="utf-8",
    )
    stage_dir = run_dir / "stage-04"
    stage_dir.mkdir()
    primary = [Paper(
        paper_id="gutenberg-4280", title="Critique of Pure Reason",
        authors=(Author(name="Kant, Immanuel"),),
        url="https://gutenberg.org/files/4280/4280-0.txt", source="gutenberg",
    )]
    with patch(
        "researchclaw.pipeline.stage_impls._literature.search_primary_sources",
        return_value=primary,
    ) as mock_primary, patch(
        "researchclaw.literature.search.search_papers_multi_query", return_value=[],
    ):
        _execute_literature_collect(stage_dir, run_dir, _config(tmp_path), AdapterBundle(), llm=None)
    # A total failure writes no candidates.jsonl (the stage fails instead).
    cand = stage_dir / "candidates.jsonl"
    text = cand.read_text(encoding="utf-8") if cand.exists() else ""
    return [json.loads(line) for line in text.splitlines() if line.strip()], mock_primary.call_args_list


def test_old_year_min_injects_primary_sources(tmp_path: Path) -> None:
    rows, calls = _run(tmp_path, 1800)
    primary = [r for r in rows if r.get("source") == "gutenberg"]
    assert len(primary) == 1 and primary[0]["source_kind"] == "primary"
    assert calls[0].kwargs["year_min"] == 1800


def test_unrestricted_year_min_injects_primary_sources(tmp_path: Path) -> None:
    rows, _ = _run(tmp_path, 0)
    assert any(r.get("source") == "gutenberg" for r in rows)


def test_modern_year_min_skips_primary_sources(tmp_path: Path) -> None:
    rows, calls = _run(tmp_path, 2020)
    assert not any(r.get("source") == "gutenberg" for r in rows)
    assert calls == []
