"""Stage 5 re-runs carry forward the previous version's accepted shortlist rows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from researchclaw.adapters import AdapterBundle
from researchclaw.config import RCConfig
from researchclaw.pipeline.stage_impls._literature import _execute_literature_screen
from researchclaw.pipeline.stages import StageStatus


class _Resp:
    def __init__(self, content: str) -> None:
        self.content = content
        self.model = "fake"


class _RecordingLLM:
    def __init__(self, shortlist: list[dict[str, Any]]) -> None:
        self._payload = json.dumps({"shortlist": shortlist})
        self.config = type("Cfg", (), {"base_url": "http://fake", "api_key": "k"})()
        self.seen: list[str] = []

    def chat(self, messages: list[dict[str, str]], **_kw: Any) -> _Resp:
        self.seen.append(messages[-1]["content"])
        return _Resp(self._payload)


def _cfg(tmp_path: Path) -> RCConfig:
    return RCConfig.from_dict(
        {
            "project": {"name": "t", "mode": "docs-first"},
            "research": {"topic": "kantian transcendental arguments", "domains": []},
            "runtime": {"timezone": "UTC"},
            "notifications": {"channel": "local"},
            "knowledge_base": {"backend": "markdown", "root": str(tmp_path / "kb")},
            "openclaw_bridge": {},
            "llm": {"provider": "openai-compatible", "base_url": "http://x/v1",
                    "api_key_env": "K", "api_key": "k"},
        },
        project_root=tmp_path, check_paths=False,
    )


def _row(key: str, title: str) -> dict[str, Any]:
    return {"cite_key": key, "title": title, "abstract": "transcendental arguments in kant",
            "year": 2001}


def _setup(tmp_path: Path, previous: list[dict[str, Any]], pool: list[dict[str, Any]]) -> tuple[Path, Path]:
    run_dir = tmp_path / "run"
    (run_dir / "stage-03").mkdir(parents=True)
    (run_dir / "stage-03" / "queries.json").write_text(
        json.dumps({"queries": ["kant"], "year_min": 0}), encoding="utf-8"
    )
    (run_dir / "stage-04").mkdir()
    (run_dir / "stage-04" / "candidates.jsonl").write_text(
        "\n".join(json.dumps(r) for r in pool) + "\n", encoding="utf-8"
    )
    prev = run_dir / "stage-05_v1"
    prev.mkdir()
    (prev / "shortlist.jsonl").write_text(
        "\n".join(json.dumps(r) for r in previous) + "\n", encoding="utf-8"
    )
    stage_dir = run_dir / "stage-05"
    stage_dir.mkdir()
    return run_dir, stage_dir


def _run(tmp_path: Path, run_dir: Path, stage_dir: Path, llm: _RecordingLLM):
    with patch("researchclaw.literature.search.search_papers_multi_query", return_value=[]):
        result = _execute_literature_screen(
            stage_dir, run_dir, _cfg(tmp_path), AdapterBundle(), llm=llm,  # type: ignore[arg-type]
        )
    rows = [
        json.loads(line)
        for line in (stage_dir / "shortlist.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ] if (stage_dir / "shortlist.jsonl").exists() else []
    return result, rows


def test_previous_rows_are_kept_and_only_new_candidates_screened(tmp_path: Path) -> None:
    old = _row("old2000", "Old Accepted Paper")
    new = _row("new2001", "New Candidate Paper")
    run_dir, stage_dir = _setup(tmp_path, [old], [old, new])
    llm = _RecordingLLM([{**new, "relevance_score": 0.9, "quality_score": 0.9, "keep_reason": "ok"}])

    result, rows = _run(tmp_path, run_dir, stage_dir, llm)

    assert result.status == StageStatus.DONE
    assert {r["cite_key"] for r in rows} == {"old2000", "new2001"}
    assert len(llm.seen) == 1
    assert "New Candidate Paper" in llm.seen[0] and "Old Accepted Paper" not in llm.seen[0]


def test_no_llm_call_when_nothing_is_new(tmp_path: Path) -> None:
    old = _row("old2000", "Old Accepted Paper")
    run_dir, stage_dir = _setup(tmp_path, [old], [old])
    llm = _RecordingLLM([])

    result, rows = _run(tmp_path, run_dir, stage_dir, llm)

    assert result.status == StageStatus.DONE
    assert llm.seen == []
    assert [r["cite_key"] for r in rows] == ["old2000"]


def test_rejecting_every_new_candidate_does_not_pause_a_rerun(tmp_path: Path) -> None:
    old = _row("old2000", "Old Accepted Paper")
    # Only one topic keyword in common, so the relevance-ranked backfill
    # (keyword_overlap >= 2) does not pull it in either.
    new = {"cite_key": "new2001", "title": "Unhelpful New Paper",
           "abstract": "about kantian things", "year": 2001}
    run_dir, stage_dir = _setup(tmp_path, [old], [old, new])

    result, rows = _run(tmp_path, run_dir, stage_dir, _RecordingLLM([]))

    assert result.status == StageStatus.DONE
    assert [r["cite_key"] for r in rows] == ["old2000"]


def test_first_run_rejecting_everything_still_pauses(tmp_path: Path) -> None:
    new = _row("new2001", "Unhelpful New Paper")
    run_dir, stage_dir = _setup(tmp_path, [], [new])
    (run_dir / "stage-05_v1" / "shortlist.jsonl").unlink()

    result, _ = _run(tmp_path, run_dir, stage_dir, _RecordingLLM([]))

    assert result.status == StageStatus.PAUSED
