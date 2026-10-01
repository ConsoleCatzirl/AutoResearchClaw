"""Stage 5 (LITERATURE_SCREEN): relevance-ranked backfill, widen pass, preserve_seeds, diagnostics."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch


class _FakeLLMResponse:
    def __init__(self, content: str) -> None:
        self.content = content
        self.model = "fake-model"
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.finish_reason = "stop"
        self.truncated = False
        self.raw: dict[str, Any] = {}


class _FakeLLMClient:
    def __init__(self, content: str) -> None:
        self._content = content
        self.config = type("Cfg", (), {"base_url": "http://fake", "api_key": "k"})()

    def chat(self, *_args: Any, **_kwargs: Any) -> _FakeLLMResponse:
        return _FakeLLMResponse(self._content)


def _make_minimal_config(tmp_path: Any) -> Any:
    from researchclaw.config import RCConfig
    data = {
        "project": {"name": "rc-test", "mode": "docs-first"},
        "research": {
            "topic": "test topic for stage 3",
            "domains": ["ml"],
            "daily_paper_count": 2,
            "quality_threshold": 8.2,
        },
        "runtime": {"timezone": "UTC"},
        "notifications": {"channel": "local"},
        "knowledge_base": {"backend": "markdown", "root": str(tmp_path / "kb")},
        "openclaw_bridge": {"use_memory": True, "use_message": True},
        "llm": {
            "provider": "openai-compatible",
            "base_url": "http://localhost:1234/v1",
            "api_key_env": "RC_TEST_KEY",
            "api_key": "inline-test-key",
            "primary_model": "fake-model",
            "fallback_models": [],
        },
        "security": {"hitl_required_stages": [5, 9, 20]},
        "experiment": {"mode": "sandbox"},
    }
    return RCConfig.from_dict(data, project_root=tmp_path, check_paths=False)


class TestLiteratureScreenBackfillFraction:
    """The backfill fallback (Stage 5, when the LLM+widen pass still leaves
    the shortlist under target) only draws from filtered_rows with
    keyword_overlap >= 2, and never backfills past
    max_backfill_fraction * target — an honest smaller shortlist
    (shortlist_below_target: true) is preferred over further diluting
    relevance."""

    def _setup(self, tmp_path: Any, *, n_weak: int, n_strong: int) -> Any:
        """n_weak candidates get overlap==1 (single generic word), n_strong
        get overlap>=2 — both share nothing with the LLM's own accepted
        shortlist so they're all backfill candidates."""
        from researchclaw.adapters import AdapterBundle
        cfg = _make_minimal_config(tmp_path)  # target=25, so small n's are easy to test
        run_dir = tmp_path / "run"
        s4 = run_dir / "stage-04"
        s4.mkdir(parents=True)
        rows = []
        for i in range(n_weak):
            rows.append({"title": f"Weak {i}", "abstract": "test", "year": 2020})
        for i in range(n_strong):
            rows.append({
                "title": f"Strong {i}",
                "abstract": "test topic stage 5 research relevant",
                "year": 2020,
            })
        (s4 / "candidates.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8",
        )
        stage_dir = run_dir / "stage-05"
        stage_dir.mkdir()
        return cfg, run_dir, stage_dir, AdapterBundle()

    def test_backfill_only_uses_keyword_overlap_at_least_2(
        self, tmp_path: Any,
    ) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_literature_screen,
        )
        # topic is "test topic for stage 5" -> keywords include test/topic/stage
        # "Weak N" + abstract "test" -> overlap==1; "Strong N" + longer abstract
        # sharing multiple topic words -> overlap>=2.
        cfg, run_dir, stage_dir, adapters = self._setup(
            tmp_path, n_weak=10, n_strong=10,
        )
        llm = _FakeLLMClient(json.dumps({"shortlist": [{"title": "Accepted Dummy Paper", "abstract": "x"}]}))
        with patch(
            "researchclaw.literature.search.search_papers_multi_query",
            return_value=[],
        ):
            result = _execute_literature_screen(stage_dir, run_dir, cfg, adapters, llm=llm)

        shortlist_lines = (stage_dir / "shortlist.jsonl").read_text(encoding="utf-8").strip().splitlines()
        shortlist = [json.loads(l) for l in shortlist_lines if l.strip()]
        titles = {s["title"] for s in shortlist}
        assert not any(t.startswith("Weak") for t in titles), (
            "overlap==1 candidates must never be used for backfill"
        )
        assert result.status.name == "DONE"

    def test_backfill_capped_at_max_fraction_and_flags_below_target(
        self, tmp_path: Any,
    ) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_literature_screen,
        )
        # Only 2 strong (relevant) candidates available, target=25,
        # max_backfill_fraction=0.4 -> cap = round(25*0.4) = 10. With only 2
        # eligible, backfill maxes at 2 (below both the cap and the target),
        # so the shortlist should end up below target and flagged honestly.
        cfg, run_dir, stage_dir, adapters = self._setup(
            tmp_path, n_weak=20, n_strong=2,
        )
        llm = _FakeLLMClient(json.dumps({"shortlist": [{"title": "Accepted Dummy Paper", "abstract": "x"}]}))
        with patch(
            "researchclaw.literature.search.search_papers_multi_query",
            return_value=[],
        ):
            _execute_literature_screen(stage_dir, run_dir, cfg, adapters, llm=llm)

        meta = json.loads((stage_dir / "screen_meta.json").read_text(encoding="utf-8"))
        assert meta["shortlist_below_target"] is True
        assert meta["backfilled_count"] <= 2

    def test_undersized_shortlist_never_backfilled_past_fraction_cap(
        self, tmp_path: Any,
    ) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_literature_screen,
        )
        # Plenty of strong candidates available (30) but the fraction cap
        # (round(25*0.4)=10) must still bound backfill, even though enough
        # relevant candidates exist to fill the full target.
        cfg, run_dir, stage_dir, adapters = self._setup(
            tmp_path, n_weak=0, n_strong=30,
        )
        llm = _FakeLLMClient(json.dumps({"shortlist": [{"title": "Accepted Dummy Paper", "abstract": "x"}]}))
        with patch(
            "researchclaw.literature.search.search_papers_multi_query",
            return_value=[],
        ):
            _execute_literature_screen(stage_dir, run_dir, cfg, adapters, llm=llm)

        meta = json.loads((stage_dir / "screen_meta.json").read_text(encoding="utf-8"))
        assert meta["backfilled_count"] <= 10
        assert meta["shortlist_below_target"] is True


class _SequencedFakeLLMClient:
    """Returns each entry in `contents` in order across successive chat()
    calls — the last entry repeats if chat() is called more times than
    len(contents). Used to test the widen pass's second, focused screen
    call getting a different response than the first strict screen."""

    def __init__(self, contents: list[str]) -> None:
        self._contents = contents
        self.config = type("Cfg", (), {"base_url": "http://fake", "api_key": "k"})()
        self.call_count = 0

    def chat(self, *_args: Any, **_kwargs: Any) -> Any:
        idx = min(self.call_count, len(self._contents) - 1)
        self.call_count += 1
        return _FakeLLMResponse(self._contents[idx])


class TestLiteratureScreenWiden:
    """When the strict LLM screen returns a non-empty but too-thin
    shortlist, Stage 5 attempts exactly one widen-and-re-search pass
    (broadened queries, relaxed year_min) before falling back to backfill."""

    def _setup(self, tmp_path: Any) -> Any:
        from researchclaw.adapters import AdapterBundle
        cfg = _make_minimal_config(tmp_path)  # target=15
        run_dir = tmp_path / "run"
        s3 = run_dir / "stage-03"
        s3.mkdir(parents=True)
        (s3 / "queries.json").write_text(
            json.dumps({"queries": ["original query one", "original query two"], "year_min": 2020}),
            encoding="utf-8",
        )
        s4 = run_dir / "stage-04"
        s4.mkdir()
        # Only 3 candidates total -> strict screen can accept at most 3,
        # well under target=25, so the widen pass must trigger.
        rows = [
            {"title": f"Sparse Paper {i}", "abstract": "test topic stage 5", "year": 2020}
            for i in range(3)
        ]
        (s4 / "candidates.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8",
        )
        stage_dir = run_dir / "stage-05"
        stage_dir.mkdir()
        return cfg, run_dir, stage_dir, AdapterBundle(), rows

    def test_widen_triggers_and_merges_new_candidates(self, tmp_path: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_literature_screen,
        )
        from researchclaw.literature.models import Author, Paper
        cfg, run_dir, stage_dir, adapters, rows = self._setup(tmp_path)

        strict_payload = json.dumps({"shortlist": rows})
        widen_screen_payload = json.dumps({
            "shortlist": [{"title": "Widened Paper", "abstract": "found via widen"}]
        })
        llm = _SequencedFakeLLMClient([strict_payload, widen_screen_payload])

        widened_paper = Paper(
            paper_id="widened-1", title="Widened Paper",
            authors=(Author(name="Someone"),), abstract="found via widen",
            year=2021, source="openalex",
        )
        with patch(
            "researchclaw.literature.search.search_papers_multi_query",
            return_value=[widened_paper],
        ) as mock_search:
            _execute_literature_screen(stage_dir, run_dir, cfg, adapters, llm=llm)

        assert mock_search.called
        widen_meta = json.loads(
            (stage_dir / "widen_meta.json").read_text(encoding="utf-8")
        )
        assert widen_meta["triggered"] is True
        assert widen_meta["widened_year_min"] == 0  # relaxed from 2020

        shortlist_lines = (stage_dir / "shortlist.jsonl").read_text(encoding="utf-8").strip().splitlines()
        shortlist = [json.loads(l) for l in shortlist_lines if l.strip()]
        titles = {s["title"] for s in shortlist}
        assert "Widened Paper" in titles

    def test_widen_not_triggered_when_shortlist_already_meets_target(
        self, tmp_path: Any,
    ) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_literature_screen,
        )
        cfg, run_dir, stage_dir, adapters, _rows = self._setup(tmp_path)
        # Strict screen accepts 25 (== target) -> no widen needed.
        full_rows = [
            {"title": f"Full Paper {i}", "abstract": "test topic stage 5", "year": 2020}
            for i in range(25)
        ]
        llm = _FakeLLMClient(json.dumps({"shortlist": full_rows}))

        with patch(
            "researchclaw.literature.search.search_papers_multi_query",
        ) as mock_search:
            _execute_literature_screen(stage_dir, run_dir, cfg, adapters, llm=llm)

        mock_search.assert_not_called()
        assert not (stage_dir / "widen_meta.json").exists()


class TestPreserveSeeds:
    def test_seed_papers_are_added_to_shortlist_regardless_of_screener(
        self, tmp_path: Any
    ) -> None:
        import dataclasses

        from researchclaw.adapters import AdapterBundle
        from researchclaw.config import LiteratureFiltersConfig
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_literature_screen,
        )

        seeds = tmp_path / "seeds.yaml"
        seeds.write_text(
            "seeds:\n"
            "  - id: kant1781\n    title: Critique of Pure Reason\n    year: 1781\n"
            "    relevance: grounds the thesis\n    url: https://example.org/kant.txt\n",
            encoding="utf-8",
        )
        cfg = _make_minimal_config(tmp_path)
        cfg = dataclasses.replace(
            cfg,
            literature_filters=LiteratureFiltersConfig(
                seed_file=str(seeds), preserve_seeds=True
            ),
        )
        run_dir = tmp_path / "run"
        (run_dir / "stage-04").mkdir(parents=True)
        (run_dir / "stage-04" / "candidates.jsonl").write_text(
            json.dumps({"title": "Some Paper", "abstract": "test topic stage", "year": 2020})
            + "\n",
            encoding="utf-8",
        )
        stage_dir = run_dir / "stage-05"
        stage_dir.mkdir()
        llm = _FakeLLMClient(json.dumps({"shortlist": [{"title": "Some Paper", "abstract": "x"}]}))
        with patch(
            "researchclaw.literature.search.search_papers_multi_query", return_value=[]
        ):
            _execute_literature_screen(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        rows = [
            json.loads(line)
            for line in (stage_dir / "shortlist.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        seed = next(r for r in rows if r["title"] == "Critique of Pure Reason")
        assert seed["source"] == "seed_preserved"
        assert seed["cite_key"] == "kant1781"
        assert seed["url"] == "https://example.org/kant.txt"
        assert seed["abstract_is_real"] is False

    def test_disabled_by_default(self, tmp_path: Any) -> None:
        from researchclaw.adapters import AdapterBundle
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_literature_screen,
        )

        cfg = _make_minimal_config(tmp_path)
        run_dir = tmp_path / "run"
        (run_dir / "stage-04").mkdir(parents=True)
        (run_dir / "stage-04" / "candidates.jsonl").write_text(
            json.dumps({"title": "Some Paper", "abstract": "test topic stage", "year": 2020})
            + "\n",
            encoding="utf-8",
        )
        stage_dir = run_dir / "stage-05"
        stage_dir.mkdir()
        llm = _FakeLLMClient(json.dumps({"shortlist": [{"title": "Some Paper", "abstract": "x"}]}))
        with patch(
            "researchclaw.literature.search.search_papers_multi_query", return_value=[]
        ):
            _execute_literature_screen(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)
        text = (stage_dir / "shortlist.jsonl").read_text(encoding="utf-8")
        assert "seed_preserved" not in text


class TestScreenDiagnostics:
    def test_response_and_meta_persisted(self, tmp_path: Any) -> None:
        from researchclaw.adapters import AdapterBundle
        from researchclaw.pipeline.stage_impls._literature import _execute_literature_screen

        cfg = _make_minimal_config(tmp_path)
        run_dir = tmp_path / "run"
        (run_dir / "stage-04").mkdir(parents=True)
        (run_dir / "stage-04" / "candidates.jsonl").write_text(
            json.dumps({"title": "Some Paper", "abstract": "test topic stage", "year": 2020}) + "\n",
            encoding="utf-8",
        )
        stage_dir = run_dir / "stage-05"
        stage_dir.mkdir()
        payload = json.dumps({"shortlist": [{"title": "Some Paper", "abstract": "x"}]})
        with patch("researchclaw.literature.search.search_papers_multi_query", return_value=[]):
            result = _execute_literature_screen(
                stage_dir, run_dir, cfg, AdapterBundle(), llm=_FakeLLMClient(payload)
            )

        assert (stage_dir / "screen_response.raw.txt").read_text(encoding="utf-8") == payload
        meta = json.loads((stage_dir / "screen_response.meta.json").read_text(encoding="utf-8"))
        assert meta["json_parse_ok"] is True and meta["shortlist_length"] == 1
        summary = json.loads((stage_dir / "screen_meta.json").read_text(encoding="utf-8"))
        assert summary["outcome"] == "ok" and summary["widen_pass_triggered"] is True
        assert "screen_meta.json" in result.artifacts
