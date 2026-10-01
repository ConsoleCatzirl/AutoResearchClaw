"""Stage 3 (SEARCH_STRATEGY): plan parsing, year_min resolution, fallback surfacing."""

from __future__ import annotations

import json
import textwrap
from typing import Any

import pytest



class TestExtractPlanYearMin:
    """Resolve year_min from a search plan, with date_window fallback."""

    def test_returns_default_when_plan_is_not_a_dict(self) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _extract_plan_year_min,
        )
        assert _extract_plan_year_min(None, default=2020) == 2020
        assert _extract_plan_year_min("not a dict", default=2020) == 2020

    def test_filters_min_year_wins(self) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _extract_plan_year_min,
        )
        plan = {"filters": {"min_year": 2015}, "date_window": "1985-2025"}
        assert _extract_plan_year_min(plan, default=2020) == 2015

    def test_date_window_fallback_when_min_year_absent(self) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _extract_plan_year_min,
        )
        plan = {"date_window": "1985-2025"}
        assert _extract_plan_year_min(plan, default=2020) == 1985

    def test_date_window_accepts_en_dash(self) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _extract_plan_year_min,
        )
        plan = {"date_window": "1980–2025"}  # en-dash
        assert _extract_plan_year_min(plan, default=2020) == 1980

    def test_garbage_date_window_falls_through_to_default(self) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _extract_plan_year_min,
        )
        plan = {"date_window": "since the dawn of time"}
        assert _extract_plan_year_min(plan, default=2020) == 2020

    def test_no_filters_no_date_window_returns_default(self) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _extract_plan_year_min,
        )
        assert _extract_plan_year_min({}, default=2020) == 2020

    def test_non_numeric_min_year_falls_through(self) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _extract_plan_year_min,
        )
        # Garbage min_year: try date_window first, then default
        plan = {"filters": {"min_year": "not a year"}, "date_window": "1990-2025"}
        assert _extract_plan_year_min(plan, default=2020) == 1990

    def test_explicit_null_min_year_means_no_filter(self) -> None:
        """`min_year: null` is a deliberate "no filter" plan (e.g. a
        history-profile paper citing pre-2020 scholarship) and must resolve
        to 0 (unfiltered), not silently fall through to *default*."""
        from researchclaw.pipeline.stage_impls._literature import (
            _extract_plan_year_min,
        )
        plan = {"filters": {"min_year": None}, "date_window": "1985-2025"}
        assert _extract_plan_year_min(plan, default=2020) == 0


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


def _read_queries_meta(stage_dir: Any) -> dict[str, Any]:
    return json.loads((stage_dir / "queries.json").read_text(encoding="utf-8"))


class TestSearchStrategyFallbackSurfacing:
    """Stage 3 must NOT silently use the fallback plan.

    When the LLM response can't be turned into a valid plan, queries.json
    must record `plan_fallback_used: True` and a `fallback_reason` that
    pinpoints which step failed (no LLM, non-JSON response, missing
    search_plan_yaml field, or unparseable YAML).
    """

    @pytest.fixture()
    def setup(self, tmp_path: Any) -> tuple[Any, ...]:
        from researchclaw.adapters import AdapterBundle
        cfg = _make_minimal_config(tmp_path)
        adapters = AdapterBundle()
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        stage_dir = run_dir / "stage-03"
        stage_dir.mkdir()
        return cfg, adapters, stage_dir, run_dir

    def test_no_llm_marked_as_llm_unavailable(self, setup: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_search_strategy,
        )
        cfg, adapters, stage_dir, run_dir = setup
        _execute_search_strategy(stage_dir, run_dir, cfg, adapters, llm=None)
        meta = _read_queries_meta(stage_dir)
        assert meta["plan_fallback_used"] is True
        assert meta["fallback_reason"] == "llm_unavailable"
        assert meta["model_queries_extracted"] is False

    def test_llm_returns_non_json_text(self, setup: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_search_strategy,
        )
        cfg, adapters, stage_dir, run_dir = setup
        llm = _FakeLLMClient(content="this is just plain text, no json")
        _execute_search_strategy(stage_dir, run_dir, cfg, adapters, llm=llm)
        meta = _read_queries_meta(stage_dir)
        assert meta["plan_fallback_used"] is True
        assert "model_plan_parse_failed" in (meta["fallback_reason"] or "")
        assert "response_not_json" in (meta["fallback_reason"] or "")

    def test_llm_returns_json_without_search_plan_yaml_field(
        self, setup: Any
    ) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_search_strategy,
        )
        cfg, adapters, stage_dir, run_dir = setup
        llm = _FakeLLMClient(content=json.dumps({"sources": []}))
        _execute_search_strategy(stage_dir, run_dir, cfg, adapters, llm=llm)
        meta = _read_queries_meta(stage_dir)
        assert meta["plan_fallback_used"] is True
        assert "missing_search_plan_yaml_field" in (meta["fallback_reason"] or "")

    def test_llm_returns_search_plan_yaml_that_is_malformed(
        self, setup: Any
    ) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_search_strategy,
        )
        cfg, adapters, stage_dir, run_dir = setup
        llm = _FakeLLMClient(
            content=json.dumps({"search_plan_yaml": "filters:\n  min_year: [unclosed\n"})
        )
        _execute_search_strategy(stage_dir, run_dir, cfg, adapters, llm=llm)
        meta = _read_queries_meta(stage_dir)
        assert meta["plan_fallback_used"] is True
        assert "search_plan_yaml_invalid" in (meta["fallback_reason"] or "")

    def test_llm_returns_valid_plan_no_fallback(self, setup: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_search_strategy,
        )
        cfg, adapters, stage_dir, run_dir = setup
        valid_plan_yaml = textwrap.dedent(
            """
            topic: test
            search_strategies:
              - name: keyword_core
                queries: ["q1", "q2", "q3"]
            filters:
              min_year: 1980
              language: [en]
            """
        )
        llm = _FakeLLMClient(
            content=json.dumps({"search_plan_yaml": valid_plan_yaml})
        )
        _execute_search_strategy(stage_dir, run_dir, cfg, adapters, llm=llm)
        meta = _read_queries_meta(stage_dir)
        assert meta["plan_fallback_used"] is False
        assert meta["fallback_reason"] is None
        assert meta["model_queries_extracted"] is True
        assert meta["year_min"] == 1980

    def test_llm_plan_with_embedded_colon_in_topic_is_repaired(
        self, setup: Any
    ) -> None:
        """A plain scalar containing a bare ": " (e.g. "type: ignore" inside
        an unquoted topic string) is a recurring LLM quoting mistake that
        used to fall all the way through to the fallback fragment-queries
        path, silently degrading literature quality (seen in a real
        stage-03 run: the LLM's well-targeted search plan was discarded and
        candidate collection fell back to meaningless topic-text fragments).
        _repair_unquoted_colon_scalars must recover the plan instead."""
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_search_strategy,
        )
        cfg, adapters, stage_dir, run_dir = setup
        plan_yaml_with_bad_colon = textwrap.dedent(
            """
            topic: markers (unsafe, type: ignore, TODO, assert, hedges)
            search_strategies:
              - name: mining_software_repositories_suppression
                queries:
                  - "# type: ignore" usage study Python
                  - unsafe block usage study Rust
            filters:
              min_year: 1980
            """
        )
        llm = _FakeLLMClient(
            content=json.dumps({"search_plan_yaml": plan_yaml_with_bad_colon})
        )
        _execute_search_strategy(stage_dir, run_dir, cfg, adapters, llm=llm)
        meta = _read_queries_meta(stage_dir)
        assert meta["plan_fallback_used"] is False
        assert meta["fallback_reason"] is None
        assert meta["model_queries_extracted"] is True
        assert meta["year_min"] == 1980


class TestSearchStrategyResponseCapture:
    """Stage 3 writes `strategy_response.raw.txt` + `.meta.json` whenever
    the LLM is invoked, so silent fallbacks can be diagnosed without
    re-running. Mirrors the stage-5 `screen_response.*` instrumentation.
    """

    @pytest.fixture()
    def setup(self, tmp_path: Any) -> tuple[Any, ...]:
        from researchclaw.adapters import AdapterBundle
        cfg = _make_minimal_config(tmp_path)
        adapters = AdapterBundle()
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        stage_dir = run_dir / "stage-03"
        stage_dir.mkdir()
        return cfg, adapters, stage_dir, run_dir

    def test_raw_content_persisted_verbatim_on_bad_response(
        self, setup: Any
    ) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_search_strategy,
        )
        cfg, adapters, stage_dir, run_dir = setup
        # Real-world failure mode: model emits a YAML-fenced markdown block
        # with no JSON envelope. `_safe_json_loads` rejects it; the raw
        # capture lets the operator see exactly that.
        bad_content = "```yaml\nfilters:\n  min_year: 1980\n```"
        llm = _FakeLLMClient(content=bad_content)
        _execute_search_strategy(stage_dir, run_dir, cfg, adapters, llm=llm)
        raw = (stage_dir / "strategy_response.raw.txt").read_text(encoding="utf-8")
        assert raw == bad_content
        meta = json.loads(
            (stage_dir / "strategy_response.meta.json").read_text(encoding="utf-8")
        )
        assert meta["json_parse_ok"] is False
        assert meta["model_plan_parsed"] is False
        assert meta["plan_parse_error"] == "response_not_json_object"
        assert meta["response_length_chars"] == len(bad_content)
        assert meta["model"] == "fake-model"

    def test_meta_reports_clean_parse_on_good_response(self, setup: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_search_strategy,
        )
        cfg, adapters, stage_dir, run_dir = setup
        valid_plan_yaml = textwrap.dedent(
            """
            topic: test
            search_strategies:
              - name: keyword_core
                queries: ["q1", "q2", "q3"]
            filters:
              min_year: 1980
            """
        )
        llm = _FakeLLMClient(
            content=json.dumps({"search_plan_yaml": valid_plan_yaml})
        )
        _execute_search_strategy(stage_dir, run_dir, cfg, adapters, llm=llm)
        meta = json.loads(
            (stage_dir / "strategy_response.meta.json").read_text(encoding="utf-8")
        )
        assert meta["json_parse_ok"] is True
        assert meta["search_plan_yaml_present"] is True
        assert meta["model_plan_parsed"] is True
        assert meta["plan_parse_error"] is None

    def test_meta_distinguishes_missing_field_from_bad_yaml(
        self, setup: Any
    ) -> None:
        """JSON parsed but `search_plan_yaml` field is missing — meta must
        say `search_plan_yaml_present: False` (not just `json_parse_ok`)."""
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_search_strategy,
        )
        cfg, adapters, stage_dir, run_dir = setup
        llm = _FakeLLMClient(content=json.dumps({"sources": []}))
        _execute_search_strategy(stage_dir, run_dir, cfg, adapters, llm=llm)
        meta = json.loads(
            (stage_dir / "strategy_response.meta.json").read_text(encoding="utf-8")
        )
        assert meta["json_parse_ok"] is True
        assert meta["search_plan_yaml_present"] is False
        assert meta["plan_parse_error"] == "missing_search_plan_yaml_field"
        assert meta["model_plan_parsed"] is False

    def test_no_capture_when_llm_unavailable(self, setup: Any) -> None:
        """Without an LLM there's nothing to capture — meta/raw must not
        be written (would otherwise clutter the run dir with empty files)."""
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_search_strategy,
        )
        cfg, adapters, stage_dir, run_dir = setup
        _execute_search_strategy(stage_dir, run_dir, cfg, adapters, llm=None)
        assert not (stage_dir / "strategy_response.raw.txt").exists()
        assert not (stage_dir / "strategy_response.meta.json").exists()
