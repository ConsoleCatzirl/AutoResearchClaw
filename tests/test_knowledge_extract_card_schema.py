# pyright: reportPrivateUsage=false, reportUnknownParameterType=false
"""Stage 6 knowledge-card schema selection by evidence method."""

from __future__ import annotations

import json
from typing import Any


class _FakeLLMResponse:
    def __init__(self, content: str) -> None:
        self.content = content
        self.model = "fake"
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


class TestKnowledgeExtractHumanitiesCardSchema:
    """Stage 6 uses a thesis/argument_structure/key_passages/
    historiographical_context/counterarguments schema for history
    (evidence_method=historic), instead of problem/method/data/metrics/
    findings/limitations."""

    def _config(self, tmp_path: Any, topic: str, profile: str = "") -> Any:
        from researchclaw.config import RCConfig
        data = {
            "project": {"name": "rc-test", "mode": "docs-first", "profile": profile},
            "research": {"topic": topic, "domains": [], "daily_paper_count": 2, "quality_threshold": 8.2},
            "runtime": {"timezone": "UTC"},
            "notifications": {"channel": "local"},
            "knowledge_base": {"backend": "markdown", "root": str(tmp_path / "kb")},
            "openclaw_bridge": {"use_memory": True, "use_message": True},
            "llm": {
                "provider": "openai-compatible", "base_url": "http://localhost:1234/v1",
                "api_key_env": "RC_TEST_KEY", "api_key": "inline-test-key",
                "primary_model": "fake-model", "fallback_models": [],
            },
            "security": {"hitl_required_stages": [5, 9, 20]},
            "experiment": {"mode": "sandbox"},
        }
        return RCConfig.from_dict(data, project_root=tmp_path, check_paths=False)

    def test_history_profile_uses_humanities_fields(self, tmp_path: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import _execute_knowledge_extract
        from researchclaw.adapters import AdapterBundle
        from researchclaw.domains.detector import set_forced_profile

        cfg = self._config(
            tmp_path, "Kant's transcendental epistemology and the categorical imperative",
            profile="history",
        )
        adapters = AdapterBundle()
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        s5 = run_dir / "stage-05"
        s5.mkdir()
        (s5 / "shortlist.jsonl").write_text(
            json.dumps({"cite_key": "kant2000critique", "title": "Critique"}) + "\n",
            encoding="utf-8",
        )
        stage_dir = run_dir / "stage-06"
        stage_dir.mkdir()
        payload = {
            "cards": [{
                "cite_key": "kant2000critique",
                "title": "Critique",
                "thesis": "The thesis.",
                "argument_structure": "Close reading.",
                "key_passages": "B152.",
                "historiographical_context": "Kantian tradition.",
                "counterarguments": "The naturalist objection.",
                "citation": "Kant (1781).",
            }]
        }
        llm = _FakeLLMClient(content=json.dumps(payload))
        set_forced_profile("history")
        try:
            _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)
        finally:
            set_forced_profile("")

        card_text = next((stage_dir / "cards").glob("*.md")).read_text(encoding="utf-8")
        assert "## Thesis" in card_text
        assert "## Argument_Structure" in card_text
        assert "## Key_Passages" in card_text
        assert "## Historiographical_Context" in card_text
        assert "## Counterarguments" in card_text
        assert "## Problem" not in card_text
        assert "## Metrics" not in card_text

    def test_ml_topic_still_uses_empirical_fields(self, tmp_path: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import _execute_knowledge_extract
        from researchclaw.adapters import AdapterBundle

        cfg = _make_minimal_config(tmp_path)  # topic="test topic for stage 3", domains=["ml"]
        adapters = AdapterBundle()
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        s5 = run_dir / "stage-05"
        s5.mkdir()
        (s5 / "shortlist.jsonl").write_text(
            json.dumps({"cite_key": "smith2020method", "title": "Method"}) + "\n",
            encoding="utf-8",
        )
        stage_dir = run_dir / "stage-06"
        stage_dir.mkdir()
        payload = {"cards": [{"cite_key": "smith2020method", "title": "Method", "problem": "x",
                               "method": "y", "data": "z", "metrics": "m", "findings": "f",
                               "limitations": "l", "citation": "c"}]}
        llm = _FakeLLMClient(content=json.dumps(payload))
        _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)

        card_text = next((stage_dir / "cards").glob("*.md")).read_text(encoding="utf-8")
        assert "## Problem" in card_text
        assert "## Method" in card_text
        assert "## Metrics" in card_text
        assert "## Thesis" not in card_text

    def test_history_no_llm_fallback_uses_humanities_fields(self, tmp_path: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import _execute_knowledge_extract
        from researchclaw.adapters import AdapterBundle

        cfg = self._config(tmp_path, "the historiography of early modern epistemology")
        adapters = AdapterBundle()
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        s5 = run_dir / "stage-05"
        s5.mkdir()
        (s5 / "shortlist.jsonl").write_text(
            json.dumps({"cite_key": "anon2020work", "title": "Some Work", "url": ""}) + "\n",
            encoding="utf-8",
        )
        stage_dir = run_dir / "stage-06"
        stage_dir.mkdir()

        _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=None)

        written = list((stage_dir / "cards").glob("*.md"))
        assert written
        card_text = written[0].read_text(encoding="utf-8")
        assert "## Thesis" in card_text
        assert "## Problem" not in card_text
