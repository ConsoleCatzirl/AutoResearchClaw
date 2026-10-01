"""Reasoning-effort plumbing (OpenAI-style, Anthropic thinking) and per-stage overrides."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from researchclaw.llm.anthropic_adapter import _effort_to_thinking_budget
from researchclaw.llm.client import LLMClient, LLMConfig


class TestEffortToThinkingBudget:
    @pytest.mark.parametrize(
        "effort,expected", [("high", 8192), ("medium", 5461), ("low", 3276)]
    )
    def test_fraction_of_max_tokens(self, effort: str, expected: int) -> None:
        assert _effort_to_thinking_budget(effort, 16384) == expected

    def test_small_max_tokens_disables_thinking(self) -> None:
        assert _effort_to_thinking_budget("high", 2048) is None

    def test_unknown_or_empty_effort_disables_thinking(self) -> None:
        assert _effort_to_thinking_budget("turbo", 16384) is None
        assert _effort_to_thinking_budget("", 16384) is None

    def test_budget_raised_to_anthropic_minimum(self) -> None:
        # low at the threshold would be 4096/5 = 819 < 1024
        assert _effort_to_thinking_budget("low", 4096) == 1024


def _captured_body(model: str, wire_api: str, effort: str) -> dict[str, Any]:
    client = LLMClient(
        LLMConfig(base_url="https://api.example.com/v1", api_key="k",
                  primary_model=model, fallback_models=[], wire_api=wire_api,
                  reasoning_effort=effort)
    )
    seen: dict[str, Any] = {}

    class _Resp:
        def read(self) -> bytes:
            return b'{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"output_text":"ok","output":[]}'
        def __enter__(self): return self
        def __exit__(self, *a): return None

    def fake_urlopen(req, **kw):
        import json
        seen.update(json.loads(req.data))
        return _Resp()

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        try:
            client._raw_call(model, [{"role": "user", "content": "q"}], 100, 0.7, False)
        except Exception:  # response shape is irrelevant; only the request body is
            pass
    return seen


class TestOpenAiReasoningEffort:
    def test_chat_completions_reasoning_model_gets_effort(self) -> None:
        body = _captured_body("gpt-5.2", "chat_completions", "high")
        assert body["reasoning_effort"] == "high"

    def test_responses_api_reasoning_model_gets_effort(self) -> None:
        body = _captured_body("gpt-5.2", "responses", "low")
        assert body["reasoning"] == {"effort": "low"}

    def test_non_reasoning_model_is_untouched(self) -> None:
        body = _captured_body("gpt-4o", "chat_completions", "high")
        assert "reasoning_effort" not in body

    def test_unset_effort_sends_nothing(self) -> None:
        body = _captured_body("gpt-5.2", "chat_completions", "")
        assert "reasoning_effort" not in body


class TestExecutorStageOverrides:
    """execute_stage applies per-stage overrides and restores them afterwards."""

    def test_overrides_are_scoped_to_the_stage(self, tmp_path) -> None:
        from researchclaw.adapters import AdapterBundle
        from researchclaw.config import RCConfig
        from researchclaw.pipeline import executor as ex
        from researchclaw.pipeline.stages import Stage, StageStatus
        import dataclasses

        data = {
            "project": {"name": "rc-test", "mode": "docs-first"},
            "research": {"topic": "t", "domains": []},
            "runtime": {"timezone": "UTC"},
            "notifications": {"channel": "local"},
            "knowledge_base": {"backend": "markdown", "root": str(tmp_path / "kb")},
            "openclaw_bridge": {},
            "llm": {
                "provider": "openai-compatible", "base_url": "http://x/v1",
                "api_key_env": "RC_TEST_KEY", "api_key": "k", "primary_model": "base", "fallback_models": ["fb"],
                "reasoning_effort": "low",
                "stage_models": {"topic_init": "special"},
                "stage_effort": {"topic_init": "high"},
            },
            "security": {"hitl_required_stages": [5, 9, 20]},
            "experiment": {"mode": "sandbox"},
        }
        cfg = RCConfig.from_dict(data, project_root=tmp_path, check_paths=False)
        client = LLMClient.from_rc_config(cfg)
        seen: dict[str, Any] = {}

        def fake_executor(stage_dir, run_dir, config, adapters, *, llm=None, prompts=None):
            seen["chain"] = list(llm._model_chain)
            seen["effort"] = llm._reasoning_effort
            raise RuntimeError("stop here")

        run_dir = tmp_path / "run"
        run_dir.mkdir()
        with patch.object(LLMClient, "from_rc_config", return_value=client), \
             patch.dict(ex._STAGE_EXECUTORS, {Stage.TOPIC_INIT: fake_executor}):
            result = ex.execute_stage(
                Stage.TOPIC_INIT, run_dir=run_dir, run_id="r", config=cfg,
                adapters=AdapterBundle(),
            )

        assert result.status == StageStatus.FAILED
        assert seen == {"chain": ["special", "base", "fb"], "effort": "high"}
        assert client._model_chain == ["base", "fb"]  # restored, even though the stage raised
        assert client._reasoning_effort == "low"
