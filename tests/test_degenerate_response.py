"""Tests for the shared LLM response guard in pipeline/_helpers.py.

Covers:
  - _degenerate_response_reason() — narration/empty detection heuristic
  - _chat_with_prompt() — retries on a degenerate response like a transient
    exception, and never applies the check in json_mode
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from researchclaw.pipeline._helpers import (
    DegenerateResponseError,
    _chat_with_prompt,
    _degenerate_response_reason,
)


@dataclass
class _FakeLLMResponse:
    content: str = ""
    model: str = "fake"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str = "stop"
    truncated: bool = False
    raw: dict = field(default_factory=dict)


class _QueueLLM:
    """Mock LLM client that returns queued responses in order."""

    agentic = True  # exercise the agentic-backend checks

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages, *, system=None, max_tokens=None,
              temperature=None, json_mode=False, strip_thinking=True, **kwargs):
        self.calls.append({"messages": messages, "system": system, "json_mode": json_mode})
        content = self._responses.pop(0)
        return _FakeLLMResponse(content=content)


# =========================================================================
# _degenerate_response_reason()
# =========================================================================


class TestDegenerateResponseReason:
    def test_empty_string_is_degenerate(self) -> None:
        assert _degenerate_response_reason("") == "empty response"
        assert _degenerate_response_reason("   \n  ") == "empty response"

    def test_filename_narration_is_degenerate(self) -> None:
        # A real incident: the whole response describes the file instead of being it.
        text = (
            "`stage-14/analysis.md` is written — a section per claim "
            "(H1–H5) walking through derivation and verdict with "
            "implications, plus a concluding assessment ranking the five "
            "by actual risk profile rather than the uniform "
            "\"assumption-dependent\" label."
        )
        reason = _degenerate_response_reason(text)
        assert reason is not None
        assert "narration" in reason

    def test_first_person_narration_is_degenerate(self) -> None:
        text = (
            "I've written analysis.md covering each claim's derivation "
            "and verdict in detail, discussing implications for the "
            "overall thesis and how the conditional structure holds up."
        )
        assert _degenerate_response_reason(text) is not None

    def test_long_real_content_is_not_degenerate(self) -> None:
        text = (
            "# Result Analysis\n\n## H1 (proposed)\nThe conditional "
            "ill-formedness thesis is assumption-dependent: it "
            "establishes the biconditional structure but relies on the "
            "named coupling class premise.\n\n## H2 (proposed)\n..."
        )
        assert _degenerate_response_reason(text) is None

    def test_reflexive_opening_in_long_content_is_not_degenerate(self) -> None:
        # Starts with narration-shaped language but is long enough that
        # it's plausibly real content, not an entire narration-shaped
        # response: the length gate should let it through.
        text = "This analysis is written to demonstrate " + ("that each claim holds. " * 60)
        assert len(text) > 600
        assert _degenerate_response_reason(text) is None

    def test_short_real_decision_is_not_degenerate(self) -> None:
        assert _degenerate_response_reason("PROCEED") is None

    def test_decision_md_style_content_is_not_degenerate(self) -> None:
        text = (
            "## Decision\nPROCEED (with quality caveats)\n\n"
            "## Justification\nThis is a theory project."
        )
        assert _degenerate_response_reason(text) is None

    def test_fabricated_tool_call_is_degenerate(self) -> None:
        # The model wants to double-check an earlier artifact before
        # deciding, emits a fake tool-call block, and never answers --
        # nothing is wired up to receive it.
        text = (
            "I'll look at the stage-14 analysis output to verify the "
            "derivation trace against all five criteria before deciding.\n\n"
            "**Tool: bash**\n\n"
            "Input:\n```json\n"
            '{"command": "cat stage-14/*.md", "description": "Read stage-14"}\n'
            "```"
        )
        reason = _degenerate_response_reason(text)
        assert reason is not None
        assert "tool" in reason

    def test_fabricated_tool_call_without_bold_is_degenerate(self) -> None:
        text = "Let me check that first.\n\nTool: read_file\nInput:\n{\"path\": \"x\"}"
        assert _degenerate_response_reason(text) is not None

    def test_real_content_mentioning_tools_is_not_degenerate(self) -> None:
        # A legitimate answer that happens to discuss tool-related content
        # should not be flagged just because the word "Tool" appears.
        text = (
            "## Decision\nPROCEED\n\n## Justification\nThe experiment used "
            "Tool: pytest for validation, and Input: config.yaml was fixed "
            "throughout every run."
        )
        assert _degenerate_response_reason(text) is None


# =========================================================================
# _chat_with_prompt() retry behavior
# =========================================================================


class TestAgenticScoping:
    def test_plain_api_text_is_not_second_guessed(self) -> None:
        text = "`out.md` is written — done."
        assert _degenerate_response_reason(text, agentic=True) is not None
        assert _degenerate_response_reason(text, agentic=False) is None

    def test_empty_response_is_degenerate_for_any_provider(self) -> None:
        assert _degenerate_response_reason("", agentic=False) == "empty response"

    def test_non_agentic_client_gets_only_the_empty_check(self) -> None:
        class _Plain(_QueueLLM):
            agentic = False

        llm = _Plain(["`out.md` is written — done."])
        resp = _chat_with_prompt(llm, "system", "user", retries=0)
        assert resp.content.startswith("`out.md`")
        assert len(llm.calls) == 1

        with pytest.raises(DegenerateResponseError):
            _chat_with_prompt(_Plain([""]), "system", "user", retries=0)


class TestChatWithPromptDegenerateRetry:
    def test_degenerate_first_response_retries_then_succeeds(self) -> None:
        llm = _QueueLLM([
            "`out.md` is written — done.",
            "# Real Content\n\nThis is the actual substantive answer body.",
        ])
        resp = _chat_with_prompt(llm, "system", "user", retries=1)
        assert resp.content.startswith("# Real Content")
        assert len(llm.calls) == 2

    def test_degenerate_response_raises_when_retries_exhausted(self) -> None:
        llm = _QueueLLM(["`out.md` is written — done."])
        with pytest.raises(Exception):
            _chat_with_prompt(llm, "system", "user", retries=0)
        assert len(llm.calls) == 1

    def test_empty_response_raises_when_retries_exhausted(self) -> None:
        llm = _QueueLLM([""])
        with pytest.raises(Exception):
            _chat_with_prompt(llm, "system", "user", retries=0)

    def test_json_mode_skips_degenerate_check(self) -> None:
        # A short/narration-shaped string would normally be flagged, but
        # json_mode responses are schema-validated by the caller, not
        # prose — the guard must not apply here.
        llm = _QueueLLM(["is written"])
        resp = _chat_with_prompt(llm, "system", "user", json_mode=True, retries=0)
        assert resp.content == "is written"
        assert len(llm.calls) == 1

    def test_real_content_on_first_try_makes_one_call(self) -> None:
        llm = _QueueLLM(["# Real Content\n\nSubstantive body text here."])
        resp = _chat_with_prompt(llm, "system", "user", retries=1)
        assert resp.content.startswith("# Real Content")
        assert len(llm.calls) == 1


class TestDegenerateResponseError:
    def test_raised_type_is_specific_and_still_a_runtime_error(self) -> None:
        from researchclaw.pipeline._helpers import DegenerateResponseError

        llm = _QueueLLM(["`out.md` is written — done."])
        with pytest.raises(DegenerateResponseError):
            _chat_with_prompt(llm, "system", "user", retries=0)
        assert issubclass(DegenerateResponseError, RuntimeError)

    def test_outline_falls_back_on_degenerate_but_not_on_api_errors(self, tmp_path) -> None:
        from researchclaw.adapters import AdapterBundle
        from researchclaw.config import RCConfig
        from researchclaw.pipeline.stage_impls._paper_writing import _execute_paper_outline

        cfg = RCConfig.from_dict(
            {
                "project": {"name": "t", "mode": "docs-first"},
                "research": {"topic": "a topic", "domains": []},
                "runtime": {"timezone": "UTC"},
                "notifications": {"channel": "local"},
                "knowledge_base": {"backend": "markdown", "root": str(tmp_path / "kb")},
                "openclaw_bridge": {},
                "llm": {"provider": "openai-compatible", "base_url": "http://x/v1",
                        "api_key_env": "K", "api_key": "k"},
            },
            project_root=tmp_path, check_paths=False,
        )

        def run(llm):
            run_dir = tmp_path / "run"
            stage_dir = run_dir / "stage-16"
            stage_dir.mkdir(parents=True, exist_ok=True)
            return _execute_paper_outline(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm), stage_dir

        result, stage_dir = run(_QueueLLM(["`outline.md` is written — done."] * 4))
        assert result.status.name == "DONE"
        assert (stage_dir / "outline.md").read_text(encoding="utf-8").strip()

        class _Boom:
            config = type("C", (), {"base_url": "http://x", "api_key": "k"})()

            def chat(self, *a, **k):
                raise ConnectionError("API down")

        with pytest.raises(ConnectionError):
            run(_Boom())
