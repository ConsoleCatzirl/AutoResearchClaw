from __future__ import annotations

from researchclaw.utils.thinking_tags import detect_output_style_contamination


class TestDetectOutputStyleContamination:
    def test_clean_text_returns_none(self) -> None:
        text = "H1: increasing X leads to a measurable decrease in Y under condition Z."
        assert detect_output_style_contamination(text) is None

    def test_empty_text_returns_none(self) -> None:
        assert detect_output_style_contamination("") is None

    def test_detects_todo_human_marker(self) -> None:
        text = (
            "Both perspectives flagged the same load-bearing call: "
            "**`TODO(human)` — null-model choice for the shared estimator.**"
        )
        assert detect_output_style_contamination(text) == "TODO(human)"

    def test_detects_todo_human_case_insensitive(self) -> None:
        assert detect_output_style_contamination("todo(HUMAN) pick one") == "TODO(human)"

    def test_detects_learn_by_doing_heading(self) -> None:
        text = "Some analysis.\n\n\u25cf **Learn by Doing**\n\n**Context:** ..."
        assert detect_output_style_contamination(text) == "Learn by Doing"

    def test_plain_prose_mentioning_learning_by_doing_is_clean(self) -> None:
        """Genuine research text on experiential education must not be
        rejected as persona leakage."""
        text = (
            "Dewey's argument that students Learn by Doing underpins project-"
            "based curricula, and we evaluate that claim empirically."
        )
        assert detect_output_style_contamination(text) is None

    def test_bare_mentions_of_claude_surfaces_are_clean(self) -> None:
        text = (
            "We compare agent frameworks and note that claude.ai and the "
            "Claude Docs site document tool use differently."
        )
        assert detect_output_style_contamination(text) is None

    def test_detects_insight_callout_block(self) -> None:
        text = (
            "Some hypothesis text.\n\n"
            "`★ Insight ─────────────────────────────────────`\n"
            "Key educational point.\n"
            "`─────────────────────────────────────────────────`\n"
        )
        assert detect_output_style_contamination(text) == "Insight callout"

    def test_real_world_positive_mentioning_todo_is_not_a_false_positive(self) -> None:
        """A research artifact that legitimately discusses the string
        "TODO" (e.g. a code-quality hypothesis about TODO comments) should
        NOT trip the guard — only the specific TODO(human) marker should."""
        text = "H2: repositories with a higher density of TODO comments have more defects."
        assert detect_output_style_contamination(text) is None


class TestNoninteractiveNotice:
    def test_appended_to_existing_system_prompt(self) -> None:
        from researchclaw.utils.thinking_tags import (
            NONINTERACTIVE_COMPLETION_NOTICE,
            with_noninteractive_notice,
        )

        out = with_noninteractive_notice("be terse")
        assert out is not None and out.startswith("be terse")
        assert out.endswith(NONINTERACTIVE_COMPLETION_NOTICE)

    def test_becomes_the_system_prompt_when_none_given(self) -> None:
        from researchclaw.utils.thinking_tags import (
            NONINTERACTIVE_COMPLETION_NOTICE,
            with_noninteractive_notice,
        )

        assert with_noninteractive_notice(None) == NONINTERACTIVE_COMPLETION_NOTICE

    def test_skipped_in_json_mode(self) -> None:
        from researchclaw.utils.thinking_tags import with_noninteractive_notice

        assert with_noninteractive_notice("sys", json_mode=True) == "sys"
        assert with_noninteractive_notice(None, json_mode=True) is None


class TestConversationalLeakMarkers:
    def test_conversational_wrapup(self) -> None:
        text = "The outline is complete — read it over, edit inline, or comment."
        assert detect_output_style_contamination(text) == "Conversational wrap-up"

    def test_tool_access_disclaimer(self) -> None:
        text = "I don't have a file-write tool available in this session."
        assert detect_output_style_contamination(text) == "Tool-access disclaimer"

    def test_awaiting_go_ahead(self) -> None:
        text = "Here are the hypotheses. I'll hold for your go-ahead before writing."
        assert detect_output_style_contamination(text) == "Awaiting-permission wrap-up"

    def test_fabricated_docs_link(self) -> None:
        text = "The analysis is ready: https://claude.ai/code/artifact/abc"
        assert detect_output_style_contamination(text) == "Fabricated Claude Docs reference"


class TestAcpGuards:
    def _client(self, reply: str):
        from unittest.mock import patch

        from researchclaw.llm.acp_client import ACPClient, ACPConfig

        client = ACPClient(ACPConfig())
        seen: dict[str, str] = {}

        def fake_send(prompt: str) -> str:
            seen["prompt"] = prompt
            return reply

        patcher = patch.object(client, "_send_prompt", side_effect=fake_send)
        return client, seen, patcher

    def test_notice_reaches_the_prompt(self) -> None:
        client, seen, patcher = self._client("fine")
        with patcher:
            client.chat([{"role": "user", "content": "q"}], system="sys")
        assert "non-interactive text-completion call" in seen["prompt"]

    def test_contaminated_response_is_rejected(self) -> None:
        import pytest

        client, _, patcher = self._client("TODO(human): pick one")
        with patcher, pytest.raises(RuntimeError, match="contaminated"):
            client.chat([{"role": "user", "content": "q"}])
