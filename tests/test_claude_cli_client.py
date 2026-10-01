from __future__ import annotations

import subprocess
import sys
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest

from researchclaw.config import ClaudeCliConfig
from researchclaw.llm.claude_cli_client import (
    ClaudeCliClient,
    ClaudeCliTimeout,
    _RESUME_RETRY_ATTEMPTS,
    _run_with_heartbeat,
    _slug_to_uuid,
)


def _make_client(**overrides: object) -> ClaudeCliClient:
    config = ClaudeCliConfig(**overrides)  # type: ignore[arg-type]
    return ClaudeCliClient(config, primary_model="claude-sonnet-5-5")


def _completed(returncode: int, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


# ---------------------------------------------------------------------------
# _slug_to_uuid
# ---------------------------------------------------------------------------


class TestSlugToUuid:
    def test_deterministic(self) -> None:
        assert _slug_to_uuid("paper-a") == _slug_to_uuid("paper-a")

    def test_distinct_slugs_distinct_uuids(self) -> None:
        assert _slug_to_uuid("paper-a") != _slug_to_uuid("paper-b")

    def test_valid_uuid_format(self) -> None:
        result = _slug_to_uuid("some-session")
        parsed = uuid.UUID(result)  # raises ValueError if malformed
        assert str(parsed) == result


# ---------------------------------------------------------------------------
# session_scope — per-stage session narrowing
# ---------------------------------------------------------------------------


class TestSessionScope:
    def test_no_scope_matches_legacy_uuid(self) -> None:
        # Backward compatible: no session_scope -> identical to the old
        # "one session for this paper's whole lifetime" derivation.
        client = _make_client(session_id="my-paper")
        assert client._session_uuid == _slug_to_uuid("my-paper")

    def test_scope_changes_the_uuid(self) -> None:
        client = _make_client(session_id="my-paper")
        scoped = ClaudeCliClient(
            ClaudeCliConfig(session_id="my-paper"),
            session_scope="RESULT_ANALYSIS",
        )
        assert scoped._session_uuid != client._session_uuid

    def test_scope_is_deterministic(self) -> None:
        a = ClaudeCliClient(
            ClaudeCliConfig(session_id="my-paper"), session_scope="RESULT_ANALYSIS",
        )
        b = ClaudeCliClient(
            ClaudeCliConfig(session_id="my-paper"), session_scope="RESULT_ANALYSIS",
        )
        assert a._session_uuid == b._session_uuid

    def test_distinct_stages_get_distinct_sessions(self) -> None:
        a = ClaudeCliClient(
            ClaudeCliConfig(session_id="my-paper"), session_scope="RESULT_ANALYSIS",
        )
        b = ClaudeCliClient(
            ClaudeCliConfig(session_id="my-paper"), session_scope="RESEARCH_DECISION",
        )
        assert a._session_uuid != b._session_uuid

    def test_distinct_papers_same_stage_get_distinct_sessions(self) -> None:
        a = ClaudeCliClient(
            ClaudeCliConfig(session_id="my-paper"), session_scope="RESULT_ANALYSIS",
        )
        b = ClaudeCliClient(
            ClaudeCliConfig(session_id="my-other-paper"), session_scope="RESULT_ANALYSIS",
        )
        assert a._session_uuid != b._session_uuid


# ---------------------------------------------------------------------------
# preflight() / binary resolution
# ---------------------------------------------------------------------------


class TestPreflight:
    def test_binary_not_found(self) -> None:
        client = _make_client(binary="definitely-not-a-real-binary-xyz")
        ok, msg = client.preflight()
        assert ok is False
        assert "not found" in msg.lower()

    def test_binary_found(self) -> None:
        client = _make_client()
        with patch("shutil.which", return_value="/usr/bin/claude"):
            ok, msg = client.preflight()
        assert ok is True
        assert "/usr/bin/claude" in msg
        assert client._session_uuid in msg

    def test_binary_resolution_cached(self) -> None:
        client = _make_client()
        with patch("shutil.which", return_value="/usr/bin/claude") as which:
            client._resolve_binary()
            client._resolve_binary()
        which.assert_called_once()


# ---------------------------------------------------------------------------
# _build_cmd
# ---------------------------------------------------------------------------


class TestBuildCmd:
    def test_resume_flag(self) -> None:
        client = _make_client()
        with patch("shutil.which", return_value="/usr/bin/claude"):
            cmd = client._build_cmd(
                prompt="hi", model=None, use_resume=True, from_stdin=False,
            )
        assert "--resume" in cmd
        assert "--session-id" not in cmd
        idx = cmd.index("--resume")
        assert cmd[idx + 1] == client._session_uuid

    def test_session_id_flag(self) -> None:
        client = _make_client()
        with patch("shutil.which", return_value="/usr/bin/claude"):
            cmd = client._build_cmd(
                prompt="hi", model=None, use_resume=False, from_stdin=False,
            )
        assert "--session-id" in cmd
        assert "--resume" not in cmd

    def test_prompt_included_as_arg_when_not_stdin(self) -> None:
        client = _make_client()
        with patch("shutil.which", return_value="/usr/bin/claude"):
            cmd = client._build_cmd(
                prompt="hello world", model=None, use_resume=True, from_stdin=False,
            )
        assert "hello world" in cmd

    def test_prompt_excluded_when_stdin(self) -> None:
        client = _make_client()
        with patch("shutil.which", return_value="/usr/bin/claude"):
            cmd = client._build_cmd(
                prompt="hello world", model=None, use_resume=True, from_stdin=True,
            )
        assert "hello world" not in cmd

    def test_model_flag(self) -> None:
        client = _make_client()
        with patch("shutil.which", return_value="/usr/bin/claude"):
            cmd = client._build_cmd(
                prompt="hi", model="claude-opus-5-5", use_resume=True, from_stdin=False,
            )
        idx = cmd.index("--model")
        assert cmd[idx + 1] == "claude-opus-5-5"

    def test_no_model_flag_when_none(self) -> None:
        client = _make_client()
        with patch("shutil.which", return_value="/usr/bin/claude"):
            cmd = client._build_cmd(
                prompt="hi", model=None, use_resume=True, from_stdin=False,
            )
        assert "--model" not in cmd

    def test_effort_flag(self) -> None:
        client = _make_client()
        client._reasoning_effort = "high"
        with patch("shutil.which", return_value="/usr/bin/claude"):
            cmd = client._build_cmd(
                prompt="hi", model=None, use_resume=True, from_stdin=False,
            )
        idx = cmd.index("--effort")
        assert cmd[idx + 1] == "high"

    def test_no_effort_flag_when_unset(self) -> None:
        client = _make_client()
        with patch("shutil.which", return_value="/usr/bin/claude"):
            cmd = client._build_cmd(
                prompt="hi", model=None, use_resume=True, from_stdin=False,
            )
        assert "--effort" not in cmd

    def test_allowed_tools_and_budget_and_extra_args(self) -> None:
        client = _make_client(
            allowed_tools="Bash,Read",
            max_budget_usd=5.0,
            extra_args=("--verbose",),
        )
        with patch("shutil.which", return_value="/usr/bin/claude"):
            cmd = client._build_cmd(
                prompt="hi", model=None, use_resume=True, from_stdin=False,
            )
        assert "--allowed-tools" in cmd
        assert cmd[cmd.index("--allowed-tools") + 1] == "Bash,Read"
        assert "--max-budget-usd" in cmd
        assert cmd[cmd.index("--max-budget-usd") + 1] == "5.0"
        assert "--verbose" in cmd

    def test_always_includes_skip_permissions(self) -> None:
        client = _make_client()
        with patch("shutil.which", return_value="/usr/bin/claude"):
            cmd = client._build_cmd(
                prompt="hi", model=None, use_resume=True, from_stdin=False,
            )
        assert "--dangerously-skip-permissions" in cmd

    def test_tools_disabled_by_default(self) -> None:
        # .chat() is a stateless single-turn completion call — every caller
        # reads only `.content` and none expect tool-use side effects.
        # Without an explicit allowed_tools opt-in, tools must be off so
        # the agent can't inspect disk/git state and narrate instead of
        # answering.
        client = _make_client()
        with patch("shutil.which", return_value="/usr/bin/claude"):
            cmd = client._build_cmd(
                prompt="hi", model=None, use_resume=True, from_stdin=False,
            )
        assert "--tools" in cmd
        assert cmd[cmd.index("--tools") + 1] == ""
        assert "--allowed-tools" not in cmd

    def test_allowed_tools_opt_in_skips_tools_flag(self) -> None:
        client = _make_client(allowed_tools="Bash,Read")
        with patch("shutil.which", return_value="/usr/bin/claude"):
            cmd = client._build_cmd(
                prompt="hi", model=None, use_resume=True, from_stdin=False,
            )
        assert "--allowed-tools" in cmd
        assert "--tools" not in cmd


# ---------------------------------------------------------------------------
# _send / first-call retry-then-fallback flow
# ---------------------------------------------------------------------------


class TestSendFirstCallFlow:
    def test_resume_succeeds_immediately_no_retries(self) -> None:
        client = _make_client()
        with patch.object(client, "_invoke", return_value="ok") as invoke:
            result = client._send("hi", model=None)
        assert result == "ok"
        invoke.assert_called_once()
        assert invoke.call_args.kwargs["use_resume"] is True

    def test_resume_fails_then_succeeds_on_retry(self) -> None:
        client = _make_client()
        calls: list[bool] = []

        def _fake_invoke(*, prompt, model, use_resume, from_stdin):
            calls.append(use_resume)
            if len(calls) == 1:
                raise RuntimeError("claude_cli failed (--resume, exit 1): ")
            return "ok-on-retry"

        with patch.object(client, "_invoke", side_effect=_fake_invoke):
            with patch("time.sleep") as sleep_mock:
                result = client._send("hi", model=None)
        assert result == "ok-on-retry"
        assert calls == [True, True]
        sleep_mock.assert_called_once()

    def test_resume_exhausted_then_session_id_succeeds(self) -> None:
        client = _make_client()
        calls: list[bool] = []

        def _fake_invoke(*, prompt, model, use_resume, from_stdin):
            calls.append(use_resume)
            if use_resume:
                raise RuntimeError("claude_cli failed (--resume, exit 1): ")
            return "created-new-session"

        with patch.object(client, "_invoke", side_effect=_fake_invoke):
            with patch("time.sleep"):
                result = client._send("hi", model=None)
        assert result == "created-new-session"
        # All --resume attempts exhausted, then exactly one --session-id call.
        assert calls == [True] * _RESUME_RETRY_ATTEMPTS + [False]

    def test_both_resume_and_session_id_fail_reports_both_errors(self) -> None:
        client = _make_client()

        def _fake_invoke(*, prompt, model, use_resume, from_stdin):
            if use_resume:
                raise RuntimeError("claude_cli failed (--resume, exit 1): ")
            raise RuntimeError(
                f"claude_cli failed (--session-id, exit 1): "
                f"Error: Session ID {client._session_uuid} is already in use."
            )

        with patch.object(client, "_invoke", side_effect=_fake_invoke):
            with patch("time.sleep"):
                with pytest.raises(RuntimeError) as exc_info:
                    client._send("hi", model=None)

        message = str(exc_info.value)
        # Neither error should be masked by the other.
        assert "--resume error" in message
        assert "--session-id error" in message
        assert "already in use" in message

    def test_steady_state_uses_resume_only_no_fallback(self) -> None:
        client = _make_client()
        client._session_initialized = True
        with patch.object(client, "_invoke", return_value="steady") as invoke:
            result = client._send("hi", model=None)
        assert result == "steady"
        invoke.assert_called_once()
        assert invoke.call_args.kwargs["use_resume"] is True

    def test_steady_state_propagates_failure_without_fallback(self) -> None:
        client = _make_client()
        client._session_initialized = True
        with patch.object(client, "_invoke", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError, match="boom"):
                client._send("hi", model=None)


# ---------------------------------------------------------------------------
# _invoke
# ---------------------------------------------------------------------------


class TestInvoke:
    def test_success_marks_session_initialized(self) -> None:
        client = _make_client()
        with patch("shutil.which", return_value="/usr/bin/claude"):
            with patch(
                "researchclaw.llm.claude_cli_client._run_with_heartbeat",
                return_value=_completed(0, stdout="hello back"),
            ):
                out = client._invoke(
                    prompt="hi", model=None, use_resume=True, from_stdin=False,
                )
        assert out == "hello back"
        assert client._session_initialized is True

    def test_nonzero_exit_raises_with_flag_name(self) -> None:
        client = _make_client()
        with patch("shutil.which", return_value="/usr/bin/claude"):
            with patch(
                "researchclaw.llm.claude_cli_client._run_with_heartbeat",
                return_value=_completed(1, stderr="boom"),
            ):
                with pytest.raises(RuntimeError, match=r"--resume.*exit 1.*boom"):
                    client._invoke(
                        prompt="hi", model=None, use_resume=True, from_stdin=False,
                    )
        assert client._session_initialized is False

    def test_nonzero_exit_names_session_id_flag(self) -> None:
        client = _make_client()
        with patch("shutil.which", return_value="/usr/bin/claude"):
            with patch(
                "researchclaw.llm.claude_cli_client._run_with_heartbeat",
                return_value=_completed(1, stderr="already in use"),
            ):
                with pytest.raises(RuntimeError, match=r"--session-id"):
                    client._invoke(
                        prompt="hi", model=None, use_resume=False, from_stdin=False,
                    )

    def test_timeout_raises_runtime_error(self) -> None:
        client = _make_client(timeout_sec=42)
        with patch("shutil.which", return_value="/usr/bin/claude"):
            with patch(
                "researchclaw.llm.claude_cli_client._run_with_heartbeat",
                side_effect=subprocess.TimeoutExpired(cmd=["claude"], timeout=42),
            ):
                with pytest.raises(RuntimeError, match="timed out after 42s"):
                    client._invoke(
                        prompt="hi", model=None, use_resume=True, from_stdin=False,
                    )

    def test_nonzero_exit_falls_back_to_stdout_when_stderr_empty(self) -> None:
        """AUP safeguard blocks print their explanation to stdout, not stderr."""
        client = _make_client()
        with patch("shutil.which", return_value="/usr/bin/claude"):
            with patch(
                "researchclaw.llm.claude_cli_client._run_with_heartbeat",
                return_value=_completed(1, stdout="API Error: safeguards flagged this"),
            ):
                with pytest.raises(RuntimeError, match="safeguards flagged"):
                    client._invoke(
                        prompt="hi", model=None, use_resume=True, from_stdin=False,
                    )

    def test_creates_cwd_if_missing(self, tmp_path: Path) -> None:
        target = tmp_path / "nested" / "run_dir"
        client = ClaudeCliClient(
            ClaudeCliConfig(), primary_model="claude-sonnet-5-5", run_dir=target,
        )
        with patch("shutil.which", return_value="/usr/bin/claude"):
            with patch(
                "researchclaw.llm.claude_cli_client._run_with_heartbeat",
                return_value=_completed(0, stdout="ok"),
            ):
                client._invoke(
                    prompt="hi", model=None, use_resume=True, from_stdin=False,
                )
        assert target.is_dir()


# ---------------------------------------------------------------------------
# _extract_response
# ---------------------------------------------------------------------------


class TestExtractResponse:
    def test_text_format_strips_whitespace(self) -> None:
        client = _make_client(output_format="text")
        assert client._extract_response("  hello  \n") == "hello"

    def test_text_format_empty(self) -> None:
        client = _make_client(output_format="text")
        assert client._extract_response("") == ""
        assert client._extract_response(None) == ""

    def test_json_format_result_key(self) -> None:
        client = _make_client(output_format="json")
        raw = '{"type": "result", "result": "the answer"}'
        assert client._extract_response(raw) == "the answer"

    def test_json_format_alternate_keys(self) -> None:
        client = _make_client(output_format="json")
        assert client._extract_response('{"text": "abc"}') == "abc"
        assert client._extract_response('{"content": "def"}') == "def"
        assert client._extract_response('{"message": "ghi"}') == "ghi"

    def test_json_format_wrapped_with_log_lines(self) -> None:
        client = _make_client(output_format="json")
        raw = 'some log line\nanother log line\n{"type": "result", "result": "final"}'
        assert client._extract_response(raw) == "final"

    def test_json_format_unparseable_falls_back_to_raw(self) -> None:
        client = _make_client(output_format="json")
        raw = "not json at all"
        assert client._extract_response(raw) == "not json at all"

    def test_json_format_no_known_key_returns_dumped_payload(self) -> None:
        client = _make_client(output_format="json")
        raw = '{"unexpected": "shape"}'
        result = client._extract_response(raw)
        assert "unexpected" in result


# ---------------------------------------------------------------------------
# compact()
# ---------------------------------------------------------------------------


class TestCompact:
    def test_noop_when_never_initialized(self) -> None:
        client = _make_client()
        with patch.object(client, "_send") as send:
            assert client.compact() is True
        send.assert_not_called()

    def test_sends_compact_command_when_initialized(self) -> None:
        client = _make_client()
        client._session_initialized = True
        with patch.object(client, "_send", return_value="ok") as send:
            assert client.compact(reason="test") is True
        send.assert_called_once_with("/compact", model=None)

    def test_failure_is_non_fatal(self) -> None:
        client = _make_client()
        client._session_initialized = True
        with patch.object(client, "_send", side_effect=RuntimeError("boom")):
            assert client.compact() is False


# ---------------------------------------------------------------------------
# chat()
# ---------------------------------------------------------------------------


class TestChat:
    def test_uses_model_chain_head_when_no_explicit_model(self) -> None:
        client = _make_client()
        client._model_chain = ["claude-sonnet-5-5", "claude-haiku-4-5"]
        with patch.object(client, "_send", return_value="hi there") as send:
            response = client.chat([{"role": "user", "content": "hello"}])
        assert response.content == "hi there"
        assert response.model == "claude_cli:claude-sonnet-5-5"
        assert send.call_args.kwargs["model"] == "claude-sonnet-5-5"

    def test_explicit_model_overrides_chain(self) -> None:
        client = _make_client()
        client._model_chain = ["claude-sonnet-5-5"]
        with patch.object(client, "_send", return_value="hi") as send:
            client.chat([{"role": "user", "content": "hello"}], model="claude-opus-5-5")
        assert send.call_args.kwargs["model"] == "claude-opus-5-5"

    def test_fable_safeguard_block_falls_back_to_opus(self) -> None:
        client = _make_client()
        client._model_chain = ["claude-fable-5-1"]
        calls: list[str | None] = []

        def _fake_send(prompt: str, *, model: str | None) -> str:
            calls.append(model)
            if model == "claude-fable-5-1":
                raise RuntimeError(
                    "claude_cli failed (--resume, exit 1): API Error: Fable 5's "
                    "safeguards flagged this message"
                )
            return "synthesized output"

        with patch.object(client, "_send", side_effect=_fake_send):
            response = client.chat([{"role": "user", "content": "hello"}])
        assert calls == ["claude-fable-5-1", "claude-opus-5-5"]
        assert response.content == "synthesized output"
        assert response.model == "claude_cli:claude-opus-5-5"

    def test_non_fable_model_failure_is_not_swallowed(self) -> None:
        client = _make_client()
        client._model_chain = ["claude-sonnet-5-5"]
        with patch.object(client, "_send", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError, match="boom"):
                client.chat([{"role": "user", "content": "hello"}])

    def test_fable_failure_without_safeguard_marker_is_not_swallowed(self) -> None:
        client = _make_client()
        client._model_chain = ["claude-fable-5-1"]
        with patch.object(client, "_send", side_effect=RuntimeError("some other error")):
            with pytest.raises(RuntimeError, match="some other error"):
                client.chat([{"role": "user", "content": "hello"}])

    def test_system_and_json_mode_included_in_prompt(self) -> None:
        client = _make_client()
        captured: dict[str, str] = {}

        def _fake_send(prompt: str, *, model: str | None) -> str:
            captured["prompt"] = prompt
            return "ok"

        with patch.object(client, "_send", side_effect=_fake_send):
            client.chat(
                [{"role": "user", "content": "hello"}],
                system="be terse",
                json_mode=True,
            )
        assert "be terse" in captured["prompt"]
        assert "valid JSON only" in captured["prompt"]
        assert "hello" in captured["prompt"]

    def test_output_style_contamination_raises_instead_of_returning(self) -> None:
        """A response containing a TODO(human)/Learn-by-Doing/Insight-callout
        marker means the ambient Claude Code outputStyle leaked into this
        headless call — must never be silently persisted as research
        content (see thinking_tags.detect_output_style_contamination)."""
        client = _make_client()
        contaminated = (
            "H1: ... **`TODO(human)` — null-model choice for the estimator.**"
        )
        with patch.object(client, "_send", return_value=contaminated):
            with pytest.raises(RuntimeError, match="TODO\\(human\\)"):
                client.chat([{"role": "user", "content": "hello"}])

    def test_clean_response_is_unaffected_by_contamination_check(self) -> None:
        client = _make_client()
        with patch.object(client, "_send", return_value="H1: a clean hypothesis."):
            response = client.chat([{"role": "user", "content": "hello"}])
        assert response.content == "H1: a clean hypothesis."


# ---------------------------------------------------------------------------
# from_rc_config
# ---------------------------------------------------------------------------


class TestFromRcConfig:
    def test_builds_from_rc_config(self, tmp_path: Path) -> None:
        rc_config = type(
            "FakeRCConfig",
            (),
            {
                "llm": type(
                    "FakeLlmConfig",
                    (),
                    {
                        "claude_cli": ClaudeCliConfig(session_id="my-paper"),
                        "primary_model": "claude-sonnet-5-5",
                        "fallback_models": ["claude-haiku-4-5"],
                    },
                )()
            },
        )()
        client = ClaudeCliClient.from_rc_config(rc_config, run_dir=tmp_path)
        assert client._model_chain == ["claude-sonnet-5-5", "claude-haiku-4-5"]
        assert client._session_uuid == _slug_to_uuid("my-paper")
        assert client._cwd == tmp_path
        assert client._reasoning_effort == ""

    def test_reasoning_effort_threads_through(self, tmp_path: Path) -> None:
        rc_config = type(
            "FakeRCConfig",
            (),
            {
                "llm": type(
                    "FakeLlmConfig",
                    (),
                    {
                        "claude_cli": ClaudeCliConfig(session_id="my-paper"),
                        "primary_model": "claude-sonnet-5-5",
                        "fallback_models": [],
                        "reasoning_effort": "high",
                    },
                )()
            },
        )()
        client = ClaudeCliClient.from_rc_config(rc_config, run_dir=tmp_path)
        assert client._reasoning_effort == "high"


# ---------------------------------------------------------------------------
# _run_with_heartbeat (real subprocess, no CLI network calls)
# ---------------------------------------------------------------------------


class TestRunWithHeartbeat:
    def test_success_captures_stdout(self) -> None:
        result = _run_with_heartbeat(
            [sys.executable, "-c", "print('hello from subprocess')"],
            timeout_sec=10,
            label="test",
        )
        assert result.returncode == 0
        assert "hello from subprocess" in result.stdout

    def test_nonzero_exit_captures_stderr(self) -> None:
        result = _run_with_heartbeat(
            [sys.executable, "-c", "import sys; sys.stderr.write('bad'); sys.exit(3)"],
            timeout_sec=10,
            label="test",
        )
        assert result.returncode == 3
        assert "bad" in result.stderr

    def test_stdin_piped_through(self) -> None:
        result = _run_with_heartbeat(
            [sys.executable, "-c", "import sys; print(sys.stdin.read().strip())"],
            timeout_sec=10,
            label="test",
            input_data="piped input",
        )
        assert result.stdout.strip() == "piped input"

    def test_cwd_respected(self, tmp_path: Path) -> None:
        result = _run_with_heartbeat(
            [sys.executable, "-c", "import os; print(os.getcwd())"],
            timeout_sec=10,
            label="test",
            cwd=tmp_path,
        )
        assert result.stdout.strip() == str(tmp_path.resolve()) or result.stdout.strip() == str(tmp_path)


# ---------------------------------------------------------------------------
# Hardening: logging, argv/stdin, timeouts, configurable fallback
# ---------------------------------------------------------------------------


class TestPromptHandling:
    def test_prompt_is_not_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        import logging

        client = _make_client()
        secret = "UNPUBLISHED-RESEARCH-TEXT"
        with patch("shutil.which", return_value="/usr/bin/claude"):
            with patch(
                "researchclaw.llm.claude_cli_client._run_with_heartbeat",
                return_value=_completed(0, stdout="ok"),
            ):
                with caplog.at_level(logging.DEBUG):
                    client._invoke(prompt=secret, model=None, use_resume=True, from_stdin=False)
        assert secret not in caplog.text
        assert "<prompt>" in caplog.text

    def test_dash_prefixed_prompt_goes_through_stdin(self) -> None:
        client = _make_client()
        captured: dict[str, object] = {}

        def _fake_invoke(*, prompt: str, model: str | None, use_resume: bool, from_stdin: bool) -> str:
            captured["from_stdin"] = from_stdin
            return "ok"

        client._session_initialized = True
        with patch.object(client, "_invoke", side_effect=_fake_invoke):
            client._send("- a markdown bullet\n- another", model=None)
        assert captured["from_stdin"] is True

        with patch.object(client, "_invoke", side_effect=_fake_invoke):
            client._send("plain prompt", model=None)
        assert captured["from_stdin"] is False


class TestTimeoutIsNotRetried:
    def test_first_call_timeout_does_not_trigger_resume_retry_or_session_id(self) -> None:
        client = _make_client()
        calls: list[bool] = []

        def _fake_invoke(*, prompt: str, model: str | None, use_resume: bool, from_stdin: bool) -> str:
            calls.append(use_resume)
            raise ClaudeCliTimeout("claude_cli timed out after 5s")

        with patch.object(client, "_invoke", side_effect=_fake_invoke):
            with patch("researchclaw.llm.claude_cli_client.time.sleep") as sleep:
                with pytest.raises(ClaudeCliTimeout):
                    client._send("hi", model=None)
        assert calls == [True]  # one --resume attempt, no retry, no --session-id
        sleep.assert_not_called()


class TestRunWithHeartbeatStdin:
    def test_large_stdin_is_delivered_and_echoed(self) -> None:
        payload = "x" * 300_000  # larger than a pipe buffer
        result = _run_with_heartbeat(
            [sys.executable, "-c", "import sys; d=sys.stdin.read(); sys.stdout.write(str(len(d)))"],
            timeout_sec=30, label="t", input_data=payload,
        )
        assert result.returncode == 0
        assert result.stdout == "300000"

    def test_child_that_never_reads_stdin_still_times_out(self) -> None:
        with pytest.raises(subprocess.TimeoutExpired):
            _run_with_heartbeat(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                timeout_sec=1, label="t", input_data="y" * 2_000_000,
            )


class TestSafeguardFallbackConfig:
    def test_fallback_model_is_configurable(self) -> None:
        client = _make_client(safeguard_fallback_model="claude-sonnet-5-5")
        client._model_chain = ["claude-fable-5-1"]
        calls: list[str | None] = []

        def _fake_send(prompt: str, *, model: str | None) -> str:
            calls.append(model)
            if model == "claude-fable-5-1":
                raise RuntimeError("safeguards flagged this message")
            return "ok"

        with patch.object(client, "_send", side_effect=_fake_send):
            client.chat([{"role": "user", "content": "hello"}])
        assert calls == ["claude-fable-5-1", "claude-sonnet-5-5"]

    def test_empty_fallback_disables_the_retry(self) -> None:
        client = _make_client(safeguard_fallback_model="")
        client._model_chain = ["claude-fable-5-1"]
        with patch.object(client, "_send", side_effect=RuntimeError("safeguards flagged this message")):
            with pytest.raises(RuntimeError, match="safeguards flagged"):
                client.chat([{"role": "user", "content": "hello"}])


class TestSessionRegistry:
    def _client(self, tmp_path: Path) -> ClaudeCliClient:
        return ClaudeCliClient(
            ClaudeCliConfig(), primary_model="claude-sonnet-5-5", run_dir=tmp_path
        )

    def test_unrecorded_session_is_created_directly(self, tmp_path: Path) -> None:
        client = self._client(tmp_path)
        with patch(
            "researchclaw.llm.claude_cli_client._run_with_heartbeat",
            return_value=_completed(0, "ok"),
        ) as run:
            assert client._send("hi", model=None) == "ok"
        assert run.call_count == 1
        assert "--session-id" in run.call_args.args[0]
        assert "--resume" not in run.call_args.args[0]

    def test_recorded_session_resumes_first(self, tmp_path: Path) -> None:
        with patch(
            "researchclaw.llm.claude_cli_client._run_with_heartbeat",
            return_value=_completed(0, "ok"),
        ):
            self._client(tmp_path)._send("hi", model=None)
        # A fresh client (a new process, the same run directory).
        client = self._client(tmp_path)
        with patch(
            "researchclaw.llm.claude_cli_client._run_with_heartbeat",
            return_value=_completed(0, "ok"),
        ) as run:
            client._send("hi", model=None)
        assert "--resume" in run.call_args.args[0]

    def test_create_failure_falls_back_to_resume(self, tmp_path: Path) -> None:
        client = self._client(tmp_path)
        with patch(
            "researchclaw.llm.claude_cli_client._run_with_heartbeat",
            side_effect=[_completed(1, stderr="already in use"), _completed(0, "ok")],
        ) as run:
            assert client._send("hi", model=None) == "ok"
        assert "--resume" in run.call_args.args[0]

    def test_all_failures_report_both_errors(self, tmp_path: Path) -> None:
        client = self._client(tmp_path)
        with patch("researchclaw.llm.claude_cli_client.time.sleep"), patch(
            "researchclaw.llm.claude_cli_client._run_with_heartbeat",
            return_value=_completed(1, stderr="boom"),
        ):
            with pytest.raises(RuntimeError, match="--session-id.*--resume"):
                client._send("hi", model=None)

    def test_no_run_dir_keeps_resume_first(self) -> None:
        client = _make_client()
        with patch(
            "researchclaw.llm.claude_cli_client._run_with_heartbeat",
            return_value=_completed(0, "ok"),
        ) as run:
            client._send("hi", model=None)
        assert "--resume" in run.call_args.args[0]


class TestChildProcessHygiene:
    def test_stdin_is_not_inherited(self) -> None:
        r = _run_with_heartbeat(
            [sys.executable, "-c", "import sys; print(len(sys.stdin.read()))"],
            timeout_sec=10, label="t",
        )
        assert r.stdout.strip() == "0"

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
    def test_timeout_kills_grandchildren(self, tmp_path: Path) -> None:
        pidfile = tmp_path / "pid"
        script = (
            "import subprocess,sys,time;"
            "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);"
            f"open({str(pidfile)!r},'w').write(str(p.pid));time.sleep(60)"
        )
        with pytest.raises(subprocess.TimeoutExpired):
            _run_with_heartbeat([sys.executable, "-c", script], timeout_sec=2, label="t")
        import os, time
        pid = int(pidfile.read_text())
        for _ in range(20):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.1)
        raise AssertionError("grandchild survived the timeout")
