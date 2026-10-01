"""LLM client backed by the Claude Code CLI (``claude -p``).

Each ``.chat()`` call shells out to ``claude -p`` with ``--model``
and ``--resume`` (deterministic UUID
derived from the configured ``session_id``) so per-stage model selection
and a single persistent conversation per config both work. Auth is
whatever Claude Code is logged into — no API key needed.

Provides ``.compact()`` so the pipeline executor can send ``/compact``
at the end of each stage (or phase); see
``ClaudeCliConfig.auto_compact_granularity``.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from researchclaw.config import ClaudeCliConfig
from researchclaw.llm.client import LLMResponse

logger = logging.getLogger(__name__)

# Namespace UUID for deriving deterministic session UUIDs from friendly slugs.
# Stable string; do not change — would orphan existing sessions.
_SESSION_NAMESPACE = uuid.UUID("8b3f7c2a-1d4e-4a5b-9c6d-7e8f0a1b2c3d")

# Subprocess argument-length guardrails (mirroring acp_client constants).
_MAX_CLI_PROMPT_BYTES = 20_000 if sys.platform == "win32" else 100_000

# First-call --resume retries before falling back to --session-id. Covers
# transient failures (e.g. session lock contention from a concurrent
# invocation) without immediately taking the --session-id path, which can
# never succeed once the session already exists.
_RESUME_RETRY_ATTEMPTS = 2
_RESUME_RETRY_DELAY_SEC = 2.0

# Per-run record of which session UUIDs this run directory has already
# created. A session not listed here is almost certainly new, so the first
# call creates it directly instead of spending two failed ``--resume`` spawns
# (and a sleep) discovering that.
_SESSIONS_FILE = ".claude_cli_sessions.json"

# Some model tiers are more prone to usage-policy safeguard false positives on
# dense academic/theoretical prompts than others. Rather than fail the stage
# outright, retry once with a fallback model on that specific failure
# signature.
_FABLE_MODEL_PREFIX = "claude-fable"
_FABLE_SAFEGUARD_MARKERS = (
    "safeguards flagged",
    "can't respond to this request with fable",
)


class ClaudeCliTimeout(RuntimeError):
    """The CLI subprocess hit ``timeout_sec``.

    Distinct so the first-call ``--resume`` / ``--session-id`` logic does not
    treat a slow call as a missing session and re-run it (up to three full
    timeouts for one hung call).
    """


def _is_fable_safeguard_error(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in _FABLE_SAFEGUARD_MARKERS)


def _slug_to_uuid(slug: str) -> str:
    """Derive a stable UUIDv5 from a human-readable session slug."""
    return str(uuid.uuid5(_SESSION_NAMESPACE, slug))


class ClaudeCliClient:
    """Stateless-per-call client that drives the Claude Code CLI.

    Conversation continuity is held by the CLI itself via ``--resume <uuid>``;
    this class only tracks whether the session has been initialized so the
    first call can fall through from ``--resume`` to ``--session-id`` if the
    session does not yet exist.
    """

    # Agentic backend: a coding agent run as a completion engine, so its
    # responses are checked for interactive-persona leakage (see
    # pipeline/_helpers._degenerate_response_reason).
    agentic = True

    def __init__(
        self,
        cli_config: ClaudeCliConfig,
        *,
        primary_model: str = "",
        fallback_models: tuple[str, ...] = (),
        reasoning_effort: str = "",
        run_dir: Path | None = None,
        session_scope: str = "",
    ) -> None:
        self.config = cli_config
        self._binary: str | None = None
        # session_scope (typically the current Stage's name) narrows the
        # persistent conversation from "one session for the config's entire
        # lifetime" to "one session per stage" -- still --resume'd across
        # every re-execution of that stage, but no longer accumulating
        # unrelated history from every other stage (which lets the model
        # answer from a recalled earlier call instead of the current prompt).
        _slug = f"{cli_config.session_id}:{session_scope}" if session_scope else cli_config.session_id
        self._session_uuid = _slug_to_uuid(_slug)
        # Mutable model chain -- matches LLMClient so a per-stage model
        # override that rewrites ``_model_chain`` works without
        # special-casing this client.
        self._model_chain: list[str] = [primary_model] if primary_model else []
        self._model_chain.extend(m for m in fallback_models if m)
        self._output_style: str = cli_config.output_style or "default"
        # Passed straight through as ``--effort <level>`` (the claude CLI
        # accepts low/medium/high/xhigh/max). Mutable like _model_chain so
        # it can be overridden for the duration of a stage.
        self._reasoning_effort: str = reasoning_effort or ""
        # Optimistically assume the session may exist (resumable). On first
        # call, if --resume fails with a session-missing error, we retry
        # with --session-id to create it.
        self._session_initialized = False
        # Subprocess cwd: explicit config.cwd wins; otherwise scope to the
        # active paper's run_dir if one was supplied (the normal pipeline
        # path); otherwise None, which inherits the orchestrating process's
        # cwd (used by preflight/doctor calls with no run in progress).
        # This keeps the spawned agent's own (non-pipeline-tracked) writes
        # contained to that paper's directory instead of landing in the
        # project root, where they could collide with another paper's
        # identically-named scratch output.
        if cli_config.cwd:
            self._cwd: Path | None = Path(cli_config.cwd)
        else:
            self._cwd = run_dir

    # ------------------------------------------------------------------
    # Construction / preflight
    # ------------------------------------------------------------------

    @classmethod
    def from_rc_config(
        cls, rc_config: Any, *, run_dir: Path | None = None, session_scope: str = ""
    ) -> ClaudeCliClient:
        return cls(
            rc_config.llm.claude_cli,
            primary_model=rc_config.llm.primary_model,
            fallback_models=tuple(rc_config.llm.fallback_models or ()),
            reasoning_effort=getattr(rc_config.llm, "reasoning_effort", "") or "",
            run_dir=run_dir,
            session_scope=session_scope,
        )

    def _resolve_binary(self) -> str:
        if self._binary:
            return self._binary
        found = shutil.which(self.config.binary)
        if not found:
            raise RuntimeError(
                f"Claude Code CLI not found: {self.config.binary!r} "
                "(not on PATH). Install with: "
                "npm install -g @anthropic-ai/claude-code"
            )
        self._binary = found
        return found

    def preflight(self) -> tuple[bool, str]:
        try:
            binary = self._resolve_binary()
        except RuntimeError as exc:
            return False, str(exc)
        return True, (
            f"OK - claude_cli ready (binary={binary}, "
            f"session={self.config.session_id} → {self._session_uuid})"
        )

    # ------------------------------------------------------------------
    # Public chat interface (mirrors LLMClient.chat signature)
    # ------------------------------------------------------------------

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,  # noqa: ARG002 — accepted for interface parity
        temperature: float | None = None,  # noqa: ARG002 — accepted for interface parity
        json_mode: bool = False,
        system: str | None = None,
        strip_thinking: bool = False,
    ) -> LLMResponse:
        # Effective model: explicit param > head of model chain > CLI default.
        effective_model = model or (self._model_chain[0] if self._model_chain else None)
        from researchclaw.utils.thinking_tags import with_noninteractive_notice

        system = with_noninteractive_notice(system, json_mode=json_mode)
        prompt = self._messages_to_prompt(messages, system=system, json_mode=json_mode)
        try:
            content = self._send(prompt, model=effective_model)
        except Exception as exc:  # noqa: BLE001
            fallback_model = self.config.safeguard_fallback_model
            if (
                fallback_model
                and effective_model
                and effective_model.startswith(_FABLE_MODEL_PREFIX)
                and _is_fable_safeguard_error(str(exc))
            ):
                logger.warning(
                    "claude_cli: %s blocked by AUP safeguards, falling back to %s: %s",
                    effective_model, fallback_model, exc,
                )
                effective_model = fallback_model
                content = self._send(prompt, model=effective_model)
            else:
                raise
        if strip_thinking:
            from researchclaw.utils.thinking_tags import strip_thinking_tags
            content = strip_thinking_tags(content)
        from researchclaw.utils.thinking_tags import detect_output_style_contamination
        _marker = detect_output_style_contamination(content)
        if _marker:
            raise RuntimeError(
                f"claude_cli response contaminated by an interactive "
                f"marker ({_marker!r}) — either the ambient Claude Code "
                f"outputStyle leaked into this headless call (session "
                f"{self.config.session_id!r} -> {self._session_uuid}) "
                f"despite the --settings override (self._output_style="
                f"{self._output_style!r}), or the underlying agent answered "
                f"in its own conversational register regardless of style. "
                f"Refusing to return this as research content; see "
                f"ClaudeCliConfig.output_style and "
                f"detect_output_style_contamination()."
            )
        return LLMResponse(
            content=content,
            model=f"claude_cli:{effective_model or 'default'}",
            finish_reason="stop",
        )

    # ------------------------------------------------------------------
    # Compaction
    # ------------------------------------------------------------------

    def compact(self, *, reason: str = "stage boundary") -> bool:
        """Send ``/compact`` to the session. Returns True on success.

        Loss-tolerant: every stage writes artifacts to disk, so summarizing
        the in-session history between stages is safe.
        """
        if not self._session_initialized:
            # Nothing to compact yet.
            return True
        try:
            logger.info("claude_cli: /compact (%s)", reason)
            self._send("/compact", model=None)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("claude_cli: /compact failed (non-fatal): %s", exc)
            return False

    def close(self) -> None:
        """No-op — the CLI manages session storage itself."""
        return

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _sessions_path(self) -> Path | None:
        return self._cwd / _SESSIONS_FILE if self._cwd is not None else None

    def _session_known(self) -> bool:
        """True if this session may already exist, so ``--resume`` is worth
        trying first. Without a run directory there is no record to consult,
        so assume it does (the conservative, resume-first behaviour)."""
        path = self._sessions_path()
        if path is None:
            return True
        try:
            known = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return isinstance(known, list) and self._session_uuid in known

    def _remember_session(self) -> None:
        path = self._sessions_path()
        if path is None or self._session_known():
            return
        try:
            try:
                known = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                known = []
            if not isinstance(known, list):
                known = []
            known.append(self._session_uuid)
            path.write_text(json.dumps(known), encoding="utf-8")
        except OSError:
            logger.debug("claude_cli: could not record session", exc_info=True)

    def _build_cmd(
        self,
        *,
        prompt: str,
        model: str | None,
        use_resume: bool,
        from_stdin: bool,
    ) -> list[str]:
        binary = self._resolve_binary()
        cmd: list[str] = [binary, "-p"]
        if not from_stdin:
            cmd.append(prompt)
        cmd += [
            "--output-format", self.config.output_format,
            "--dangerously-skip-permissions",
        ]
        if use_resume:
            cmd += ["--resume", self._session_uuid]
        else:
            cmd += ["--session-id", self._session_uuid]
        if model:
            cmd += ["--model", model]
        if self.config.allowed_tools:
            cmd += ["--allowed-tools", self.config.allowed_tools]
        else:
            # ``.chat()`` is a stateless, single-turn text/JSON completion:
            # every caller reads only `.content` and neither expects nor
            # handles tool-use side effects. Left unrestricted, a real
            # Claude Code agent with filesystem access can diverge from
            # that contract -- inspecting on-disk state mid-call and
            # narrating what it finds ("analysis.md already exists, no
            # changes needed") instead of answering from the prompt.
            # Disabling tools by default closes off the capability rather
            # than only detecting its output afterwards. Opt in via
            # ``llm.claude_cli.allowed_tools``.
            cmd += ["--tools", ""]
        if self.config.max_budget_usd > 0:
            cmd += ["--max-budget-usd", str(self.config.max_budget_usd)]
        if self._reasoning_effort:
            cmd += ["--effort", self._reasoning_effort]
        if self._output_style:
            # Overrides whatever .claude/settings*.json sets at the
            # project/local level (e.g. an interactive "Learning" or
            # "Explanatory" style): a headless pipeline call must never
            # inherit a style that injects human-collaboration formatting
            # (like a "★ Insight" callout) into research artifacts.
            cmd += ["--settings", json.dumps({"outputStyle": self._output_style})]
        cmd.extend(self.config.extra_args)
        return cmd

    def _send(self, prompt: str, *, model: str | None) -> str:
        # Sanitize null bytes (subprocess C-string boundary).
        prompt = prompt.replace("\x00", "")
        prompt_bytes = len(prompt.encode("utf-8"))
        # A prompt starting with "-" (e.g. a markdown bullet) passed as argv
        # could be parsed as a CLI flag, so it goes through stdin instead.
        from_stdin = (
            prompt_bytes > _MAX_CLI_PROMPT_BYTES
            or (sys.platform == "win32" and "\n" in prompt)
            or prompt.lstrip().startswith("-")
        )

        # Steady state: session known to exist this process — use --resume.
        if self._session_initialized:
            return self._invoke(
                prompt=prompt, model=model,
                use_resume=True, from_stdin=from_stdin,
            )

        # First call this process. If this run directory has never created
        # the session, it is new: create it directly. Otherwise (or if that
        # fails, e.g. the session exists from another run directory) try
        # --resume a couple of times, which covers transient failures such as
        # lock contention from a concurrent invocation. --session-id can
        # never succeed once the session exists, so after a real --resume
        # chance it is the last resort for an unrecorded-but-missing session.
        # The CLI's "missing session" error text is not stable across
        # versions or locales, so none of this parses it. If everything
        # fails, report every error -- none should mask another.
        create_exc: Exception | None = None
        if not self._session_known():
            try:
                return self._invoke(
                    prompt=prompt, model=model,
                    use_resume=False, from_stdin=from_stdin,
                )
            except ClaudeCliTimeout:
                raise
            except Exception as exc:  # noqa: BLE001
                create_exc = exc
                logger.info(
                    "claude_cli: --session-id create failed (%s); "
                    "trying --resume", exc,
                )

        resume_exc: Exception | None = None
        for attempt in range(1, _RESUME_RETRY_ATTEMPTS + 1):
            try:
                return self._invoke(
                    prompt=prompt, model=model,
                    use_resume=True, from_stdin=from_stdin,
                )
            except ClaudeCliTimeout:
                # A slow call is not a missing session; retrying would just
                # repeat the wait.
                raise
            except Exception as exc:  # noqa: BLE001
                resume_exc = exc
                logger.warning(
                    "claude_cli: --resume attempt %d/%d failed (%s)",
                    attempt, _RESUME_RETRY_ATTEMPTS, exc,
                )
                if attempt < _RESUME_RETRY_ATTEMPTS:
                    time.sleep(_RESUME_RETRY_DELAY_SEC)

        if create_exc is not None:
            raise RuntimeError(
                f"claude_cli: --session-id (create) failed and --resume failed "
                f"after {_RESUME_RETRY_ATTEMPTS} attempt(s) for session "
                f"{self._session_uuid}. "
                f"--session-id error: {create_exc}. "
                f"--resume error: {resume_exc}"
            ) from resume_exc

        try:
            return self._invoke(
                prompt=prompt, model=model,
                use_resume=False, from_stdin=from_stdin,
            )
        except Exception as session_id_exc:  # noqa: BLE001
            raise RuntimeError(
                f"claude_cli: --resume failed after {_RESUME_RETRY_ATTEMPTS} "
                f"attempt(s) and the --session-id fallback also failed for "
                f"session {self._session_uuid}. "
                f"--resume error: {resume_exc}. "
                f"--session-id error: {session_id_exc}"
            ) from session_id_exc

    def _invoke(
        self,
        *,
        prompt: str,
        model: str | None,
        use_resume: bool,
        from_stdin: bool,
    ) -> str:
        cmd = self._build_cmd(
            prompt=prompt, model=model,
            use_resume=use_resume, from_stdin=from_stdin,
        )
        # The prompt is research content (up to ~100 KB when passed as argv):
        # keep it out of the logs.
        logger.info(
            "claude_cli invoking: %s (cwd=%s, from_stdin=%s, prompt_bytes=%d)",
            ["<prompt>" if arg == prompt else arg for arg in cmd],
            self._cwd, from_stdin, len(prompt.encode("utf-8")),
        )
        if self._cwd is not None:
            self._cwd.mkdir(parents=True, exist_ok=True)
        try:
            result = _run_with_heartbeat(
                cmd,
                timeout_sec=self.config.timeout_sec,
                label=f"claude_cli {model or 'default'}",
                input_data=prompt if from_stdin else None,
                cwd=self._cwd,
            )
        except subprocess.TimeoutExpired as exc:
            raise ClaudeCliTimeout(
                f"claude_cli timed out after {self.config.timeout_sec}s"
            ) from exc

        if result.returncode != 0:
            # Some CLI failures (e.g. AUP safeguard blocks) print their only
            # explanation to stdout, not stderr — surface both so callers
            # (and logs) see the real reason instead of a blank message.
            detail = (result.stderr or "").strip() or (result.stdout or "").strip()
            flag = "--resume" if use_resume else "--session-id"
            raise RuntimeError(
                f"claude_cli failed ({flag}, exit {result.returncode}): {detail}"
            )

        # Success path: mark session as initialized.
        self._session_initialized = True
        self._remember_session()
        return self._extract_response(result.stdout)

    def _extract_response(self, raw: str | None) -> str:
        if not raw:
            return ""
        if self.config.output_format == "json":
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                # CLI sometimes wraps with leading log lines; try last line.
                last = raw.strip().splitlines()[-1] if raw.strip() else ""
                try:
                    payload = json.loads(last)
                except json.JSONDecodeError:
                    return raw.strip()
            # Claude Code -p JSON shape: {"type":"result","result":"..."}
            for key in ("result", "text", "content", "message"):
                val = payload.get(key) if isinstance(payload, dict) else None
                if isinstance(val, str):
                    return val
            return json.dumps(payload)
        return raw.strip()

    @staticmethod
    def _messages_to_prompt(
        messages: list[dict[str, str]],
        *,
        system: str | None = None,
        json_mode: bool = False,
    ) -> str:
        parts: list[str] = []
        if system:
            parts.append(f"[System]\n{system}")
        if json_mode:
            parts.append(
                "[System]\nRespond with valid JSON only — no prose, no "
                "code fences."
            )
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                parts.append(f"[System]\n{content}")
            elif role == "assistant":
                parts.append(f"[Previous Response]\n{content}")
            else:
                parts.append(content)
        return "\n\n".join(parts)


def _kill_tree(proc: subprocess.Popen[str]) -> None:
    """Kill the CLI and, on POSIX, every process in its group."""
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    proc.kill()


def _run_with_heartbeat(
    cmd: list[str],
    *,
    timeout_sec: int,
    label: str,
    input_data: str | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run subprocess with periodic progress logs; pipe input_data if given."""
    heartbeat_interval = 30

    proc = subprocess.Popen(
        cmd,
        # Never inherit the orchestrator's stdin: ``claude -p`` reads piped
        # stdin, so an inherited one could stall the call or inject text.
        stdin=subprocess.PIPE if input_data else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        cwd=str(cwd) if cwd is not None else None,
        # Own process group, so a timeout can take down anything the agent
        # spawned (only matters when tools are opted in) and not just the CLI.
        start_new_session=(os.name == "posix"),
    )

    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []

    def _reader(stream: Any, buf: list[str]) -> None:
        try:
            for line in stream:
                buf.append(line)
        except Exception:  # noqa: BLE001
            pass

    t_out = threading.Thread(target=_reader, args=(proc.stdout, stdout_chunks), daemon=True)
    t_err = threading.Thread(target=_reader, args=(proc.stderr, stderr_chunks), daemon=True)
    t_out.start()
    t_err.start()

    # Feed stdin from its own thread, after the readers are running: a child
    # that fills its stdout pipe before it finishes reading stdin can't then
    # deadlock the write, and a hung child can't block past ``timeout_sec``.
    if input_data and proc.stdin:
        def _feed(stream: Any = proc.stdin, data: str = input_data) -> None:
            try:
                stream.write(data)
                stream.close()
            except (OSError, ValueError):
                pass

        threading.Thread(target=_feed, daemon=True).start()

    start = time.monotonic()
    while True:
        # Wake at the heartbeat interval, or sooner if the deadline is nearer,
        # so a timeout shorter than the interval is still enforced on time.
        remaining = max(0.01, timeout_sec - (time.monotonic() - start))
        try:
            proc.wait(timeout=min(heartbeat_interval, remaining))
            break
        except subprocess.TimeoutExpired:
            elapsed = time.monotonic() - start
            if elapsed >= timeout_sec:
                _kill_tree(proc)
                t_out.join(timeout=5)
                t_err.join(timeout=5)
                raise subprocess.TimeoutExpired(
                    cmd, timeout_sec,
                    output="".join(stdout_chunks),
                    stderr="".join(stderr_chunks),
                )
            logger.info(
                "%s still running... %.0fs elapsed (timeout: %ds)",
                label, elapsed, timeout_sec,
            )

    t_out.join(timeout=5)
    t_err.join(timeout=5)

    return subprocess.CompletedProcess(
        args=cmd,
        returncode=proc.returncode or 0,
        stdout="".join(stdout_chunks),
        stderr="".join(stderr_chunks),
    )


