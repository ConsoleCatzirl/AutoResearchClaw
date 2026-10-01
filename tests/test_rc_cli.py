# pyright: reportPrivateUsage=false, reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false, reportUnusedCallResult=false, reportAttributeAccessIssue=false, reportUnknownLambdaType=false
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pytest

from researchclaw import cli as rc_cli
from researchclaw.config import resolve_config_path
from researchclaw.pipeline.executor import StageResult
from researchclaw.pipeline.stages import Stage, StageStatus


def _write_valid_config(path: Path) -> None:
    path.write_text(
        """
project:
  name: demo
  mode: docs-first
research:
  topic: Synthetic benchmark research
runtime:
  timezone: UTC
notifications:
  channel: test
knowledge_base:
  backend: markdown
  root: kb
openclaw_bridge: {}
llm:
  provider: openai-compatible
  base_url: http://localhost:1234/v1
  api_key_env: TEST_KEY
""".strip()
        + "\n",
        encoding="utf-8",
    )


def test_main_with_no_args_returns_zero_and_prints_help(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = rc_cli.main([])
    assert code == 0
    captured = capsys.readouterr()
    assert "ResearchClaw" in captured.out
    assert "usage:" in captured.out


@pytest.mark.parametrize("argv", [["run", "--help"], ["validate", "--help"]])
def test_help_subcommands_exit_zero(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        rc_cli.main(argv)
    assert exc_info.value.code == 0


def test_generate_run_id_format() -> None:
    run_id = rc_cli._generate_run_id("my topic")
    assert run_id.startswith("rc-")
    assert re.fullmatch(r"rc-\d{8}-\d{6}-[0-9a-f]{6}", run_id)


def test_cmd_run_missing_config_returns_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = argparse.Namespace(
        config=str(tmp_path / "missing.yaml"),
        topic=None,
        output=None,
        from_stage=None,
        auto_approve=False,
        skip_preflight=True,
        resume=False,
        skip_noncritical_stage=False,
    )
    code = rc_cli.cmd_run(args)
    assert code == 1
    assert "config file not found" in capsys.readouterr().err


def test_cmd_validate_missing_config_returns_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = argparse.Namespace(
        config=str(tmp_path / "missing.yaml"), no_check_paths=False
    )
    code = rc_cli.cmd_validate(args)
    assert code == 1
    assert "config file not found" in capsys.readouterr().err


def test_cmd_validate_valid_config_returns_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = tmp_path / "config.yaml"
    _write_valid_config(config_path)
    args = argparse.Namespace(config=str(config_path), no_check_paths=True)
    code = rc_cli.cmd_validate(args)
    assert code == 0
    assert "Config validation passed" in capsys.readouterr().out


def test_cmd_run_reports_paused_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "config.yaml"
    _write_valid_config(config_path)
    output_dir = tmp_path / "artifacts" / "paused-run"

    from researchclaw.pipeline import runner as rc_runner

    monkeypatch.setattr(
        rc_runner,
        "execute_pipeline",
        lambda **kwargs: [
            StageResult(
                stage=Stage.TOPIC_INIT,
                status=StageStatus.DONE,
                artifacts=("goal.md",),
            ),
            StageResult(
                stage=Stage.PROBLEM_DECOMPOSE,
                status=StageStatus.PAUSED,
                artifacts=("refinement_log.json",),
                error="ACP prompt timed out after 1800s",
                decision="resume",
            ),
        ],
    )
    monkeypatch.setattr(rc_runner, "read_checkpoint", lambda run_dir: None)

    args = argparse.Namespace(
        config=str(config_path),
        topic=None,
        output=str(output_dir),
        from_stage=None,
        auto_approve=False,
        skip_preflight=True,
        resume=False,
        skip_noncritical_stage=False,
        no_graceful_degradation=False,
    )
    code = rc_cli.cmd_run(args)
    captured = capsys.readouterr()
    assert code == 0
    assert "Pipeline paused:" in captured.out
    assert "1 paused" in captured.out


def test_main_dispatches_run_command(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    def fake_cmd_run(args):
        captured["args"] = args
        return 0

    monkeypatch.setattr(rc_cli, "cmd_run", fake_cmd_run)
    code = rc_cli.main(
        [
            "run",
            "--topic",
            "new topic",
            "--config",
            "cfg.yaml",
            "--output",
            "out-dir",
            "--from-stage",
            "PAPER_OUTLINE",
            "--auto-approve",
        ]
    )
    assert code == 0
    parsed = captured["args"]
    assert parsed.topic == "new topic"
    assert parsed.config == "cfg.yaml"
    assert parsed.output == "out-dir"
    assert parsed.from_stage == "PAPER_OUTLINE"
    assert parsed.auto_approve is True


def test_main_dispatches_validate_command(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    def fake_cmd_validate(args):
        captured["args"] = args
        return 0

    monkeypatch.setattr(rc_cli, "cmd_validate", fake_cmd_validate)
    code = rc_cli.main(["validate", "--config", "cfg.yaml", "--no-check-paths"])
    assert code == 0
    parsed = captured["args"]
    assert parsed.config == "cfg.yaml"
    assert parsed.no_check_paths is True


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--topic", "x", "--config", "c.yaml"],
        ["run", "--output", "out", "--config", "c.yaml"],
        ["run", "--from-stage", "TOPIC_INIT", "--config", "c.yaml"],
        ["run", "--auto-approve", "--config", "c.yaml"],
    ],
)
def test_run_parser_accepts_required_flags(
    argv: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rc_cli, "cmd_run", lambda args: 0)
    assert rc_cli.main(argv) == 0


def test_validate_parser_accepts_config_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rc_cli, "cmd_validate", lambda args: 0)
    assert rc_cli.main(["validate", "--config", "cfg.yaml"]) == 0


# --- resolve_config_path tests ---


def test_resolve_config_finds_arc_yaml_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.arc.yaml").write_text("x: 1\n")
    (tmp_path / "config.yaml").write_text("x: 2\n")
    result = resolve_config_path(None)
    assert result is not None
    assert result.name == "config.arc.yaml"


def test_resolve_config_falls_back_to_config_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("x: 1\n")
    result = resolve_config_path(None)
    assert result is not None
    assert result.name == "config.yaml"


def test_resolve_config_returns_none_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = resolve_config_path(None)
    assert result is None


def test_resolve_config_explicit_path_no_search() -> None:
    result = resolve_config_path("/some/explicit/path.yaml")
    assert result is not None
    assert result == Path("/some/explicit/path.yaml")


# --- cmd_init tests ---


def _write_example_config(path: Path) -> None:
    path.write_text(
        """\
project:
  name: "my-research"
llm:
  provider: "openai"
  base_url: "https://api.openai.com/v1"
  api_key_env: "OPENAI_API_KEY"
  primary_model: "gpt-4o"
  fallback_models:
    - "gpt-4.1"
    - "gpt-4o-mini"
""",
        encoding="utf-8",
    )


def test_cmd_init_creates_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_example_config(tmp_path / "config.researchclaw.example.yaml")
    # Simulate non-TTY (stdin not a tty) → defaults to openai
    monkeypatch.setattr("sys.stdin", type("FakeStdin", (), {"isatty": lambda self: False})())
    args = argparse.Namespace(force=False)
    code = rc_cli.cmd_init(args)
    assert code == 0
    created = tmp_path / "config.arc.yaml"
    assert created.exists()
    content = created.read_text(encoding="utf-8")
    assert 'provider: "openai"' in content
    assert "Created config.arc.yaml" in capsys.readouterr().out


def test_cmd_init_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_example_config(tmp_path / "config.researchclaw.example.yaml")
    (tmp_path / "config.arc.yaml").write_text("existing\n")
    args = argparse.Namespace(force=False)
    code = rc_cli.cmd_init(args)
    assert code == 1
    assert "already exists" in capsys.readouterr().err
    assert (tmp_path / "config.arc.yaml").read_text() == "existing\n"


def test_cmd_init_force_overwrites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_example_config(tmp_path / "config.researchclaw.example.yaml")
    (tmp_path / "config.arc.yaml").write_text("old\n")
    monkeypatch.setattr("sys.stdin", type("FakeStdin", (), {"isatty": lambda self: False})())
    args = argparse.Namespace(force=True)
    code = rc_cli.cmd_init(args)
    assert code == 0
    assert (tmp_path / "config.arc.yaml").read_text(encoding="utf-8") != "old\n"


def test_cmd_init_acp_disables_opencode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """When provider=acp is selected, OpenCode Beast Mode is disabled in the generated config."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.stdin", type("FakeStdin", (), {"isatty": lambda self: True})()
    )
    monkeypatch.setattr("builtins.input", lambda _prompt: "5")
    monkeypatch.setattr(rc_cli, "_prompt_opencode_install", lambda: None)

    args = argparse.Namespace(force=False)
    code = rc_cli.cmd_init(args)
    assert code == 0

    config = (tmp_path / "config.arc.yaml").read_text(encoding="utf-8")
    assert "enabled: false               # Master switch (disabled for ACP)" in config
    assert "enabled: true                # Master switch (default: true)" not in config


def test_cmd_run_missing_config_shows_init_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    args = argparse.Namespace(
        config=None,
        topic=None,
        output=None,
        from_stage=None,
        auto_approve=False,
        skip_preflight=True,
        resume=False,
        skip_noncritical_stage=False,
    )
    code = rc_cli.cmd_run(args)
    assert code == 1
    assert "researchclaw init" in capsys.readouterr().err


def test_resume_finds_existing_checkpoint_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """BUG-119: --resume without --output should find the latest checkpoint dir."""
    import hashlib
    import json

    monkeypatch.chdir(tmp_path)

    # Write a valid config
    config_path = tmp_path / "config.arc.yaml"
    _write_valid_config(config_path)

    # Create a fake previous run directory with a checkpoint
    topic = "Synthetic benchmark research"  # matches _write_valid_config
    topic_hash = hashlib.sha256(topic.encode()).hexdigest()[:6]
    old_run_dir = tmp_path / "artifacts" / f"rc-20260319-100000-{topic_hash}"
    old_run_dir.mkdir(parents=True)
    (old_run_dir / "checkpoint.json").write_text(
        json.dumps({"last_completed_stage": 5, "last_completed_name": "HYPOTHESIS_GEN",
                     "run_id": old_run_dir.name, "timestamp": "2026-03-19T10:00:00Z"})
    )

    # Mock execute_pipeline so we don't actually run
    import researchclaw.pipeline.runner as runner_mod
    monkeypatch.setattr(runner_mod, "execute_pipeline", lambda **kw: [])

    # Also mock preflight
    from unittest.mock import MagicMock
    mock_client = MagicMock()
    mock_client.preflight.return_value = (True, "OK")
    import researchclaw.llm as llm_mod
    monkeypatch.setattr(llm_mod, "create_llm_client", lambda cfg: mock_client)

    args = argparse.Namespace(
        config=str(config_path),
        topic=None,
        output=None,
        from_stage=None,
        auto_approve=False,
        skip_preflight=True,
        resume=True,
        skip_noncritical_stage=False,
        no_graceful_degradation=False,
    )
    rc_cli.cmd_run(args)
    captured = capsys.readouterr()
    assert "Found existing run" in captured.out
    assert old_run_dir.name in captured.out


def test_resume_no_checkpoint_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """BUG-119: --resume with no matching checkpoint should warn and start new."""
    monkeypatch.chdir(tmp_path)

    config_path = tmp_path / "config.arc.yaml"
    _write_valid_config(config_path)

    # Create empty artifacts dir (no checkpoints)
    (tmp_path / "artifacts").mkdir()

    import researchclaw.pipeline.runner as runner_mod
    monkeypatch.setattr(runner_mod, "execute_pipeline", lambda **kw: [])

    from unittest.mock import MagicMock
    mock_client = MagicMock()
    mock_client.preflight.return_value = (True, "OK")
    import researchclaw.llm as llm_mod
    monkeypatch.setattr(llm_mod, "create_llm_client", lambda cfg: mock_client)

    args = argparse.Namespace(
        config=str(config_path),
        topic=None,
        output=None,
        from_stage=None,
        auto_approve=False,
        skip_preflight=True,
        resume=True,
        skip_noncritical_stage=False,
        no_graceful_degradation=False,
    )
    rc_cli.cmd_run(args)
    captured = capsys.readouterr()
    assert "no checkpoint found" in captured.err


def test_main_dispatches_init(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    def fake_cmd_init(args):
        captured["args"] = args
        return 0

    monkeypatch.setattr(rc_cli, "cmd_init", fake_cmd_init)
    code = rc_cli.main(["init", "--force"])
    assert code == 0
    assert captured["args"].force is True




# ---------------------------------------------------------------------------
# Per-paper artifact directory uniqueness
#
# Multiple papers share this same codebase and ``artifacts/`` root, so
# these tests verify two distinct papers never resolve to the same run
# directory, and that a single paper always resolves back to its own
# stable directory rather than drifting to a new timestamped one.
# ---------------------------------------------------------------------------


def _load_config_with_paper_id(config_path: Path, paper_id: str) -> object:
    import dataclasses

    from researchclaw.config import RCConfig

    config = RCConfig.load(config_path, check_paths=False)
    return dataclasses.replace(
        config,
        research_web=dataclasses.replace(config.research_web, paper_id=paper_id),
    )


class TestPaperScopedRunDir:
    def test_no_paper_id_returns_none(self, tmp_path: Path) -> None:
        from researchclaw.config import RCConfig

        config_path = tmp_path / "config.arc.yaml"
        _write_valid_config(config_path)
        config = RCConfig.load(config_path, check_paths=False)
        assert rc_cli._paper_scoped_run_dir(config, output=None) is None

    def test_paper_id_yields_stable_directory(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.arc.yaml"
        _write_valid_config(config_path)
        config = _load_config_with_paper_id(config_path, "PaperA")
        result = rc_cli._paper_scoped_run_dir(config, output=None)
        assert result is not None
        run_dir, run_id = result
        assert run_dir == Path("artifacts") / "PaperA"
        assert run_id == "PaperA"

    def test_distinct_paper_ids_yield_distinct_directories(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.arc.yaml"
        _write_valid_config(config_path)
        a_config = _load_config_with_paper_id(config_path, "PaperA")
        b_config = _load_config_with_paper_id(config_path, "PaperB")

        a_dir, _ = rc_cli._paper_scoped_run_dir(a_config, output=None)
        b_dir, _ = rc_cli._paper_scoped_run_dir(b_config, output=None)

        assert a_dir != b_dir

    def test_same_paper_id_is_idempotent_across_calls(self, tmp_path: Path) -> None:
        """Resolving the same paper twice (e.g. two pipeline runs) must
        always land back on the same directory, not a fresh one."""
        config_path = tmp_path / "config.arc.yaml"
        _write_valid_config(config_path)
        config = _load_config_with_paper_id(config_path, "PaperA")

        first, first_id = rc_cli._paper_scoped_run_dir(config, output=None)
        second, second_id = rc_cli._paper_scoped_run_dir(config, output=None)

        assert first == second
        assert first_id == second_id

    def test_explicit_output_overrides_paper_scoping(self, tmp_path: Path) -> None:
        """--output is an explicit escape hatch and takes priority over
        the stable per-paper directory."""
        config_path = tmp_path / "config.arc.yaml"
        _write_valid_config(config_path)
        config = _load_config_with_paper_id(config_path, "PaperA")
        assert rc_cli._paper_scoped_run_dir(config, output="custom/dir") is None


class TestFindResumableRunDir:
    def test_no_artifacts_dir_returns_none(self, tmp_path: Path) -> None:
        result = rc_cli._find_resumable_run_dir(
            "some topic", artifacts_root=tmp_path / "artifacts"
        )
        assert result is None

    def test_finds_matching_topic_hash(self, tmp_path: Path) -> None:
        import hashlib
        import json

        artifacts = tmp_path / "artifacts"
        artifacts.mkdir()
        topic = "my unique research topic"
        topic_hash = hashlib.sha256(topic.encode()).hexdigest()[:6]
        run_dir = artifacts / f"rc-20260101-000000-{topic_hash}"
        run_dir.mkdir()
        (run_dir / "checkpoint.json").write_text(json.dumps({"last_completed_stage": 3}))

        result = rc_cli._find_resumable_run_dir(topic, artifacts_root=artifacts)
        assert result == run_dir

    def test_ignores_other_topics_directories(self, tmp_path: Path) -> None:
        """A directory matching a DIFFERENT topic's hash must never be
        picked up — two topics running around the same time must not
        collide on each other's checkpoint."""
        import hashlib
        import json

        artifacts = tmp_path / "artifacts"
        artifacts.mkdir()
        topic_a = "topic alpha"
        topic_b = "topic beta"
        hash_b = hashlib.sha256(topic_b.encode()).hexdigest()[:6]

        other_run_dir = artifacts / f"rc-20260101-000000-{hash_b}"
        other_run_dir.mkdir()
        (other_run_dir / "checkpoint.json").write_text(json.dumps({"last_completed_stage": 3}))

        result = rc_cli._find_resumable_run_dir(topic_a, artifacts_root=artifacts)
        assert result is None

    def test_picks_newest_when_multiple_match(self, tmp_path: Path) -> None:
        import hashlib
        import json

        artifacts = tmp_path / "artifacts"
        artifacts.mkdir()
        topic = "shared topic"
        topic_hash = hashlib.sha256(topic.encode()).hexdigest()[:6]

        older = artifacts / f"rc-20260101-000000-{topic_hash}"
        newer = artifacts / f"rc-20260601-000000-{topic_hash}"
        for d in (older, newer):
            d.mkdir()
            (d / "checkpoint.json").write_text(json.dumps({"last_completed_stage": 3}))

        result = rc_cli._find_resumable_run_dir(topic, artifacts_root=artifacts)
        assert result == newer

    def test_ignores_directories_without_checkpoint(self, tmp_path: Path) -> None:
        import hashlib

        artifacts = tmp_path / "artifacts"
        artifacts.mkdir()
        topic = "incomplete topic"
        topic_hash = hashlib.sha256(topic.encode()).hexdigest()[:6]
        (artifacts / f"rc-20260101-000000-{topic_hash}").mkdir()  # no checkpoint.json

        result = rc_cli._find_resumable_run_dir(topic, artifacts_root=artifacts)
        assert result is None


def test_cmd_run_two_papers_write_to_disjoint_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end: two configs with different paper_ids, run back to
    back, must produce two separate run directories under artifacts/ —
    neither paper's stage artifacts land in the other's directory."""
    import dataclasses
    from unittest.mock import MagicMock

    monkeypatch.chdir(tmp_path)

    config_path = tmp_path / "config.arc.yaml"
    _write_valid_config(config_path)

    import researchclaw.pipeline.runner as runner_mod
    seen_run_dirs: list[Path] = []

    def _fake_execute_pipeline(**kw):
        seen_run_dirs.append(kw["run_dir"])
        return []

    monkeypatch.setattr(runner_mod, "execute_pipeline", _fake_execute_pipeline)

    mock_client = MagicMock()
    mock_client.preflight.return_value = (True, "OK")
    import researchclaw.llm as llm_mod
    monkeypatch.setattr(llm_mod, "create_llm_client", lambda cfg: mock_client)

    def _run_for_paper(paper_id: str) -> None:
        args = argparse.Namespace(
            config=str(config_path),
            topic=None,
            output=None,
            from_stage=None,
            auto_approve=True,
            skip_preflight=True,
            resume=False,
            skip_noncritical_stage=False,
            no_graceful_degradation=False,
        )
        # Patch RCConfig.load to inject this paper's paper_id, mirroring
        # what a real per-paper config file's research_web block would do.
        from researchclaw.config import RCConfig
        orig_load = RCConfig.load

        def _fake_load(path, **kwargs):
            cfg = orig_load(path, **kwargs)
            return dataclasses.replace(
                cfg,
                research_web=dataclasses.replace(cfg.research_web, paper_id=paper_id),
            )

        monkeypatch.setattr(RCConfig, "load", staticmethod(_fake_load))
        rc_cli.cmd_run(args)
        monkeypatch.setattr(RCConfig, "load", orig_load)

    _run_for_paper("PaperAlpha")
    _run_for_paper("PaperBeta")

    assert len(seen_run_dirs) == 2
    assert seen_run_dirs[0] != seen_run_dirs[1]
    assert seen_run_dirs[0] == Path("artifacts") / "PaperAlpha"
    assert seen_run_dirs[1] == Path("artifacts") / "PaperBeta"
