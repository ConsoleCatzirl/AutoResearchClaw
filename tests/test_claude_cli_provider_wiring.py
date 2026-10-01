"""claude_cli provider wiring: config parsing, factory, health check, compaction."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

from researchclaw.config import RCConfig, validate_config
from researchclaw.llm import build_panel_llms, build_reviewer_llm, create_llm_client
from researchclaw.llm.claude_cli_client import ClaudeCliClient


def _data(tmp_path: Path, llm: dict[str, Any]) -> dict[str, Any]:
    return {
        "project": {"name": "rc-test", "mode": "docs-first"},
        "research": {"topic": "t", "domains": []},
        "runtime": {"timezone": "UTC"},
        "notifications": {"channel": "local"},
        "knowledge_base": {"backend": "markdown", "root": str(tmp_path / "kb")},
        "openclaw_bridge": {},
        "llm": llm,
        "security": {"hitl_required_stages": [5, 9, 20]},
        "experiment": {"mode": "sandbox"},
    }


def _cfg(tmp_path: Path, **extra: Any) -> RCConfig:
    llm = {"provider": "claude_cli", "primary_model": "claude-sonnet-5-5", **extra}
    return RCConfig.from_dict(_data(tmp_path, llm), project_root=tmp_path, check_paths=False)


def test_claude_cli_section_defaults(tmp_path: Path) -> None:
    cli = _cfg(tmp_path).llm.claude_cli
    assert (cli.binary, cli.session_id, cli.output_style) == ("claude", "researchclaw", "default")
    assert cli.auto_compact_granularity == "stage" and cli.cwd == ""


def test_claude_cli_section_parses(tmp_path: Path) -> None:
    cfg = _cfg(
        tmp_path,
        claude_cli={"binary": "/opt/claude", "session_id": "p1",
                    "auto_compact_granularity": "STAGE", "max_budget_usd": 2.5},
    )
    cli = cfg.llm.claude_cli
    assert cli.binary == "/opt/claude" and cli.session_id == "p1"
    assert cli.auto_compact_granularity == "stage" and cli.max_budget_usd == 2.5


def test_validation_needs_no_api_key_or_base_url(tmp_path: Path) -> None:
    result = validate_config(
        _data(tmp_path, {"provider": "claude_cli", "primary_model": "m"}),
        project_root=tmp_path, check_paths=False,
    )
    assert not [e for e in result.errors if "llm." in e]


def test_factory_builds_scoped_client(tmp_path: Path) -> None:
    client = create_llm_client(_cfg(tmp_path), run_dir=tmp_path / "run", session_scope="SYNTHESIS")
    assert isinstance(client, ClaudeCliClient)
    assert client._cwd == tmp_path / "run"
    other = create_llm_client(_cfg(tmp_path), session_scope="HYPOTHESIS_GEN")
    assert client._session_uuid != other._session_uuid


def test_no_separate_reviewer_or_panel(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    assert build_reviewer_llm(cfg) is None
    assert build_panel_llms(cfg) == []


def test_doctor_check_reports_missing_and_present_binary() -> None:
    from researchclaw.health import check_claude_cli

    with patch("shutil.which", return_value=None):
        assert check_claude_cli("claude").status == "fail"
    with patch("shutil.which", return_value="/usr/bin/claude"):
        assert check_claude_cli("claude").status == "pass"


class TestPhaseBoundary:
    def test_last_stage_of_each_phase_only(self) -> None:
        from researchclaw.pipeline.stages import PHASE_MAP, Stage, is_phase_boundary

        for stages in PHASE_MAP.values():
            assert is_phase_boundary(stages[-1])
            assert not any(is_phase_boundary(s) for s in stages[:-1])
        assert isinstance(Stage.TOPIC_INIT, Stage)
