"""Stage 1 (TOPIC_INIT) detects a narrated goal and retries once."""

from __future__ import annotations

from dataclasses import dataclass

from researchclaw.pipeline.stage_impls._topic import _goal_md_missing_required_sections

_FULL_GOAL = """# Research Goal

## Topic
x
## Novel Angle
x
## Scope
x
## SMART Goal
x
## Constraints
x
## Success Criteria
x
"""


def test_complete_goal_passes() -> None:
    assert not _goal_md_missing_required_sections(_FULL_GOAL)


def test_one_missing_section_is_tolerated() -> None:
    assert not _goal_md_missing_required_sections(_FULL_GOAL.replace("## Constraints", "## Limits"))


def test_long_narration_is_flagged_despite_its_length() -> None:
    narrated = "Done. I've created a rigorous goal covering the topic and scope. " * 30
    assert len(narrated) > 600
    assert _goal_md_missing_required_sections(narrated)


@dataclass
class _Resp:
    content: str


class _QueueLLM:
    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.users: list[str] = []

    def chat(self, messages, *, system=None, **kwargs):  # noqa: ANN001
        self.users.append(messages[-1]["content"])
        return _Resp(self.replies.pop(0))


def test_stage_retries_once_with_corrective_instruction(tmp_path) -> None:
    from researchclaw.adapters import AdapterBundle
    from researchclaw.config import RCConfig
    from researchclaw.pipeline.stage_impls._topic import _execute_topic_init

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
    llm = _QueueLLM(["Here is a summary of the goal I prepared, with the topic and scope.", _FULL_GOAL])
    run_dir = tmp_path / "run"
    stage_dir = run_dir / "stage-01"
    stage_dir.mkdir(parents=True)

    _execute_topic_init(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)  # type: ignore[arg-type]

    assert len(llm.users) == 2
    assert "must BE the goal document" in llm.users[1]
    assert "## SMART Goal" in (stage_dir / "goal.md").read_text(encoding="utf-8")
