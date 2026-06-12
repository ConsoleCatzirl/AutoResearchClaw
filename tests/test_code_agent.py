"""Tests for the advanced multi-phase code generation agent (F-02)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from researchclaw.llm.client import LLMResponse
from researchclaw.pipeline.code_agent import (
    CodeAgent,
    CodeAgentConfig,
    CodeAgentResult,
    SolutionNode,
    _SimpleResult,
)
from researchclaw.prompts import PromptManager


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


class FakeLLM:
    """Fake LLM client that returns configurable responses."""

    def __init__(self, responses: list[str] | None = None):
        self.calls: list[dict[str, Any]] = []
        self._responses = list(responses or [])
        self._call_idx = 0

    def chat(self, messages: list[dict], **kwargs: Any) -> LLMResponse:
        self.calls.append({"messages": messages, **kwargs})
        if self._responses:
            text = self._responses[min(self._call_idx, len(self._responses) - 1)]
        else:
            text = '```filename:main.py\nprint("hello")\n```'
        self._call_idx += 1
        return LLMResponse(content=text, model="fake-model")


@dataclass
class FakeSandboxResult:
    returncode: int = 0
    stdout: str = "primary_metric: 0.95"
    stderr: str = ""
    elapsed_sec: float = 1.0
    metrics: dict[str, object] = field(default_factory=dict)
    timed_out: bool = False


class FakeSandbox:
    """Fake sandbox for testing."""

    def __init__(self, results: list[FakeSandboxResult] | None = None):
        self.runs: list[Path] = []
        self._results = list(results or [FakeSandboxResult()])
        self._run_idx = 0

    def run_project(
        self, project_dir: Path, *, entry_point: str = "main.py",
        timeout_sec: int = 300,
    ) -> FakeSandboxResult:
        self.runs.append(project_dir)
        result = self._results[min(self._run_idx, len(self._results) - 1)]
        self._run_idx += 1
        return result


@pytest.fixture()
def stage_dir(tmp_path: Path) -> Path:
    d = tmp_path / "stage-10"
    d.mkdir()
    return d


@pytest.fixture()
def pm() -> PromptManager:
    return PromptManager()


# ---------------------------------------------------------------------------
# CodeAgentConfig tests
# ---------------------------------------------------------------------------


class TestCodeAgentConfig:
    def test_default_values(self) -> None:
        cfg = CodeAgentConfig()
        assert cfg.enabled is True
        assert cfg.architecture_planning is True
        assert cfg.exec_fix_max_iterations == 3
        assert cfg.tree_search_enabled is False
        assert cfg.review_max_rounds == 2

    def test_custom_values(self) -> None:
        cfg = CodeAgentConfig(
            enabled=False,
            exec_fix_max_iterations=5,
            tree_search_enabled=True,
            tree_search_candidates=5,
        )
        assert cfg.enabled is False
        assert cfg.exec_fix_max_iterations == 5
        assert cfg.tree_search_enabled is True
        assert cfg.tree_search_candidates == 5


# ---------------------------------------------------------------------------
# Phase 1: Architecture Planning
# ---------------------------------------------------------------------------


class TestPhase1Architecture:
    def test_architecture_planning_produces_spec(
        self, stage_dir: Path, pm: PromptManager,
    ) -> None:
        arch_yaml = (
            "```yaml\nfiles:\n  - name: main.py\n    purpose: entry point\n"
            "  - name: models.py\n    purpose: models\n```"
        )
        code = '```filename:main.py\nprint("metric: 1.0")\n```'
        # reviewer approves immediately
        review = '{"verdict": "APPROVE", "score": 8, "critical_issues": []}'
        llm = FakeLLM(responses=[arch_yaml, code, review])

        agent = CodeAgent(
            llm=llm, prompts=pm,
            config=CodeAgentConfig(architecture_planning=True),
            stage_dir=stage_dir,
        )
        result = agent.generate(
            topic="test topic", exp_plan="objectives: test",
            metric="accuracy", pkg_hint="numpy, torch",
        )

        assert result.architecture_spec
        assert "main.py" in result.architecture_spec
        assert result.files
        assert result.total_llm_calls >= 2  # arch + codegen + review

    def test_architecture_planning_disabled(
        self, stage_dir: Path, pm: PromptManager,
    ) -> None:
        code = '```filename:main.py\nprint("metric: 1.0")\n```'
        review = '{"verdict": "APPROVE", "score": 9, "critical_issues": []}'
        llm = FakeLLM(responses=[code, review])

        agent = CodeAgent(
            llm=llm, prompts=pm,
            config=CodeAgentConfig(architecture_planning=False),
            stage_dir=stage_dir,
        )
        result = agent.generate(
            topic="test", exp_plan="plan", metric="m", pkg_hint="",
        )

        assert result.architecture_spec == ""
        assert result.files
        # First call should be code_generation, not the architecture planning prompt
        first_call_user = llm.calls[0]["messages"][0]["content"]
        # The architecture planning prompt has "Design the architecture" phrasing
        assert "design the architecture for an experiment" not in first_call_user.lower()


# ---------------------------------------------------------------------------
# Phase 2: Execution-in-the-Loop
# ---------------------------------------------------------------------------


class TestPhase2ExecFix:
    def test_exec_fix_loop_fixes_crashing_code(
        self, stage_dir: Path, pm: PromptManager,
    ) -> None:
        # Initial code crashes, then fix succeeds
        initial_code = '```filename:main.py\nraise RuntimeError("bug")\n```'
        fixed_code = '```filename:main.py\nprint("metric: 1.0")\n```'
        review = '{"verdict": "APPROVE", "score": 8, "critical_issues": []}'
        llm = FakeLLM(responses=[
            initial_code,  # phase 2: initial generation (no arch)
            fixed_code,    # phase 2: exec-fix iteration
            review,        # phase 4: review
        ])

        sandbox_results = [
            FakeSandboxResult(returncode=1, stderr="RuntimeError: bug"),
            FakeSandboxResult(returncode=0, stdout="metric: 1.0"),
        ]
        fake_sandbox = FakeSandbox(results=sandbox_results)

        agent = CodeAgent(
            llm=llm, prompts=pm,
            config=CodeAgentConfig(
                architecture_planning=False,
                exec_fix_max_iterations=3,
            ),
            stage_dir=stage_dir,
            sandbox_factory=lambda cfg, wd: fake_sandbox,
            experiment_config=None,
        )
        result = agent.generate(
            topic="test", exp_plan="plan", metric="metric", pkg_hint="",
        )

        assert result.files
        assert result.total_sandbox_runs >= 1

    def test_exec_fix_skipped_without_sandbox(
        self, stage_dir: Path, pm: PromptManager,
    ) -> None:
        code = '```filename:main.py\nprint("m: 1")\n```'
        review = '{"verdict": "APPROVE", "score": 9, "critical_issues": []}'
        llm = FakeLLM(responses=[code, review])

        agent = CodeAgent(
            llm=llm, prompts=pm,
            config=CodeAgentConfig(architecture_planning=False),
            stage_dir=stage_dir,
            sandbox_factory=None,
        )
        result = agent.generate(
            topic="t", exp_plan="p", metric="m", pkg_hint="",
        )

        assert result.total_sandbox_runs == 0
        assert result.files

    def test_exec_fix_max_iterations_respected(
        self, stage_dir: Path, pm: PromptManager,
    ) -> None:
        code = '```filename:main.py\nraise RuntimeError("persistent")\n```'
        review = '{"verdict": "APPROVE", "score": 5, "critical_issues": []}'
        llm = FakeLLM(responses=[code, code, code, code, review])

        always_crash = FakeSandbox(
            results=[FakeSandboxResult(returncode=1, stderr="RuntimeError")]
        )

        agent = CodeAgent(
            llm=llm, prompts=pm,
            config=CodeAgentConfig(
                architecture_planning=False,
                exec_fix_max_iterations=2,
            ),
            stage_dir=stage_dir,
            sandbox_factory=lambda cfg, wd: always_crash,
            experiment_config=None,
        )
        result = agent.generate(
            topic="t", exp_plan="p", metric="m", pkg_hint="",
        )

        # Should have exactly 2 sandbox runs (max iterations)
        assert result.total_sandbox_runs == 2


# ---------------------------------------------------------------------------
# Phase 3: Solution Tree Search
# ---------------------------------------------------------------------------


class TestPhase3TreeSearch:
    def test_tree_search_generates_multiple_candidates(
        self, stage_dir: Path, pm: PromptManager,
    ) -> None:
        code_a = '```filename:main.py\nprint("metric: 0.5")\n```'
        code_b = '```filename:main.py\nprint("metric: 0.9")\n```'
        review = '{"verdict": "APPROVE", "score": 9, "critical_issues": []}'
        llm = FakeLLM(responses=[code_a, code_b, review])

        sandbox = FakeSandbox(results=[
            FakeSandboxResult(returncode=0, stdout="metric: 0.5",
                              metrics={"metric": 0.5}),
            FakeSandboxResult(returncode=0, stdout="metric: 0.9",
                              metrics={"metric": 0.9}),
        ])

        agent = CodeAgent(
            llm=llm, prompts=pm,
            config=CodeAgentConfig(
                architecture_planning=False,
                tree_search_enabled=True,
                tree_search_candidates=2,
                tree_search_max_depth=1,
            ),
            stage_dir=stage_dir,
            sandbox_factory=lambda cfg, wd: sandbox,
            experiment_config=None,
        )
        result = agent.generate(
            topic="t", exp_plan="p", metric="metric", pkg_hint="",
        )

        assert result.tree_nodes_explored >= 2
        assert result.files

    def test_tree_search_fixes_crashing_candidates(
        self, stage_dir: Path, pm: PromptManager,
    ) -> None:
        crash_code = '```filename:main.py\nraise ValueError("x")\n```'
        fixed_code = '```filename:main.py\nprint("metric: 1.0")\n```'
        review = '{"verdict": "APPROVE", "score": 8, "critical_issues": []}'
        llm = FakeLLM(responses=[
            crash_code,    # candidate 0
            crash_code,    # candidate 1
            fixed_code,    # fix for candidate 0
            fixed_code,    # fix for candidate 1
            review,        # review
        ])

        results_seq = [
            FakeSandboxResult(returncode=1, stderr="ValueError: x"),
            FakeSandboxResult(returncode=1, stderr="ValueError: x"),
            FakeSandboxResult(returncode=0, stdout="metric: 1.0"),
            FakeSandboxResult(returncode=0, stdout="metric: 1.0"),
        ]
        sandbox = FakeSandbox(results=results_seq)

        agent = CodeAgent(
            llm=llm, prompts=pm,
            config=CodeAgentConfig(
                architecture_planning=False,
                tree_search_enabled=True,
                tree_search_candidates=2,
                tree_search_max_depth=2,
            ),
            stage_dir=stage_dir,
            sandbox_factory=lambda cfg, wd: sandbox,
            experiment_config=None,
        )
        result = agent.generate(
            topic="t", exp_plan="p", metric="metric", pkg_hint="",
        )

        assert result.tree_nodes_explored >= 2


# ---------------------------------------------------------------------------
# Phase 4: Multi-Agent Review
# ---------------------------------------------------------------------------


class TestPhase4Review:
    def test_review_approves_on_first_round(
        self, stage_dir: Path, pm: PromptManager,
    ) -> None:
        code = '```filename:main.py\nprint("m: 1")\n```'
        review = '{"verdict": "APPROVE", "score": 9, "critical_issues": []}'
        llm = FakeLLM(responses=[code, review])

        agent = CodeAgent(
            llm=llm, prompts=pm,
            config=CodeAgentConfig(
                architecture_planning=False,
                review_max_rounds=2,
            ),
            stage_dir=stage_dir,
        )
        result = agent.generate(
            topic="t", exp_plan="p", metric="m", pkg_hint="",
        )

        assert result.review_rounds == 1

    def test_review_triggers_fix_on_critical_issues(
        self, stage_dir: Path, pm: PromptManager,
    ) -> None:
        code = '```filename:main.py\nprint("m: 1")\n```'
        review1 = json.dumps({
            "verdict": "REVISE",
            "score": 3,
            "critical_issues": ["Missing seed handling", "Wrong metric name"],
            "suggestions": [],
        })
        fixed = '```filename:main.py\nimport random\nrandom.seed(42)\nprint("m: 1")\n```'
        review2 = '{"verdict": "APPROVE", "score": 8, "critical_issues": []}'
        llm = FakeLLM(responses=[code, review1, fixed, review2])

        agent = CodeAgent(
            llm=llm, prompts=pm,
            config=CodeAgentConfig(
                architecture_planning=False,
                review_max_rounds=3,
                hard_validation=False,  # Test focuses on review, not validation
            ),
            stage_dir=stage_dir,
        )
        result = agent.generate(
            topic="t", exp_plan="p", metric="m", pkg_hint="",
        )

        assert result.review_rounds == 2
        assert result.total_llm_calls == 4  # codegen + review1 + fix + review2

    def test_review_disabled(
        self, stage_dir: Path, pm: PromptManager,
    ) -> None:
        code = '```filename:main.py\nprint("m: 1")\n```'
        llm = FakeLLM(responses=[code])

        agent = CodeAgent(
            llm=llm, prompts=pm,
            config=CodeAgentConfig(
                architecture_planning=False,
                review_max_rounds=0,
                hard_validation=False,  # Test focuses on review, not validation
            ),
            stage_dir=stage_dir,
        )
        result = agent.generate(
            topic="t", exp_plan="p", metric="m", pkg_hint="",
        )

        assert result.review_rounds == 0
        assert result.total_llm_calls == 1  # only codegen


# ---------------------------------------------------------------------------
# Full pipeline tests
# ---------------------------------------------------------------------------


class TestFullPipeline:
    def test_all_phases_end_to_end(
        self, stage_dir: Path, pm: PromptManager,
    ) -> None:
        arch = "```yaml\nfiles:\n  - name: main.py\n```"
        code = '```filename:main.py\nprint("acc: 0.9")\n```'
        review = '{"verdict": "APPROVE", "score": 9, "critical_issues": []}'
        llm = FakeLLM(responses=[arch, code, review])

        sandbox = FakeSandbox(results=[
            FakeSandboxResult(returncode=0, stdout="acc: 0.9"),
        ])

        agent = CodeAgent(
            llm=llm, prompts=pm,
            config=CodeAgentConfig(
                architecture_planning=True,
                exec_fix_max_iterations=2,
                review_max_rounds=1,
            ),
            stage_dir=stage_dir,
            sandbox_factory=lambda cfg, wd: sandbox,
            experiment_config=None,
        )
        result = agent.generate(
            topic="image classification", exp_plan="test plan",
            metric="accuracy", pkg_hint="torch",
        )

        assert result.architecture_spec
        assert "main.py" in result.files
        assert result.total_llm_calls >= 3  # arch + code + review
        assert result.total_sandbox_runs >= 1
        assert result.review_rounds == 1
        assert result.validation_log

    def test_agent_writes_attempt_directories(
        self, stage_dir: Path, pm: PromptManager,
    ) -> None:
        code = '```filename:main.py\nprint("x: 1")\n```'
        review = '{"verdict": "APPROVE", "score": 9, "critical_issues": []}'
        llm = FakeLLM(responses=[code, review])

        sandbox = FakeSandbox()

        agent = CodeAgent(
            llm=llm, prompts=pm,
            config=CodeAgentConfig(architecture_planning=False),
            stage_dir=stage_dir,
            sandbox_factory=lambda cfg, wd: sandbox,
            experiment_config=None,
        )
        result = agent.generate(
            topic="t", exp_plan="p", metric="x", pkg_hint="",
        )

        attempt_dir = stage_dir / "agent_runs" / "attempt_001"
        assert attempt_dir.exists()
        assert (attempt_dir / "main.py").exists()


# ---------------------------------------------------------------------------
# SolutionNode and scoring
# ---------------------------------------------------------------------------


class TestSolutionNodeScoring:
    def test_score_running_node(self) -> None:
        node = SolutionNode(
            node_id="test",
            files={"main.py": "x"},
            runs_ok=True,
            stdout="lots of output " * 20,
            metrics={"metric": 0.95},
        )
        score = CodeAgent._score_node(node, "metric")
        assert score >= 2.0  # runs_ok(1.0) + output(0.3) + metrics(0.5) + key(0.5)

    def test_score_crashing_node(self) -> None:
        node = SolutionNode(
            node_id="test",
            files={"main.py": "x"},
            runs_ok=False,
            stderr="Error: something broke",
        )
        score = CodeAgent._score_node(node, "metric")
        assert score == 0.0  # no runs_ok, error penalty, max(0)

    def test_score_partial_output(self) -> None:
        node = SolutionNode(
            node_id="test",
            files={"main.py": "x"},
            runs_ok=True,
            stdout="short",
            metrics={},
        )
        score = CodeAgent._score_node(node, "metric")
        assert score == 1.0  # only runs_ok


# ---------------------------------------------------------------------------
# Helper methods
# ---------------------------------------------------------------------------


class TestHelpers:
    def test_format_files(self) -> None:
        files = {"main.py": "print(1)", "utils.py": "x = 2"}
        formatted = CodeAgent._format_files(files)
        assert "```filename:main.py" in formatted
        assert "```filename:utils.py" in formatted
        assert "print(1)" in formatted

    def test_parse_json_direct(self) -> None:
        result = CodeAgent._parse_json('{"score": 5}')
        assert result == {"score": 5}

    def test_parse_json_fenced(self) -> None:
        text = 'Some text\n```json\n{"verdict": "APPROVE"}\n```\nmore text'
        result = CodeAgent._parse_json(text)
        assert result == {"verdict": "APPROVE"}

    def test_parse_json_embedded(self) -> None:
        text = 'The review is: {"score": 7, "verdict": "REVISE"} end'
        result = CodeAgent._parse_json(text)
        assert result is not None
        assert result["score"] == 7

    def test_parse_json_invalid(self) -> None:
        result = CodeAgent._parse_json("not json at all")
        assert result is None

    def test_simple_result_defaults(self) -> None:
        r = _SimpleResult()
        assert r.returncode == 1
        assert r.stdout == ""
        assert r.timed_out is False


# ---------------------------------------------------------------------------
# Config integration test
# ---------------------------------------------------------------------------


class TestConfigIntegration:
    def test_code_agent_config_in_experiment_config(self) -> None:
        from researchclaw.config import CodeAgentConfig, ExperimentConfig

        exp = ExperimentConfig()
        assert hasattr(exp, "code_agent")
        assert isinstance(exp.code_agent, CodeAgentConfig)
        assert exp.code_agent.enabled is True

    def test_code_agent_config_from_dict(self, tmp_path: Path) -> None:
        from researchclaw.config import RCConfig

        data = {
            "project": {"name": "test", "mode": "docs-first"},
            "research": {
                "topic": "test",
                "domains": ["ml"],
                "daily_paper_count": 1,
                "quality_threshold": 7.0,
            },
            "runtime": {"timezone": "UTC"},
            "notifications": {
                "channel": "local",
                "on_stage_start": True,
                "on_stage_fail": False,
                "on_gate_required": True,
            },
            "knowledge_base": {
                "backend": "markdown",
                "root": str(tmp_path / "kb"),
            },
            "openclaw_bridge": {"use_memory": True, "use_message": True},
            "llm": {
                "provider": "openai-compatible",
                "base_url": "http://localhost:1234/v1",
                "api_key_env": "TEST",
                "api_key": "test-key",
                "primary_model": "test",
                "fallback_models": [],
            },
            "experiment": {
                "mode": "sandbox",
                "code_agent": {
                    "enabled": False,
                    "tree_search_enabled": True,
                    "tree_search_candidates": 5,
                },
            },
        }
        cfg = RCConfig.from_dict(data, project_root=tmp_path, check_paths=False)
        assert cfg.experiment.code_agent.enabled is False
        assert cfg.experiment.code_agent.tree_search_enabled is True
        assert cfg.experiment.code_agent.tree_search_candidates == 5


# ---------------------------------------------------------------------------
# Prompts integration test
# ---------------------------------------------------------------------------


class TestPromptsIntegration:
    def test_architecture_planning_prompt_exists(self, pm: PromptManager) -> None:
        sp = pm.sub_prompt(
            "architecture_planning",
            topic="image classification",
            exp_plan="test plan",
            metric="accuracy",
        )
        assert "architect" in sp.system.lower()
        assert "accuracy" in sp.user
        assert "image classification" in sp.user

    def test_code_exec_fix_prompt_exists(self, pm: PromptManager) -> None:
        sp = pm.sub_prompt(
            "code_exec_fix",
            stderr="ImportError: no module named foo",
            stdout_tail="loading data...",
            returncode="1",
            files_context="```filename:main.py\nimport foo\n```",
        )
        assert "debug" in sp.system.lower() or "fix" in sp.system.lower()
        assert "ImportError" in sp.user

    def test_code_reviewer_prompt_exists(self, pm: PromptManager) -> None:
        sp = pm.sub_prompt(
            "code_reviewer",
            topic="RL",
            exp_plan="test plan",
            metric="reward",
            files_context="```filename:main.py\nprint('hi')\n```",
        )
        assert "review" in sp.system.lower()
        assert "reward" in sp.user
        assert "APPROVE" in sp.user or "REVISE" in sp.user


# ──────────────────────────────────────────────────────────────────────
# Phase 1 blueprint response capture
# ──────────────────────────────────────────────────────────────────────


def _minimal_blueprint_yaml() -> str:
    """Minimal blueprint that passes _is_valid_blueprint (>=2 files w/ order)."""
    return (
        "```yaml\n"
        "files:\n"
        "  - name: config.py\n"
        "    generation_order: 1\n"
        "    purpose: Hyperparameters\n"
        "  - name: main.py\n"
        "    generation_order: 2\n"
        "    purpose: Entry point\n"
        "```\n"
    )


class TestBlueprintResponseCapture:
    """Phase 1 writes raw + meta artifacts so silent fallbacks are
    diagnosable. Mirrors the stage-3/stage-5 instrumentation pattern."""

    def _make_agent(
        self, pm: PromptManager, stage_dir: Path, *, content: str
    ) -> CodeAgent:
        cfg = CodeAgentConfig(
            architecture_planning=True,
            sequential_generation=False,
            tree_search_enabled=False,
            hard_validation=False,
            exec_fix_max_iterations=0,
            review_max_rounds=0,
        )
        llm = FakeLLM(responses=[
            content,                                    # blueprint
            '```filename:main.py\nprint("ok")\n```',    # codegen
        ])
        return CodeAgent(
            llm=llm, prompts=pm, config=cfg, stage_dir=stage_dir,
            sandbox_factory=None,
        )

    def test_raw_response_persisted_verbatim(
        self, pm: PromptManager, stage_dir: Path
    ) -> None:
        agent = self._make_agent(
            pm, stage_dir, content=_minimal_blueprint_yaml(),
        )
        _ = agent.generate(topic="t", exp_plan="p", metric="m", pkg_hint="")
        raw = (stage_dir / "blueprint_response.raw.txt").read_text(encoding="utf-8")
        assert raw == _minimal_blueprint_yaml()

    def test_meta_records_clean_parse(
        self, pm: PromptManager, stage_dir: Path
    ) -> None:
        agent = self._make_agent(
            pm, stage_dir, content=_minimal_blueprint_yaml(),
        )
        _ = agent.generate(topic="t", exp_plan="p", metric="m", pkg_hint="")
        meta = json.loads(
            (stage_dir / "blueprint_response.meta.json").read_text(encoding="utf-8")
        )
        assert meta["yaml_fence_matched"] is True
        assert meta["blueprint_parsed"] is True
        assert meta["blueprint_n_files"] == 2
        assert meta["max_tokens_requested"] == 32768

    def test_meta_records_truncation_when_fence_missing(
        self, pm: PromptManager, stage_dir: Path
    ) -> None:
        """Real-world failure: response got truncated mid-spec, closing ```
        never emitted. fence_matched should be False, blueprint_parsed False."""
        truncated = "```yaml\nfiles:\n  - name: config.py\n    purpose: cut off mid-"
        agent = self._make_agent(pm, stage_dir, content=truncated)
        _ = agent.generate(topic="t", exp_plan="p", metric="m", pkg_hint="")
        meta = json.loads(
            (stage_dir / "blueprint_response.meta.json").read_text(encoding="utf-8")
        )
        assert meta["yaml_fence_matched"] is False
        assert meta["blueprint_parsed"] is False


# ──────────────────────────────────────────────────────────────────────
# Phase 4 review: regression rejection + verdict surfacing
# ──────────────────────────────────────────────────────────────────────


class TestPhase4RegressionRejection:
    """The review loop must reject reviewer "fixes" that introduce more
    hard-validation criticals than the prior files had.

    Reproduces the failure mode from a real run where the
    reviewer asked for changes, the LLM "fixed" by rewriting the wrong
    file (main.py instead of data.py), and the regression was silently
    accepted because the loop trusted the LLM output."""

    def test_final_verdict_revise_is_surfaced(
        self, pm: PromptManager, stage_dir: Path
    ) -> None:
        cfg = CodeAgentConfig(
            architecture_planning=False,
            sequential_generation=False,
            tree_search_enabled=False,
            hard_validation=False,
            exec_fix_max_iterations=0,
            review_max_rounds=2,
        )
        # Good initial code, reviewer says REVISE both rounds, "fix" emits
        # the same content (no regression).
        code = '```filename:main.py\nif __name__ == "__main__":\n    print("hi")\n```'
        revise = json.dumps({
            "verdict": "REVISE", "score": 5, "critical_issues": ["fake"],
        })
        llm = FakeLLM(responses=[code, revise, code, revise, code])
        agent = CodeAgent(
            llm=llm, prompts=pm, config=cfg, stage_dir=stage_dir,
            sandbox_factory=None,
        )
        result = agent.generate(topic="t", exp_plan="p", metric="m", pkg_hint="")
        assert result.final_review_verdict == "REVISE"
        assert result.review_rounds == 2

    def test_final_verdict_approve_is_surfaced(
        self, pm: PromptManager, stage_dir: Path
    ) -> None:
        cfg = CodeAgentConfig(
            architecture_planning=False,
            sequential_generation=False,
            tree_search_enabled=False,
            hard_validation=False,
            exec_fix_max_iterations=0,
            review_max_rounds=2,
        )
        code = '```filename:main.py\nif __name__ == "__main__":\n    print("hi")\n```'
        approve = json.dumps({
            "verdict": "APPROVE", "score": 9, "critical_issues": [],
        })
        llm = FakeLLM(responses=[code, approve])
        agent = CodeAgent(
            llm=llm, prompts=pm, config=cfg, stage_dir=stage_dir,
            sandbox_factory=None,
        )
        result = agent.generate(topic="t", exp_plan="p", metric="m", pkg_hint="")
        assert result.final_review_verdict == "APPROVE"

    def test_regression_introducing_fix_is_rejected(
        self, pm: PromptManager, stage_dir: Path
    ) -> None:
        """Reviewer says REVISE; the LLM "fix" removes main.py's __main__
        block (introducing a critical issue that wasn't there before).
        The fix MUST be rejected and the prior good files kept."""
        cfg = CodeAgentConfig(
            architecture_planning=False,
            sequential_generation=False,
            tree_search_enabled=False,
            hard_validation=True,    # need hard_validate to score files
            exec_fix_max_iterations=0,
            review_max_rounds=1,
        )
        good_main = (
            '```filename:main.py\n'
            'def main():\n    pass\n\n'
            'if __name__ == "__main__":\n    main()\n```'
        )
        # Bad "fix": same shape but __main__ block stripped.
        bad_main = (
            '```filename:main.py\n'
            'def main():\n    pass\n```'
        )
        revise = json.dumps({
            "verdict": "REVISE", "score": 3,
            "critical_issues": ["please simplify"],
        })
        # Sequence: codegen, validation passes, review=REVISE, fix=bad_main,
        # validation rejects, files revert.
        llm = FakeLLM(responses=[good_main, revise, bad_main])
        agent = CodeAgent(
            llm=llm, prompts=pm, config=cfg, stage_dir=stage_dir,
            sandbox_factory=None,
        )
        result = agent.generate(topic="t", exp_plan="p", metric="m", pkg_hint="")
        # The good main.py with __main__ guard must still be present.
        assert "if __name__" in result.files["main.py"], (
            "Regression-introducing fix was accepted — main.py lost its "
            "__main__ guard"
        )


# ──────────────────────────────────────────────────────────────────────
# Blueprint coverage validation
# ──────────────────────────────────────────────────────────────────────


class TestBlueprintCoverage:
    """Files planned by the blueprint that never made it to the final
    output must be surfaced as blueprint_missing_files. Reproduces the
    the original failure: blueprint planned config.py,
    data.py, methods.py; output had data.py, main.py, methods.py;
    config.py was silently lost."""

    def test_missing_file_surfaced(self) -> None:
        blueprint = {
            "files": [
                {"name": "config.py", "generation_order": 1},
                {"name": "data.py", "generation_order": 2},
                {"name": "methods.py", "generation_order": 3},
            ]
        }
        final = {
            "data.py": "...", "main.py": "...", "methods.py": "...",
        }
        missing = CodeAgent._validate_blueprint_coverage(blueprint, final)
        assert missing == ["config.py"]

    def test_complete_coverage_returns_empty(self) -> None:
        blueprint = {
            "files": [
                {"name": "config.py", "generation_order": 1},
                {"name": "main.py", "generation_order": 2},
            ]
        }
        final = {"config.py": "...", "main.py": "..."}
        assert CodeAgent._validate_blueprint_coverage(blueprint, final) == []

    def test_no_blueprint_means_trivially_complete(self) -> None:
        assert CodeAgent._validate_blueprint_coverage(None, {"x.py": ""}) == []
        assert CodeAgent._validate_blueprint_coverage({}, {"x.py": ""}) == []

    def test_missing_files_surface_in_generate_result(
        self, pm: PromptManager, stage_dir: Path
    ) -> None:
        """End-to-end: blueprint plans 2 files, codegen emits 1, the
        result records the missing one in blueprint_missing_files."""
        cfg = CodeAgentConfig(
            architecture_planning=True,
            sequential_generation=False,
            tree_search_enabled=False,
            hard_validation=False,
            exec_fix_max_iterations=0,
            review_max_rounds=0,
        )
        blueprint = (
            "```yaml\n"
            "files:\n"
            "  - name: config.py\n    generation_order: 1\n    purpose: cfg\n"
            "  - name: main.py\n    generation_order: 2\n    purpose: entry\n"
            "```\n"
        )
        # Codegen returns only main.py, not config.py.
        code = '```filename:main.py\nprint("only main")\n```'
        llm = FakeLLM(responses=[blueprint, code])
        agent = CodeAgent(
            llm=llm, prompts=pm, config=cfg, stage_dir=stage_dir,
            sandbox_factory=None,
        )
        result = agent.generate(topic="t", exp_plan="p", metric="m", pkg_hint="")
        assert "config.py" in result.blueprint_missing_files
        # Coverage failure becomes a final critical issue.
        assert any(
            "config.py" in c for c in result.final_critical_issues
        ), f"Expected config.py in final_critical_issues, got {result.final_critical_issues}"


# ──────────────────────────────────────────────────────────────────────
# Research-validity gates (circular-simulation antipattern, from a stage-10 post-mortem)
# ──────────────────────────────────────────────────────────────────────


def _make_validity_agent(
    pm: PromptManager,
    stage_dir: Path,
    *,
    topic: str = "machine learning experiment",
    blueprint: dict[str, Any] | None = None,
) -> CodeAgent:
    cfg = CodeAgentConfig(
        architecture_planning=False,
        sequential_generation=False,
        tree_search_enabled=False,
        hard_validation=False,        # we'll invoke _hard_validate directly
        exec_fix_max_iterations=0,
        review_max_rounds=0,
    )
    agent = CodeAgent(
        llm=FakeLLM(responses=[]), prompts=pm, config=cfg,
        stage_dir=stage_dir, sandbox_factory=None,
    )
    agent._topic = topic
    agent._blueprint = blueprint
    return agent


class TestGate1NullControl:
    """Gate #1: simulation-mode experiments must run the analysis on
    null data (effect=0) as well as planted data, so the test's null
    rejection rate can be checked."""

    def test_simulation_without_null_control_is_critical(
        self, pm: PromptManager, stage_dir: Path,
    ) -> None:
        agent = _make_validity_agent(
            pm, stage_dir,
            blueprint={
                "study_type": "simulation_power",
                "data_source": "simulation",
                "files": [{"name": "main.py"}],
            },
        )
        files = {
            "main.py": (
                'def run_analysis():\n'
                '    return {"effect_recovered_when_planted": True}\n\n'
                'if __name__ == "__main__":\n    run_analysis()\n'
            ),
        }
        critical, _ = agent._hard_validate(files)
        assert any("[null_control]" in c for c in critical), critical

    def test_simulation_with_null_control_function_passes(
        self, pm: PromptManager, stage_dir: Path,
    ) -> None:
        agent = _make_validity_agent(
            pm, stage_dir,
            blueprint={
                "study_type": "simulation_power",
                "data_source": "simulation",
                "null_control": "required",
                "files": [{"name": "main.py"}],
            },
        )
        files = {
            "main.py": (
                'def run_planted_analysis():\n    return {"x": 1}\n\n'
                'def run_null_control():\n'
                '    """Run the same analysis on data with effect=0."""\n'
                '    return {"x": 0}\n\n'
                'if __name__ == "__main__":\n'
                '    run_planted_analysis()\n    run_null_control()\n'
            ),
        }
        critical, _ = agent._hard_validate(files)
        assert not any("[null_control]" in c for c in critical), critical

    def test_real_data_study_skips_null_control_check(
        self, pm: PromptManager, stage_dir: Path,
    ) -> None:
        """An empirical study on real data doesn't need a null control —
        the world provides the null when the hypothesis is wrong."""
        agent = _make_validity_agent(
            pm, stage_dir,
            blueprint={
                "study_type": "empirical",
                "data_source": "real",
                "files": [{"name": "main.py"}],
            },
        )
        files = {
            "main.py": (
                'if __name__ == "__main__":\n    print("metric: 0.5")\n'
            ),
        }
        critical, _ = agent._hard_validate(files)
        assert not any("[null_control]" in c for c in critical), critical


class TestGate2Circularity:
    """Gate #2: data generator that hard-codes effect magnitudes whose
    names also appear in analysis files (the original failure mode)."""

    def test_planted_treatment_rate_used_as_regressor_is_critical(
        self, pm: PromptManager, stage_dir: Path,
    ) -> None:
        # Empirical claim + simulated data with circular structure → critical.
        agent = _make_validity_agent(
            pm, stage_dir,
            blueprint={
                "study_type": "empirical",
                "data_source": "real",  # avoids the empirical+simulation gate
                "files": [{"name": "main.py"}],
            },
        )
        files = {
            "data.py": (
                "def generate_h1_data(seed):\n"
                "    treatment_rate = 0.55  # planted\n"
                "    effect_base = 0.62    # planted\n"
                "    return treatment_rate, effect_base\n"
            ),
            "methods.py": (
                "def fit_model(records):\n"
                "    treatment_bin = [r['treatment'] for r in records]\n"
                "    return treatment_bin\n"
            ),
            "main.py": (
                'if __name__ == "__main__":\n    pass\n'
            ),
        }
        critical, warnings = agent._hard_validate(files)
        all_issues = critical + warnings
        assert any("[circularity]" in c for c in all_issues), all_issues
        # Empirical-with-real-data context → gate fires as CRITICAL.
        assert any("[circularity]" in c for c in critical), critical

    def test_power_study_gets_warning_not_critical(
        self, pm: PromptManager, stage_dir: Path,
    ) -> None:
        """In an honest power-analysis study, planted effects ARE the
        design — circularity is expected. Surface as warning, not critical."""
        agent = _make_validity_agent(
            pm, stage_dir,
            blueprint={
                "study_type": "simulation_power",
                "data_source": "simulation",
                "files": [{"name": "main.py"}],
            },
        )
        files = {
            "data.py": (
                "def generate_h1_data(seed):\n"
                "    treatment_rate = 0.55\n"
                "    return treatment_rate\n"
            ),
            "methods.py": (
                "def fit(rs):\n    treatment_bin = rs[0]\n    return treatment_bin\n"
            ),
            "main.py": (
                "def run_null_control():\n    return 0\n\n"
                'if __name__ == "__main__":\n    run_null_control()\n'
            ),
        }
        critical, warnings = agent._hard_validate(files)
        # Circularity surfaces as warning in simulation_power mode.
        assert any("[circularity]" in w for w in warnings), warnings
        assert not any("[circularity]" in c for c in critical), critical

    def test_no_circularity_when_planted_var_not_referenced_elsewhere(
        self, pm: PromptManager, stage_dir: Path,
    ) -> None:
        agent = _make_validity_agent(pm, stage_dir)
        files = {
            "data.py": (
                "def generate_corpus(seed):\n"
                "    learning_rate = 0.01  # unrelated constant\n"
                "    return learning_rate\n"
            ),
            "main.py": (
                "def fit(): pass\n"
                'if __name__ == "__main__": pass\n'
            ),
        }
        critical, warnings = agent._hard_validate(files)
        assert not any("[circularity]" in i for i in critical + warnings)


class TestGate3BlueprintSchema:
    """Gate #3: blueprint must declare study_type + data_source. Empirical
    + simulation is a contradiction."""

    def test_empirical_claim_with_simulation_data_is_critical(
        self, pm: PromptManager, stage_dir: Path,
    ) -> None:
        agent = _make_validity_agent(
            pm, stage_dir,
            blueprint={
                "study_type": "empirical",
                "data_source": "simulation",
                "files": [{"name": "main.py"}],
            },
        )
        files = {"main.py": 'if __name__ == "__main__": pass\n'}
        critical, _ = agent._hard_validate(files)
        assert any(
            "[blueprint]" in c and "Contradictory" in c for c in critical
        ), critical

    def test_missing_study_type_is_warning(
        self, pm: PromptManager, stage_dir: Path,
    ) -> None:
        agent = _make_validity_agent(
            pm, stage_dir,
            blueprint={
                "data_source": "real",
                "files": [{"name": "main.py"}],
            },
        )
        files = {"main.py": 'if __name__ == "__main__": pass\n'}
        critical, warnings = agent._hard_validate(files)
        assert any("study_type" in w for w in warnings)
        assert not any(
            "[blueprint] Contradictory" in c for c in critical
        )

    def test_no_blueprint_no_blueprint_gates(
        self, pm: PromptManager, stage_dir: Path,
    ) -> None:
        """When phase 1 was skipped, the blueprint gates can't fire."""
        agent = _make_validity_agent(pm, stage_dir, blueprint=None)
        files = {"main.py": 'if __name__ == "__main__": pass\n'}
        critical, warnings = agent._hard_validate(files)
        assert not any("[blueprint]" in i for i in critical + warnings)


class TestGate4OutputNaming:
    """Gate #4: simulation experiments must not use `h1_supported`-style
    output keys that overclaim empirical support."""

    def test_h1_supported_in_simulation_is_critical(
        self, pm: PromptManager, stage_dir: Path,
    ) -> None:
        agent = _make_validity_agent(
            pm, stage_dir,
            blueprint={
                "study_type": "simulation_power",
                "data_source": "simulation",
                "files": [{"name": "main.py"}],
            },
        )
        files = {
            "main.py": (
                "def report(results):\n"
                "    return {'h1_supported': True, 'effect': 0.5}\n\n"
                "def run_null_control(): return 0\n\n"
                'if __name__ == "__main__":\n    run_null_control()\n'
            ),
        }
        critical, _ = agent._hard_validate(files)
        assert any("[output_naming]" in c for c in critical), critical
        assert any("h1_supported" in c for c in critical)

    def test_h1_supported_in_real_data_study_is_allowed(
        self, pm: PromptManager, stage_dir: Path,
    ) -> None:
        agent = _make_validity_agent(
            pm, stage_dir,
            blueprint={
                "study_type": "empirical",
                "data_source": "real",
                "files": [{"name": "main.py"}],
            },
        )
        files = {
            "main.py": (
                "def report(): return {'h1_supported': True}\n"
                'if __name__ == "__main__": report()\n'
            ),
        }
        critical, _ = agent._hard_validate(files)
        assert not any("[output_naming]" in c for c in critical)

    def test_honest_output_keys_pass(
        self, pm: PromptManager, stage_dir: Path,
    ) -> None:
        agent = _make_validity_agent(
            pm, stage_dir,
            blueprint={
                "study_type": "simulation_power",
                "data_source": "simulation",
                "files": [{"name": "main.py"}],
            },
        )
        files = {
            "main.py": (
                "def report():\n"
                "    return {\n"
                "        'effect_recovered_when_planted': True,\n"
                "        'false_positive_under_null': False,\n"
                "    }\n\n"
                "def run_null_control(): return 0\n\n"
                'if __name__ == "__main__": report()\n'
            ),
        }
        critical, _ = agent._hard_validate(files)
        assert not any("[output_naming]" in c for c in critical)
