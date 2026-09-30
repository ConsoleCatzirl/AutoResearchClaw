"""Tests for the evidence_method branching across stages 9-14.

Theory (evidence_method="derived") and history (evidence_method="historic")
domains test a falsifiable claim via mathematical/dialectical derivation or
textual/documentary evidence, respectively, rather than running code.
Covers:

* ``resolve_evidence_method`` — domain-based detection + exp_plan.yaml
  authoritative override.
* Stage 9 (``_execute_nonexperimental_design``) — claims-based exp_plan for
  both modes.
* Stage 10 (``_execute_code_generation`` no-op) — no code generated.
* Stage 11 (``_execute_resource_planning``) — trivial schedule.
* Stage 12 (``_execute_nonexperimental_evidence_collection``) — derivation-
  step verification (derived) and citation/quote verification (historic).
* Stage 13 (``_execute_iterative_refine``) — converges without a code loop.
* Stage 14 (``_execute_nonexperimental_result_analysis``) — claim verdicts +
  analysis.md for both modes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from researchclaw.adapters import AdapterBundle
from researchclaw.config import RCConfig
from researchclaw.pipeline.stages import StageStatus


class FakeLLMClient:
    def __init__(self, response_text: str = "mock response"):
        self.response_text = response_text
        self.calls: list = []

    def chat(self, messages, **kwargs):
        self.calls.append(messages)
        from researchclaw.llm.client import LLMResponse
        return LLMResponse(content=self.response_text, model="fake-model")


def _make_config(tmp_path: Path, *, topic: str, domains: list[str] | None = None) -> RCConfig:
    data = {
        "project": {"name": "rc-test", "mode": "docs-first"},
        "research": {
            "topic": topic,
            "domains": domains or [],
            "daily_paper_count": 2,
            "quality_threshold": 5.0,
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


HISTORY_TOPIC = "the historiography of early modern epistemology"
ML_TOPIC = "reinforcement learning policy gradient for continuous control"


def _config_with_profile(tmp_path: Path, *, topic: str, profile: str) -> RCConfig:
    from researchclaw.domains.detector import set_forced_profile
    cfg = _make_config(tmp_path, topic=topic)
    object.__setattr__(cfg.project, "profile", profile)
    set_forced_profile(profile)
    return cfg


@pytest.fixture(autouse=True)
def _reset_forced_profile():
    """Stage 9's own domain detection calls detect_domain() directly, which
    honors the module-global forced profile (set via set_forced_profile(),
    the same mechanism cli.py/runner.py use for --profile) rather than
    reading config.project.profile itself. Tests that set a profile must
    force it the same way production does, and must reset it afterward so
    it doesn't leak into unrelated tests."""
    from researchclaw.domains.detector import set_forced_profile
    yield
    set_forced_profile("")


# ---------------------------------------------------------------------------
# config.experiment.derivation_refine — Stage 13 repair loop settings
# ---------------------------------------------------------------------------


class TestDerivationRefineConfig:
    def test_defaults(self, tmp_path: Path) -> None:
        cfg = _make_config(tmp_path, topic="a topic")
        assert cfg.experiment.derivation_refine.enabled is True
        assert cfg.experiment.derivation_refine.max_cycles == 5

    def test_yaml_override(self, tmp_path: Path) -> None:
        data = {
            "project": {"name": "rc-test", "mode": "docs-first"},
            "research": {"topic": "a topic", "domains": [], "daily_paper_count": 2, "quality_threshold": 5.0},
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
            "experiment": {
                "mode": "sandbox",
                "derivation_refine": {"enabled": False, "max_cycles": 2},
            },
        }
        cfg = RCConfig.from_dict(data, project_root=tmp_path, check_paths=False)
        assert cfg.experiment.derivation_refine.enabled is False
        assert cfg.experiment.derivation_refine.max_cycles == 2


# ---------------------------------------------------------------------------
# resolve_evidence_method
# ---------------------------------------------------------------------------


class TestResolveEvidenceMethod:
    def test_history_topic_resolves_historic(self, tmp_path: Path) -> None:
        from researchclaw.pipeline._domain import resolve_evidence_method
        cfg = _config_with_profile(tmp_path, topic=HISTORY_TOPIC, profile="history")
        assert resolve_evidence_method(cfg) == "historic"

    def test_theory_profile_resolves_derived(self, tmp_path: Path) -> None:
        from researchclaw.pipeline._domain import resolve_evidence_method
        cfg = _config_with_profile(tmp_path, topic="a dialectical reduction", profile="theory")
        assert resolve_evidence_method(cfg) == "derived"

    def test_ml_topic_resolves_computational(self, tmp_path: Path) -> None:
        from researchclaw.pipeline._domain import resolve_evidence_method
        cfg = _make_config(tmp_path, topic=ML_TOPIC)
        assert resolve_evidence_method(cfg) == "computational"

    def test_exp_plan_yaml_is_authoritative_over_topic(self, tmp_path: Path) -> None:
        """Once stage 9 decides, later stages must agree even if topic-based
        detection alone would differ (e.g. an ambiguous topic)."""
        from researchclaw.pipeline._domain import resolve_evidence_method
        run_dir = tmp_path / "run"
        s9 = run_dir / "stage-09"
        s9.mkdir(parents=True)
        (s9 / "exp_plan.yaml").write_text(
            yaml.dump({"evidence_method": "derived", "claims": []}), encoding="utf-8",
        )
        cfg = _make_config(tmp_path, topic=ML_TOPIC)  # would resolve "computational" alone
        assert resolve_evidence_method(cfg, run_dir) == "derived"


# ---------------------------------------------------------------------------
# Stage 9: _execute_nonexperimental_design
# ---------------------------------------------------------------------------


class TestNonexperimentalDesign:
    @pytest.mark.parametrize("profile,mode", [("history", "historic"), ("theory", "derived")])
    def test_writes_claims_based_plan_with_llm(self, tmp_path: Path, profile: str, mode: str) -> None:
        from researchclaw.pipeline.stage_impls._experiment_design import _execute_experiment_design

        run_dir = tmp_path / "run"
        s8 = run_dir / "stage-08"
        s8.mkdir(parents=True)
        (s8 / "hypotheses.md").write_text(
            "# Hypotheses\n\nH1: naturalized epistemology is compatible with a priori knowledge.\n",
            encoding="utf-8",
        )
        stage_dir = run_dir / "stage-09"
        stage_dir.mkdir(parents=True)
        cfg = _config_with_profile(tmp_path, topic="a topic", profile=profile)
        llm = FakeLLMClient(yaml.dump({
            "claims": [
                {"id": "C1", "text": "The thesis.", "type": "proposed"},
                {"id": "C1_baseline", "text": "The received view.", "type": "baseline"},
                {"id": "C1_ablation", "text": "Survives excluding disputed passage.", "type": "ablation"},
            ]
        }))
        result = _execute_experiment_design(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        assert result.status == StageStatus.DONE
        plan = yaml.safe_load((stage_dir / "exp_plan.yaml").read_text(encoding="utf-8"))
        assert plan["evidence_method"] == mode
        assert len(plan["claims"]) == 3
        assert {c["type"] for c in plan["claims"]} == {"proposed", "baseline", "ablation"}

    @pytest.mark.parametrize("profile,mode", [("history", "historic"), ("theory", "derived")])
    def test_falls_back_to_deterministic_claims_without_llm(self, tmp_path: Path, profile: str, mode: str) -> None:
        from researchclaw.pipeline.stage_impls._experiment_design import _execute_experiment_design

        run_dir = tmp_path / "run"
        s8 = run_dir / "stage-08"
        s8.mkdir(parents=True)
        (s8 / "hypotheses.md").write_text("# Hypotheses\n\nH1: some claim.\n", encoding="utf-8")
        stage_dir = run_dir / "stage-09"
        stage_dir.mkdir(parents=True)
        cfg = _config_with_profile(tmp_path, topic="a topic", profile=profile)

        result = _execute_experiment_design(stage_dir, run_dir, cfg, AdapterBundle(), llm=None)

        assert result.status == StageStatus.DONE
        plan = yaml.safe_load((stage_dir / "exp_plan.yaml").read_text(encoding="utf-8"))
        assert plan["evidence_method"] == mode
        assert len(plan["claims"]) >= 1

    def test_ml_topic_still_uses_baselines_schema(self, tmp_path: Path) -> None:
        """Unaffected domains keep the original baselines/proposed_methods/
        ablations schema — this is a regression guard for the branch point."""
        from researchclaw.pipeline.stage_impls._experiment_design import _execute_experiment_design

        run_dir = tmp_path / "run"
        s8 = run_dir / "stage-08"
        s8.mkdir(parents=True)
        (s8 / "hypotheses.md").write_text("# Hypotheses\n\nH1: PPO beats baseline.\n", encoding="utf-8")
        stage_dir = run_dir / "stage-09"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic=ML_TOPIC)

        result = _execute_experiment_design(stage_dir, run_dir, cfg, AdapterBundle(), llm=None)

        plan = yaml.safe_load((stage_dir / "exp_plan.yaml").read_text(encoding="utf-8"))
        assert "evidence_method" not in plan
        assert "baselines" in plan and "proposed_methods" in plan


# ---------------------------------------------------------------------------
# Stage 10: CODE_GENERATION no-op
# ---------------------------------------------------------------------------


class TestNonexperimentalCodeGenerationNoop:
    @pytest.mark.parametrize("mode", ["derived", "historic"])
    def test_no_code_generated(self, tmp_path: Path, mode: str) -> None:
        from researchclaw.pipeline.stage_impls._code_generation import _execute_code_generation

        run_dir = tmp_path / "run"
        s9 = run_dir / "stage-09"
        s9.mkdir(parents=True)
        (s9 / "exp_plan.yaml").write_text(
            yaml.dump({"evidence_method": mode, "claims": []}), encoding="utf-8",
        )
        stage_dir = run_dir / "stage-10"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a topic")

        result = _execute_code_generation(stage_dir, run_dir, cfg, AdapterBundle(), llm=None)

        assert result.status == StageStatus.DONE
        assert (stage_dir / "experiment" / "README.md").is_file()
        assert (stage_dir / "experiment_spec.md").is_file()
        assert mode in (stage_dir / "experiment_spec.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Stage 11: RESOURCE_PLANNING trivial schedule
# ---------------------------------------------------------------------------


class TestNonexperimentalResourcePlanning:
    @pytest.mark.parametrize("mode", ["derived", "historic"])
    def test_trivial_schedule_written(self, tmp_path: Path, mode: str) -> None:
        from researchclaw.pipeline.stage_impls._execution import _execute_resource_planning

        run_dir = tmp_path / "run"
        s9 = run_dir / "stage-09"
        s9.mkdir(parents=True)
        (s9 / "exp_plan.yaml").write_text(
            yaml.dump({"evidence_method": mode, "claims": []}), encoding="utf-8",
        )
        stage_dir = run_dir / "stage-11"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a topic")

        result = _execute_resource_planning(stage_dir, run_dir, cfg, AdapterBundle(), llm=None)

        assert result.status == StageStatus.DONE
        schedule = json.loads((stage_dir / "schedule.json").read_text(encoding="utf-8"))
        assert schedule["tasks"] == []
        assert schedule["_meta"]["source"] == "nonexperimental_noop"


# ---------------------------------------------------------------------------
# Stage 12: evidence collection — historic (citation/quote verification)
# ---------------------------------------------------------------------------


class TestHistoricEvidenceCollection:
    def _run_dir_with_plan_and_card(self, tmp_path: Path, card_text: str) -> Path:
        run_dir = tmp_path / "run"
        s9 = run_dir / "stage-09"
        s9.mkdir(parents=True)
        (s9 / "exp_plan.yaml").write_text(
            yaml.dump({
                "evidence_method": "historic",
                "claims": [{"id": "C1", "text": "The thesis.", "type": "proposed", "evidence_ids": []}],
            }),
            encoding="utf-8",
        )
        s6 = run_dir / "stage-06" / "cards"
        s6.mkdir(parents=True)
        (s6 / "kant2000critique.md").write_text(card_text, encoding="utf-8")
        return run_dir

    def test_verified_quote_kept(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._execution import _execute_experiment_run

        run_dir = self._run_dir_with_plan_and_card(
            tmp_path, "# Card\n\n## Findings\nThe faculty of reason is autonomous.\n",
        )
        stage_dir = run_dir / "stage-12"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic=HISTORY_TOPIC)
        llm = FakeLLMClient(json.dumps({
            "evidence_items": [
                {
                    "id": "E1", "cite_key": "kant2000critique",
                    "quote": "The faculty of reason is autonomous.",
                    "stance": "for", "claim_ids": ["C1"],
                }
            ]
        }))

        result = _execute_experiment_run(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        assert result.status == StageStatus.DONE
        summary = json.loads((stage_dir / "runs" / "evidence_summary.json").read_text(encoding="utf-8"))
        assert len(summary["evidence_items"]) == 1
        assert summary["evidence_items"][0]["cite_key"] == "kant2000critique"

    def test_fabricated_quote_dropped(self, tmp_path: Path) -> None:
        """A quote not actually present in the cited source's text must be
        rejected — this is the anti-fabrication guard for historic evidence."""
        from researchclaw.pipeline.stage_impls._execution import _execute_experiment_run

        run_dir = self._run_dir_with_plan_and_card(
            tmp_path, "# Card\n\n## Findings\nThe faculty of reason is autonomous.\n",
        )
        stage_dir = run_dir / "stage-12"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic=HISTORY_TOPIC)
        llm = FakeLLMClient(json.dumps({
            "evidence_items": [
                {
                    "id": "E1", "cite_key": "kant2000critique",
                    "quote": "This sentence was never written by Kant at all.",
                    "stance": "for", "claim_ids": ["C1"],
                }
            ]
        }))

        result = _execute_experiment_run(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        assert result.status == StageStatus.DONE
        summary = json.loads((stage_dir / "runs" / "evidence_summary.json").read_text(encoding="utf-8"))
        assert summary["evidence_items"] == []

    def test_quote_with_invented_tail_dropped(self, tmp_path: Path) -> None:
        """Only the first part of the quote is genuine; the whole quote must
        match, not just a prefix."""
        from researchclaw.pipeline.stage_impls._execution import _execute_experiment_run

        genuine = "The faculty of reason is autonomous and legislates for itself in every domain of inquiry."
        run_dir = self._run_dir_with_plan_and_card(
            tmp_path, f"# Card\n\n## Findings\n{genuine}\n",
        )
        stage_dir = run_dir / "stage-12"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic=HISTORY_TOPIC)
        llm = FakeLLMClient(json.dumps({
            "evidence_items": [
                {
                    "id": "E1", "cite_key": "kant2000critique",
                    "quote": genuine + " Moreover it follows that the author endorsed a position he never held.",
                    "stance": "for", "claim_ids": ["C1"],
                }
            ]
        }))

        result = _execute_experiment_run(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        assert result.status == StageStatus.DONE
        summary = json.loads((stage_dir / "runs" / "evidence_summary.json").read_text(encoding="utf-8"))
        assert summary["evidence_items"] == []

    def test_quote_wrapped_across_lines_still_verified(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._execution import _execute_experiment_run

        run_dir = self._run_dir_with_plan_and_card(
            tmp_path, "# Card\n\n## Findings\nThe faculty of reason\nis autonomous.\n",
        )
        stage_dir = run_dir / "stage-12"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic=HISTORY_TOPIC)
        llm = FakeLLMClient(json.dumps({
            "evidence_items": [
                {"id": "E1", "cite_key": "kant2000critique",
                 "quote": "The faculty of reason is autonomous.",
                 "stance": "for", "claim_ids": ["C1"]}
            ]
        }))

        result = _execute_experiment_run(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        assert result.status == StageStatus.DONE
        summary = json.loads((stage_dir / "runs" / "evidence_summary.json").read_text(encoding="utf-8"))
        assert len(summary["evidence_items"]) == 1

    def test_no_sources_fails_instead_of_empty_done(self, tmp_path: Path) -> None:
        """Claims exist but there is nothing to gather from: that is a
        failure to evaluate, not 'the sources support nothing'."""
        from researchclaw.pipeline.stage_impls._execution import _execute_experiment_run

        run_dir = self._run_dir_with_plan_and_card(tmp_path, "unused")
        for card in (run_dir / "stage-06" / "cards").glob("*.md"):
            card.unlink()
        stage_dir = run_dir / "stage-12"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic=HISTORY_TOPIC)
        llm = FakeLLMClient(json.dumps({"evidence_items": []}))

        result = _execute_experiment_run(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        assert result.status == StageStatus.FAILED
        assert "no cached sources" in (result.error or "")
        summary = json.loads((stage_dir / "runs" / "evidence_summary.json").read_text(encoding="utf-8"))
        assert summary["content_warnings"]

    def test_card_source_path_outside_artifacts_is_ignored(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._execution import _load_evidence_sources

        secret = tmp_path / "outside.txt"
        secret.write_text("SECRET OUTSIDE THE ARTIFACTS DIR", encoding="utf-8")
        artifacts = tmp_path / "artifacts"
        run_dir = artifacts / "run"
        cards = run_dir / "stage-06" / "cards"
        cards.mkdir(parents=True)
        (cards / "k.md").write_text(
            "# K\n\n## Findings\ncard body\n\n## Source_Path\n../../outside.txt\n",
            encoding="utf-8",
        )
        sources = _load_evidence_sources(run_dir)
        assert [s["cite_key"] for s in sources] == ["k"]
        assert "SECRET" not in sources[0]["text"]

    def test_card_source_path_inside_artifacts_is_read(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._execution import _load_evidence_sources

        artifacts = tmp_path / "artifacts"
        run_dir = artifacts / "run"
        cards = run_dir / "stage-06" / "cards"
        cards.mkdir(parents=True)
        (artifacts / "sources" / "doi_x").mkdir(parents=True)
        (artifacts / "sources" / "doi_x" / "fulltext.txt").write_text("FULL TEXT BODY", encoding="utf-8")
        (cards / "k.md").write_text(
            "# K\n\n## Source_Path\nsources/doi_x/fulltext.txt\n", encoding="utf-8",
        )
        assert _load_evidence_sources(run_dir)[0]["text"] == "FULL TEXT BODY"

    def test_no_llm_writes_empty_evidence(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._execution import _execute_experiment_run

        run_dir = self._run_dir_with_plan_and_card(tmp_path, "# Card\n\nSome text.\n")
        stage_dir = run_dir / "stage-12"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic=HISTORY_TOPIC)

        result = _execute_experiment_run(stage_dir, run_dir, cfg, AdapterBundle(), llm=None)

        assert result.status == StageStatus.DONE
        summary = json.loads((stage_dir / "runs" / "evidence_summary.json").read_text(encoding="utf-8"))
        assert summary["evidence_method"] == "historic"
        assert summary["evidence_items"] == []
        # The empty result is labelled, not left looking like a null finding.
        assert any("no LLM client" in w for w in summary["content_warnings"])

    def test_malformed_response_fails_stage_instead_of_silent_empty(self, tmp_path: Path) -> None:
        """A response that never parses into {"evidence_items": [...]} must
        surface as a failed stage, not silently masquerade as a well-formed
        'no evidence found' result — seen in a real run where a
        claude_cli hiccup produced zero evidence_items with no trace of
        whether gathering ran at all."""
        from researchclaw.pipeline.stage_impls._execution import _execute_experiment_run

        run_dir = self._run_dir_with_plan_and_card(tmp_path, "# Card\n\nSome text.\n")
        stage_dir = run_dir / "stage-12"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic=HISTORY_TOPIC)
        llm = FakeLLMClient("not valid json at all")

        result = _execute_experiment_run(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        assert result.status == StageStatus.FAILED
        assert len(llm.calls) == 2, "should retry the malformed response once before failing"
        summary = json.loads((stage_dir / "runs" / "evidence_summary.json").read_text(encoding="utf-8"))
        assert summary["evidence_items"] == []
        assert any("gathering failed" in w for w in summary["content_warnings"])

    def test_genuine_empty_result_stays_done_but_is_flagged(self, tmp_path: Path) -> None:
        """A well-formed response that legitimately reports zero matches
        must stay DONE (no pressure to fabricate evidence to clear a
        quota) but must say so explicitly in content_warnings."""
        from researchclaw.pipeline.stage_impls._execution import _execute_experiment_run

        run_dir = self._run_dir_with_plan_and_card(tmp_path, "# Card\n\nSome text.\n")
        stage_dir = run_dir / "stage-12"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic=HISTORY_TOPIC)
        llm = FakeLLMClient(json.dumps({"evidence_items": []}))

        result = _execute_experiment_run(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        assert result.status == StageStatus.DONE
        assert len(llm.calls) == 1, "a well-formed (if empty) response should not be retried"
        summary = json.loads((stage_dir / "runs" / "evidence_summary.json").read_text(encoding="utf-8"))
        assert summary["evidence_items"] == []
        assert any("genuine null finding" in w for w in summary["content_warnings"])


# ---------------------------------------------------------------------------
# Stage 12: evidence collection — derived (derivation-step verification)
# ---------------------------------------------------------------------------


class TestDerivedEvidenceCollection:
    def _run_dir_with_plan(self, tmp_path: Path) -> Path:
        run_dir = tmp_path / "run"
        s9 = run_dir / "stage-09"
        s9.mkdir(parents=True)
        (s9 / "exp_plan.yaml").write_text(
            yaml.dump({
                "evidence_method": "derived",
                "claims": [
                    {"id": "C1", "text": "The thesis.", "type": "proposed", "evidence_ids": []},
                    {"id": "C1_baseline", "text": "The starting framework.", "type": "baseline", "evidence_ids": []},
                ],
            }),
            encoding="utf-8",
        )
        return run_dir

    def test_valid_derivation_kept(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._execution import _execute_experiment_run

        run_dir = self._run_dir_with_plan(tmp_path)
        stage_dir = run_dir / "stage-12"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a dialectical reduction")
        llm = FakeLLMClient(json.dumps({
            "derivation_items": [
                {"id": "D1", "claim_ids": ["C1"], "statement": "step one",
                 "justification": "from baseline", "depends_on": ["premise:C1_baseline"]},
                {"id": "D2", "claim_ids": ["C1"], "statement": "step two",
                 "justification": "from step one", "depends_on": ["D1"]},
            ]
        }))

        result = _execute_experiment_run(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        assert result.status == StageStatus.DONE
        summary = json.loads((stage_dir / "runs" / "evidence_summary.json").read_text(encoding="utf-8"))
        assert len(summary["derivation_items"]) == 2

    def test_dangling_premise_dropped(self, tmp_path: Path) -> None:
        """A step referencing a premise not among the claims must be
        rejected — this is the anti-fabrication guard for derived evidence."""
        from researchclaw.pipeline.stage_impls._execution import _execute_experiment_run

        run_dir = self._run_dir_with_plan(tmp_path)
        stage_dir = run_dir / "stage-12"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a dialectical reduction")
        llm = FakeLLMClient(json.dumps({
            "derivation_items": [
                {"id": "D1", "claim_ids": ["C1"], "statement": "step one",
                 "justification": "invented", "depends_on": ["premise:NONEXISTENT"]},
            ]
        }))

        result = _execute_experiment_run(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        assert result.status == StageStatus.DONE
        summary = json.loads((stage_dir / "runs" / "evidence_summary.json").read_text(encoding="utf-8"))
        assert summary["derivation_items"] == []

    def test_forward_reference_dropped(self, tmp_path: Path) -> None:
        """A step depending on a not-yet-emitted step id is a dangling
        reference and must be rejected."""
        from researchclaw.pipeline.stage_impls._execution import _execute_experiment_run

        run_dir = self._run_dir_with_plan(tmp_path)
        stage_dir = run_dir / "stage-12"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a dialectical reduction")
        llm = FakeLLMClient(json.dumps({
            "derivation_items": [
                {"id": "D1", "claim_ids": ["C1"], "statement": "step one",
                 "justification": "depends on a step that doesn't exist yet",
                 "depends_on": ["D2"]},
            ]
        }))

        result = _execute_experiment_run(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        summary = json.loads((stage_dir / "runs" / "evidence_summary.json").read_text(encoding="utf-8"))
        assert summary["derivation_items"] == []

    def test_no_llm_writes_empty_derivation(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._execution import _execute_experiment_run

        run_dir = self._run_dir_with_plan(tmp_path)
        stage_dir = run_dir / "stage-12"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a dialectical reduction")

        result = _execute_experiment_run(stage_dir, run_dir, cfg, AdapterBundle(), llm=None)

        assert result.status == StageStatus.DONE
        summary = json.loads((stage_dir / "runs" / "evidence_summary.json").read_text(encoding="utf-8"))
        assert summary["evidence_method"] == "derived"
        assert summary["derivation_items"] == []


class _SequentialLLM:
    """Returns a different canned response per call (holding the last one
    for any calls beyond the list) — for repair-loop tests where the
    first attempt must differ from later ones, unlike FakeLLMClient's
    single fixed response."""

    def __init__(self, responses: list[str]):
        self._responses = responses
        self.calls: list = []

    def chat(self, messages, **kwargs):
        from researchclaw.llm.client import LLMResponse
        idx = min(len(self.calls), len(self._responses) - 1)
        self.calls.append(messages)
        return LLMResponse(content=self._responses[idx], model="fake-model")


class TestDerivedEvidenceCollectionSevereRepair:
    """Stage 12's severe-vacuous-ratio fail path (claim_schema.py's
    VACUOUS_PREMISE_FAIL_RATIO) now gets one repair attempt before
    hard-failing — found in a live run: 6/10
    baseline/ablation claims vacuous, and a plain stage-12 retry against
    the same resumed session reproduced the identical failure (the same
    verbatim-recall trap _repair_vacuous_derivation's per-cycle guidance
    already guards against)."""

    def _plan(self, tmp_path: Path) -> Path:
        run_dir = tmp_path / "run"
        s9 = run_dir / "stage-09"
        s9.mkdir(parents=True)
        (s9 / "exp_plan.yaml").write_text(
            yaml.dump({
                "evidence_method": "derived",
                "claims": [
                    {"id": "H1", "text": "The thesis.", "type": "proposed"},
                    {"id": "B1", "text": "Baseline 1.", "type": "baseline", "targets": ["H1"]},
                    {"id": "A1", "text": "Ablation 1.", "type": "ablation", "targets": ["H1"]},
                ],
            }),
            encoding="utf-8",
        )
        return run_dir

    def test_repair_fixes_severe_vacuous_ratio(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._execution import _execute_experiment_run

        run_dir = self._plan(tmp_path)
        stage_dir = run_dir / "stage-12"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a dialectical reduction")

        vacuous_response = json.dumps({
            # Real chain for H1, but neither B1 nor A1 ever referenced —
            # 2/2 targeting claims vacuous (100% > VACUOUS_PREMISE_FAIL_RATIO).
            "derivation_items": [
                {"id": "d1", "claim_ids": ["H1"], "depends_on": []},
            ]
        })
        repaired_response = json.dumps({
            "derivation_items": [
                {"id": "d1", "claim_ids": ["H1"], "depends_on": ["premise:B1"]},
                {"id": "d2", "claim_ids": ["H1"], "depends_on": ["premise:A1", "d1"]},
            ]
        })
        llm = _SequentialLLM([vacuous_response, repaired_response])

        result = _execute_experiment_run(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        assert result.status == StageStatus.DONE
        assert len(llm.calls) == 2
        summary = json.loads((stage_dir / "runs" / "evidence_summary.json").read_text(encoding="utf-8"))
        assert summary["content_warnings"] == []
        assert len(summary["derivation_items"]) == 2

    def test_fails_when_repair_cannot_fix_it(self, tmp_path: Path) -> None:
        """If every repair cycle keeps returning a severely vacuous
        derivation, stage 12 must still fail — the safety net this
        replaces is a hard guarantee, not a suggestion."""
        from researchclaw.pipeline.stage_impls._execution import _execute_experiment_run

        run_dir = self._plan(tmp_path)
        stage_dir = run_dir / "stage-12"
        stage_dir.mkdir(parents=True)
        cfg_data = {
            "project": {"name": "rc-test", "mode": "docs-first"},
            "research": {"topic": "a dialectical reduction", "domains": [], "daily_paper_count": 2, "quality_threshold": 5.0},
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
            "experiment": {"mode": "sandbox", "derivation_refine": {"max_cycles": 2}},
        }
        cfg = RCConfig.from_dict(cfg_data, project_root=tmp_path, check_paths=False)

        vacuous_response = json.dumps({
            "derivation_items": [
                {"id": "d1", "claim_ids": ["H1"], "depends_on": []},
            ]
        })
        llm = _SequentialLLM([vacuous_response])  # always vacuous, never repaired

        result = _execute_experiment_run(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        assert result.status == StageStatus.FAILED
        assert "never used by any derivation step" in (result.error or "")
        # Initial attempt + up to max_cycles=2 repair attempts.
        assert len(llm.calls) == 3


# ---------------------------------------------------------------------------
# Stage 13: ITERATIVE_REFINE converges without a code loop
# ---------------------------------------------------------------------------


class TestNonexperimentalIterativeRefine:
    @pytest.mark.parametrize("mode", ["derived", "historic"])
    def test_converges_immediately(self, tmp_path: Path, mode: str) -> None:
        from researchclaw.pipeline.stage_impls._execution import _execute_iterative_refine

        run_dir = tmp_path / "run"
        s9 = run_dir / "stage-09"
        s9.mkdir(parents=True)
        (s9 / "exp_plan.yaml").write_text(
            yaml.dump({"evidence_method": mode, "claims": []}), encoding="utf-8",
        )
        s12 = run_dir / "stage-12" / "runs"
        s12.mkdir(parents=True)
        (s12 / "evidence_summary.json").write_text(json.dumps({"evidence_method": mode}), encoding="utf-8")
        stage_dir = run_dir / "stage-13"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a topic")

        result = _execute_iterative_refine(stage_dir, run_dir, cfg, AdapterBundle(), llm=None)

        assert result.status == StageStatus.DONE
        log = json.loads((stage_dir / "refinement_log.json").read_text(encoding="utf-8"))
        assert log["skipped"] is True
        assert log["evidence_method"] == mode
        assert (stage_dir / "experiment_final" / "evidence_summary.json").is_file()

    def _run_dir_with_evidence(
        self, tmp_path: Path, *, claims: list[dict], derivation_items: list[dict],
    ) -> Path:
        run_dir = tmp_path / "run"
        s9 = run_dir / "stage-09"
        s9.mkdir(parents=True)
        (s9 / "exp_plan.yaml").write_text(
            yaml.dump({"evidence_method": "derived", "claims": claims}), encoding="utf-8",
        )
        s12 = run_dir / "stage-12" / "runs"
        s12.mkdir(parents=True)
        (s12 / "evidence_summary.json").write_text(
            json.dumps({
                "evidence_method": "derived",
                "claims": claims,
                "derivation_items": derivation_items,
                "content_warnings": [],
            }),
            encoding="utf-8",
        )
        return run_dir

    def test_repairs_vacuous_premise_and_records_iteration(self, tmp_path: Path) -> None:
        """Stage 12 left A1 vacuous (an orphaned side-note, same shape as
        the incident that motivated the repair loop). Stage 13's repair loop
        should call the LLM once, adopt a derivation that genuinely uses
        A1, and record exactly one iteration."""
        from researchclaw.pipeline.stage_impls._execution import _execute_iterative_refine

        claims = [
            {"id": "H1", "type": "proposed", "text": "The thesis."},
            {"id": "B1", "type": "baseline", "text": "The baseline.", "targets": ["H1"]},
            {"id": "A1", "type": "ablation", "text": "The ablation.", "targets": ["H1"]},
        ]
        vacuous_derivation = [
            {"id": "d1", "claim_ids": ["H1"], "depends_on": ["premise:B1"]},
            {"id": "orphan", "claim_ids": ["H1", "A1"], "depends_on": ["premise:A1"]},
        ]
        run_dir = self._run_dir_with_evidence(
            tmp_path, claims=claims, derivation_items=vacuous_derivation,
        )
        stage_dir = run_dir / "stage-13"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a dialectical reduction")

        repaired_response = json.dumps({
            "derivation_items": [
                {"id": "d1", "claim_ids": ["H1"], "depends_on": ["premise:B1"]},
                {"id": "d2", "claim_ids": ["H1", "A1"], "depends_on": ["premise:A1", "d1"]},
                # A pure-H1 conclusion step that depends on d2 — this is
                # what makes d2 (and A1) genuinely reachable, not orphaned.
                {"id": "d3", "claim_ids": ["H1"], "depends_on": ["d2"]},
            ]
        })
        llm = FakeLLMClient(repaired_response)

        result = _execute_iterative_refine(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        assert result.status == StageStatus.DONE
        assert len(llm.calls) == 1
        log = json.loads((stage_dir / "refinement_log.json").read_text(encoding="utf-8"))
        assert log["skipped"] is False
        assert len(log["iterations"]) == 1
        assert log["iterations"][0]["vacuous_before"] == ["A1"]
        assert log["iterations"][0]["vacuous_after"] == []
        summary = json.loads(
            (stage_dir / "experiment_final" / "evidence_summary.json").read_text(encoding="utf-8")
        )
        assert summary["content_warnings"] == []
        assert len(summary["derivation_items"]) == 3

    def test_no_vacuous_premises_skips_repair_loop(self, tmp_path: Path) -> None:
        """When Stage 12's derivation already uses every premise, Stage 13
        must not call the LLM at all — the existing no-op convergence
        path must still apply."""
        from researchclaw.pipeline.stage_impls._execution import _execute_iterative_refine

        claims = [
            {"id": "H1", "type": "proposed", "text": "The thesis."},
            {"id": "B1", "type": "baseline", "text": "The baseline.", "targets": ["H1"]},
        ]
        clean_derivation = [
            {"id": "d1", "claim_ids": ["H1"], "depends_on": ["premise:B1"]},
        ]
        run_dir = self._run_dir_with_evidence(
            tmp_path, claims=claims, derivation_items=clean_derivation,
        )
        stage_dir = run_dir / "stage-13"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a dialectical reduction")
        llm = FakeLLMClient("should not be called")

        result = _execute_iterative_refine(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        assert result.status == StageStatus.DONE
        assert len(llm.calls) == 0
        log = json.loads((stage_dir / "refinement_log.json").read_text(encoding="utf-8"))
        assert log["skipped"] is True
        assert log["iterations"] == []

    def test_repair_loop_respects_max_cycles(self, tmp_path: Path) -> None:
        """A premise that stays vacuous forever must stop after exactly
        max_cycles attempts, not loop unboundedly."""
        from researchclaw.pipeline.stage_impls._execution import _execute_iterative_refine

        claims = [
            {"id": "H1", "type": "proposed", "text": "The thesis."},
            {"id": "A1", "type": "ablation", "text": "The ablation.", "targets": ["H1"]},
        ]
        always_vacuous = [
            {"id": "orphan", "claim_ids": ["H1", "A1"], "depends_on": ["premise:A1"]},
        ]
        run_dir = self._run_dir_with_evidence(
            tmp_path, claims=claims, derivation_items=always_vacuous,
        )
        stage_dir = run_dir / "stage-13"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a dialectical reduction")
        object.__setattr__(cfg.experiment.derivation_refine, "max_cycles", 2)

        # Every repair attempt returns the same unresolved shape.
        llm = FakeLLMClient(json.dumps({"derivation_items": always_vacuous}))

        result = _execute_iterative_refine(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        assert result.status == StageStatus.DONE
        assert len(llm.calls) == 2
        log = json.loads((stage_dir / "refinement_log.json").read_text(encoding="utf-8"))
        assert len(log["iterations"]) == 2
        assert "still vacuous" in log["skip_reason"]

    def test_disabled_skips_repair_loop(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._execution import _execute_iterative_refine

        claims = [
            {"id": "H1", "type": "proposed", "text": "The thesis."},
            {"id": "A1", "type": "ablation", "text": "The ablation.", "targets": ["H1"]},
        ]
        vacuous_derivation = [
            {"id": "orphan", "claim_ids": ["H1", "A1"], "depends_on": ["premise:A1"]},
        ]
        run_dir = self._run_dir_with_evidence(
            tmp_path, claims=claims, derivation_items=vacuous_derivation,
        )
        stage_dir = run_dir / "stage-13"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a dialectical reduction")
        object.__setattr__(cfg.experiment.derivation_refine, "enabled", False)
        llm = FakeLLMClient("should not be called")

        result = _execute_iterative_refine(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

        assert result.status == StageStatus.DONE
        assert len(llm.calls) == 0
        log = json.loads((stage_dir / "refinement_log.json").read_text(encoding="utf-8"))
        assert log["skipped"] is True


# ---------------------------------------------------------------------------
# Stage 14: claim verdicts + analysis.md
# ---------------------------------------------------------------------------


class TestHistoricResultAnalysis:
    def test_writes_verdicts_and_analysis(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._analysis import _execute_result_analysis

        run_dir = tmp_path / "run"
        s9 = run_dir / "stage-09"
        s9.mkdir(parents=True)
        (s9 / "exp_plan.yaml").write_text(
            yaml.dump({"evidence_method": "historic", "claims": []}), encoding="utf-8",
        )
        s12 = run_dir / "stage-12" / "runs"
        s12.mkdir(parents=True)
        (s12 / "evidence_summary.json").write_text(json.dumps({
            "evidence_method": "historic",
            "claims": [{"id": "C1", "text": "The thesis.", "type": "proposed"}],
            "evidence_items": [
                {"id": "E1", "cite_key": "src1", "quote": "q1", "stance": "for", "claim_ids": ["C1"]},
            ],
        }), encoding="utf-8")
        stage_dir = run_dir / "stage-14"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic=HISTORY_TOPIC)

        result = _execute_result_analysis(stage_dir, run_dir, cfg, AdapterBundle(), llm=None)

        assert result.status == StageStatus.DONE
        summary = json.loads((stage_dir / "experiment_summary.json").read_text(encoding="utf-8"))
        assert summary["claims"][0]["verdict"] == "supported"
        assert (stage_dir / "analysis.md").is_file()
        assert "C1" in (stage_dir / "analysis.md").read_text(encoding="utf-8")


class TestDerivedResultAnalysis:
    def test_writes_established_verdict(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._analysis import _execute_result_analysis

        run_dir = tmp_path / "run"
        s9 = run_dir / "stage-09"
        s9.mkdir(parents=True)
        (s9 / "exp_plan.yaml").write_text(
            yaml.dump({"evidence_method": "derived", "claims": []}), encoding="utf-8",
        )
        s12 = run_dir / "stage-12" / "runs"
        s12.mkdir(parents=True)
        (s12 / "evidence_summary.json").write_text(json.dumps({
            "evidence_method": "derived",
            "claims": [{"id": "C1", "text": "The thesis.", "type": "proposed"}],
            "derivation_items": [
                {"id": "D1", "claim_ids": ["C1"], "statement": "step", "justification": "j", "depends_on": []},
            ],
        }), encoding="utf-8")
        stage_dir = run_dir / "stage-14"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a dialectical reduction")

        result = _execute_result_analysis(stage_dir, run_dir, cfg, AdapterBundle(), llm=None)

        assert result.status == StageStatus.DONE
        summary = json.loads((stage_dir / "experiment_summary.json").read_text(encoding="utf-8"))
        assert summary["claims"][0]["verdict"] == "established"
        assert (stage_dir / "analysis.md").is_file()

    def test_gap_identified_when_no_derivation_steps(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._analysis import _execute_result_analysis

        run_dir = tmp_path / "run"
        s9 = run_dir / "stage-09"
        s9.mkdir(parents=True)
        (s9 / "exp_plan.yaml").write_text(
            yaml.dump({"evidence_method": "derived", "claims": []}), encoding="utf-8",
        )
        s12 = run_dir / "stage-12" / "runs"
        s12.mkdir(parents=True)
        (s12 / "evidence_summary.json").write_text(json.dumps({
            "evidence_method": "derived",
            "claims": [{"id": "C1", "text": "The thesis.", "type": "proposed"}],
            "derivation_items": [],
        }), encoding="utf-8")
        stage_dir = run_dir / "stage-14"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a dialectical reduction")

        result = _execute_result_analysis(stage_dir, run_dir, cfg, AdapterBundle(), llm=None)

        summary = json.loads((stage_dir / "experiment_summary.json").read_text(encoding="utf-8"))
        assert summary["claims"][0]["verdict"] == "gap_identified"


# ---------------------------------------------------------------------------
# Stage 15: _execute_nonexperimental_research_decision
#
# The numeric path's MINIMUM QUALITY CRITERIA (>=2 baselines with numeric
# results, a units-bearing metric, >=3 seeds/condition, per-seed ablation
# integrity) and its "no_conditions" experiment-diagnosis hint presuppose a
# runnable experiment — structurally unsatisfiable for a derivation or
# documentary-evidence paper. Found in a live run: faced with
# those impossible criteria, the model invented
# its own escape narrative (a PROCEED premised on "2+ REFINE cycles already
# spent" when zero had actually run), which masked whether the PIVOT/REFINE
# rollback fix even had a chance to fire. These tests cover the dedicated
# derived/historic decision path instead.
# ---------------------------------------------------------------------------


class TestPromptBankResearchDecisionOverride:
    def test_theory_bank_overrides_with_derivation_criteria(self) -> None:
        from researchclaw.prompts import PromptManager
        sp = PromptManager(domain="theory").for_stage("research_decision", analysis="ANALYSIS_TEXT")
        assert "derivation" in sp.system.lower()
        assert "ANALYSIS_TEXT" in sp.user
        assert "assumption_dependent" in sp.user or "assumption-dependent" in sp.user
        assert "≥3 seeds" not in sp.user

    def test_history_bank_overrides_with_documentary_criteria(self) -> None:
        from researchclaw.prompts import PromptManager
        sp = PromptManager(domain="history").for_stage("research_decision", analysis="ANALYSIS_TEXT")
        assert "documentary" in sp.system.lower()
        assert "ANALYSIS_TEXT" in sp.user
        assert "refuted" in sp.user
        assert "≥3 seeds" not in sp.user

    def test_ml_bank_keeps_numeric_criteria(self) -> None:
        # Via the raw module dict, not PromptManager(domain="ml") — the ml
        # domain auto-loads a repo-root prompts.default.yaml if present,
        # which would shadow this and isn't what's under test here.
        from researchclaw.prompts import ml
        assert "≥3 seeds" in ml.STAGES["research_decision"]["user"]


class TestDerivedResearchDecision:
    def _run_dir_with_summary(self, tmp_path: Path, *, claims: list[dict]) -> Path:
        run_dir = tmp_path / "run"
        s9 = run_dir / "stage-09"
        s9.mkdir(parents=True)
        (s9 / "exp_plan.yaml").write_text(
            yaml.dump({"evidence_method": "derived", "claims": claims}), encoding="utf-8",
        )
        s14 = run_dir / "stage-14"
        s14.mkdir(parents=True)
        (s14 / "experiment_summary.json").write_text(
            json.dumps({"evidence_method": "derived", "claims": claims}), encoding="utf-8",
        )
        (s14 / "analysis.md").write_text("# Analysis\n", encoding="utf-8")
        # A stray computational diagnosis file, as if experiment_repair.py's
        # generic diagnosis ran anyway — the derived path must not surface it.
        (run_dir / "experiment_diagnosis.json").write_text(json.dumps({
            "quality_assessment": {"mode": "technical_report", "sufficient": False, "deficiency_types": ["no_conditions"]},
        }), encoding="utf-8")
        return run_dir

    def test_established_claims_proceed_with_no_warnings(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._analysis import _execute_research_decision

        claims = [{"id": "H1", "type": "proposed", "text": "The thesis.", "verdict": "established"}]
        run_dir = self._run_dir_with_summary(tmp_path, claims=claims)
        stage_dir = run_dir / "stage-15"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a dialectical reduction")
        fake = FakeLLMClient("## Decision\nPROCEED\n\n## Justification\nAll claims established.\n")

        result = _execute_research_decision(stage_dir, run_dir, cfg, AdapterBundle(), llm=fake)

        assert result.status == StageStatus.DONE
        assert result.decision == "proceed"
        payload = json.loads((stage_dir / "decision_structured.json").read_text(encoding="utf-8"))
        assert payload["quality_warnings"] == []

    def test_gap_identified_claim_flagged_if_decision_is_proceed(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._analysis import _execute_research_decision

        claims = [{"id": "H1", "type": "proposed", "text": "The thesis.", "verdict": "gap_identified"}]
        run_dir = self._run_dir_with_summary(tmp_path, claims=claims)
        stage_dir = run_dir / "stage-15"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a dialectical reduction")
        fake = FakeLLMClient("## Decision\nPROCEED\n\n## Justification\nGood enough.\n")

        result = _execute_research_decision(stage_dir, run_dir, cfg, AdapterBundle(), llm=fake)

        assert result.decision == "proceed"
        payload = json.loads((stage_dir / "decision_structured.json").read_text(encoding="utf-8"))
        assert len(payload["quality_warnings"]) == 1
        assert "H1" in payload["quality_warnings"][0]

    def test_gap_identified_claim_with_refine_decision_no_warning(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._analysis import _execute_research_decision

        claims = [{"id": "H1", "type": "proposed", "text": "The thesis.", "verdict": "gap_identified"}]
        run_dir = self._run_dir_with_summary(tmp_path, claims=claims)
        stage_dir = run_dir / "stage-15"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a dialectical reduction")
        fake = FakeLLMClient("## Decision\nREFINE\n\n## Justification\nClose the gap.\n")

        result = _execute_research_decision(stage_dir, run_dir, cfg, AdapterBundle(), llm=fake)

        assert result.decision == "refine"
        payload = json.loads((stage_dir / "decision_structured.json").read_text(encoding="utf-8"))
        assert payload["quality_warnings"] == []

    def test_prompt_carries_verdict_summary_not_computational_diagnosis(self, tmp_path: Path) -> None:
        """The prompt sent to the LLM must summarize claim verdicts, and must
        NOT surface the numeric path's no_conditions diagnosis file (even
        though it exists on disk) — that's the false signal that let the
        model invent its own "2+ cycles already spent" escape hatch live."""
        from researchclaw.pipeline.stage_impls._analysis import _execute_research_decision

        claims = [{"id": "H1", "type": "proposed", "text": "The thesis.", "verdict": "assumption_dependent"}]
        run_dir = self._run_dir_with_summary(tmp_path, claims=claims)
        stage_dir = run_dir / "stage-15"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic="a dialectical reduction")
        fake = FakeLLMClient("## Decision\nPROCEED\n\n## Justification\nSound.\n")

        _execute_research_decision(stage_dir, run_dir, cfg, AdapterBundle(), llm=fake)

        sent_user = fake.calls[-1][0]["content"]
        assert "assumption_dependent" in sent_user
        assert "DERIVATION VERDICT SUMMARY" in sent_user
        assert "no_conditions" not in sent_user


class TestHistoricResearchDecision:
    def _run_dir_with_summary(self, tmp_path: Path, *, claims: list[dict]) -> Path:
        run_dir = tmp_path / "run"
        s9 = run_dir / "stage-09"
        s9.mkdir(parents=True)
        (s9 / "exp_plan.yaml").write_text(
            yaml.dump({"evidence_method": "historic", "claims": claims}), encoding="utf-8",
        )
        s14 = run_dir / "stage-14"
        s14.mkdir(parents=True)
        (s14 / "experiment_summary.json").write_text(
            json.dumps({"evidence_method": "historic", "claims": claims}), encoding="utf-8",
        )
        (s14 / "analysis.md").write_text("# Analysis\n", encoding="utf-8")
        return run_dir

    def test_supported_claims_proceed_with_no_warnings(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._analysis import _execute_research_decision

        claims = [{"id": "C1", "type": "proposed", "text": "The thesis.", "verdict": "supported"}]
        run_dir = self._run_dir_with_summary(tmp_path, claims=claims)
        stage_dir = run_dir / "stage-15"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic=HISTORY_TOPIC)
        fake = FakeLLMClient("## Decision\nPROCEED\n\n## Justification\nWell supported.\n")

        result = _execute_research_decision(stage_dir, run_dir, cfg, AdapterBundle(), llm=fake)

        assert result.decision == "proceed"
        payload = json.loads((stage_dir / "decision_structured.json").read_text(encoding="utf-8"))
        assert payload["quality_warnings"] == []

    def test_refuted_claim_flagged_if_decision_is_not_pivot(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._analysis import _execute_research_decision

        claims = [{"id": "C1", "type": "proposed", "text": "The thesis.", "verdict": "refuted"}]
        run_dir = self._run_dir_with_summary(tmp_path, claims=claims)
        stage_dir = run_dir / "stage-15"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic=HISTORY_TOPIC)
        fake = FakeLLMClient("## Decision\nPROCEED\n\n## Justification\nGood enough.\n")

        result = _execute_research_decision(stage_dir, run_dir, cfg, AdapterBundle(), llm=fake)

        assert result.decision == "proceed"
        payload = json.loads((stage_dir / "decision_structured.json").read_text(encoding="utf-8"))
        assert len(payload["quality_warnings"]) == 1
        assert "C1" in payload["quality_warnings"][0]

    def test_refuted_claim_with_pivot_decision_no_warning(self, tmp_path: Path) -> None:
        from researchclaw.pipeline.stage_impls._analysis import _execute_research_decision

        claims = [{"id": "C1", "type": "proposed", "text": "The thesis.", "verdict": "refuted"}]
        run_dir = self._run_dir_with_summary(tmp_path, claims=claims)
        stage_dir = run_dir / "stage-15"
        stage_dir.mkdir(parents=True)
        cfg = _make_config(tmp_path, topic=HISTORY_TOPIC)
        fake = FakeLLMClient("## Decision\nPIVOT\n\n## Justification\nCentral claim refuted.\n")

        result = _execute_research_decision(stage_dir, run_dir, cfg, AdapterBundle(), llm=fake)

        assert result.decision == "pivot"
        payload = json.loads((stage_dir / "decision_structured.json").read_text(encoding="utf-8"))
        assert payload["quality_warnings"] == []
