"""Re-entry versioning: completed stages are snapshotted, never overwritten in place."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch


class TestAutoVersionCompletedStage:
    """auto_version_completed_stage() is the generic re-entry safety net:
    before a stage that already has completed output gets re-executed
    (manual --from-stage, a rerun after a pipeline fix), its directory is
    snapshotted to stage-NN_v{k}/ instead of being silently overwritten in
    place — this is the same convention _version_rollback_stages already
    uses for the internal PIVOT/REFINE loop, applied generically to every
    stage re-execution regardless of caller."""

    def test_rename_failure_does_not_abort_the_run(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from researchclaw.pipeline._helpers import auto_version_completed_stage

        run_dir = tmp_path / "run"
        stage_dir = run_dir / "stage-04"
        stage_dir.mkdir(parents=True)
        (stage_dir / "decision.json").write_text(
            json.dumps({"status": "done"}), encoding="utf-8",
        )

        with patch.object(Path, "rename", side_effect=PermissionError("denied")):
            result = auto_version_completed_stage(run_dir, 4)

        assert result is None
        assert stage_dir.exists()  # left in place; the stage will overwrite it

    def test_versions_a_completed_stage_before_rerun(self, tmp_path: Path) -> None:
        from researchclaw.pipeline._helpers import auto_version_completed_stage

        run_dir = tmp_path / "run"
        stage_dir = run_dir / "stage-04"
        stage_dir.mkdir(parents=True)
        (stage_dir / "decision.json").write_text(
            json.dumps({"status": "done"}), encoding="utf-8",
        )
        (stage_dir / "candidates.jsonl").write_text("old data\n", encoding="utf-8")

        result = auto_version_completed_stage(run_dir, 4)

        assert result == run_dir / "stage-04_v1"
        assert not stage_dir.exists()
        assert (run_dir / "stage-04_v1" / "candidates.jsonl").read_text(
            encoding="utf-8"
        ) == "old data\n"

    def test_noop_when_stage_never_ran(self, tmp_path: Path) -> None:
        from researchclaw.pipeline._helpers import auto_version_completed_stage

        run_dir = tmp_path / "run"
        run_dir.mkdir()

        assert auto_version_completed_stage(run_dir, 4) is None

    def test_noop_when_stage_dir_has_no_decision_json(self, tmp_path: Path) -> None:
        """A directory left behind by an in-progress/failed attempt (no
        decision.json yet) is not real prior work and must not be
        snapshotted as if it were."""
        from researchclaw.pipeline._helpers import auto_version_completed_stage

        run_dir = tmp_path / "run"
        stage_dir = run_dir / "stage-04"
        stage_dir.mkdir(parents=True)
        (stage_dir / "partial.txt").write_text("mid-flight", encoding="utf-8")

        assert auto_version_completed_stage(run_dir, 4) is None
        assert stage_dir.exists()

    def test_noop_when_decision_status_is_not_done(self, tmp_path: Path) -> None:
        from researchclaw.pipeline._helpers import auto_version_completed_stage

        run_dir = tmp_path / "run"
        stage_dir = run_dir / "stage-04"
        stage_dir.mkdir(parents=True)
        (stage_dir / "decision.json").write_text(
            json.dumps({"status": "failed"}), encoding="utf-8",
        )

        assert auto_version_completed_stage(run_dir, 4) is None
        assert stage_dir.exists()

    def test_second_rerun_increments_version(self, tmp_path: Path) -> None:
        from researchclaw.pipeline._helpers import auto_version_completed_stage

        run_dir = tmp_path / "run"
        (run_dir / "stage-04_v1").mkdir(parents=True)
        stage_dir = run_dir / "stage-04"
        stage_dir.mkdir()
        (stage_dir / "decision.json").write_text(
            json.dumps({"status": "done"}), encoding="utf-8",
        )

        result = auto_version_completed_stage(run_dir, 4)

        assert result == run_dir / "stage-04_v2"

    def test_latest_own_version_dir_picks_highest_version(
        self, tmp_path: Path
    ) -> None:
        from researchclaw.pipeline._helpers import latest_own_version_dir

        run_dir = tmp_path / "run"
        (run_dir / "stage-06_v1").mkdir(parents=True)
        (run_dir / "stage-06_v3").mkdir(parents=True)
        (run_dir / "stage-06_v2").mkdir(parents=True)

        assert latest_own_version_dir(run_dir, 6) == run_dir / "stage-06_v3"

    def test_latest_own_version_dir_none_when_never_versioned(
        self, tmp_path: Path
    ) -> None:
        from researchclaw.pipeline._helpers import latest_own_version_dir

        run_dir = tmp_path / "run"
        run_dir.mkdir()

        assert latest_own_version_dir(run_dir, 6) is None



class TestReadPriorArtifactIgnoresArchivedDirs:
    def test_archived_sibling_does_not_shadow_live_stage(self, tmp_path: Path) -> None:
        from researchclaw.pipeline._helpers import _find_prior_file, _read_prior_artifact

        run_dir = tmp_path / "run"
        for name, text in (("stage-05", "live"), ("stage-05.old", "stale"),
                           ("stage-05.pre-fix", "stale")):
            (run_dir / name).mkdir(parents=True)
            (run_dir / name / "x.md").write_text(text, encoding="utf-8")

        assert _read_prior_artifact(run_dir, "x.md") == "live"
        assert _find_prior_file(run_dir, "x.md") == run_dir / "stage-05" / "x.md"

    def test_versioned_dirs_still_rank_below_live(self, tmp_path: Path) -> None:
        from researchclaw.pipeline._helpers import _read_prior_artifact

        run_dir = tmp_path / "run"
        for name, text in (("stage-05", "live"), ("stage-05_v1", "old")):
            (run_dir / name).mkdir(parents=True)
            (run_dir / name / "x.md").write_text(text, encoding="utf-8")
        assert _read_prior_artifact(run_dir, "x.md") == "live"


class TestPipelineSnapshotsOnReentry:
    def test_execute_pipeline_versions_completed_stage_before_rerun(
        self, tmp_path: Path
    ) -> None:
        from researchclaw.adapters import AdapterBundle
        from researchclaw.config import RCConfig
        from researchclaw.pipeline import runner
        from researchclaw.pipeline.executor import StageResult
        from researchclaw.pipeline.stages import Stage, StageStatus

        cfg = RCConfig.from_dict(
            {
                "project": {"name": "t", "mode": "docs-first"},
                "research": {"topic": "t"},
                "runtime": {"timezone": "UTC"},
                "notifications": {"channel": "local"},
                "knowledge_base": {"backend": "markdown", "root": str(tmp_path / "kb")},
                "openclaw_bridge": {},
                "llm": {"provider": "openai-compatible", "base_url": "http://x/v1",
                        "api_key_env": "K", "api_key": "k"},
            },
            project_root=tmp_path, check_paths=False,
        )
        run_dir = tmp_path / "run"
        prior = run_dir / "stage-01"
        prior.mkdir(parents=True)
        (prior / "decision.json").write_text(json.dumps({"status": "done"}), encoding="utf-8")
        (prior / "goal.md").write_text("first run", encoding="utf-8")

        seen: dict[str, bool] = {}

        def fake_execute(stage, **kwargs):
            seen["stage_dir_present_at_start"] = (run_dir / "stage-01").exists()
            return StageResult(stage=stage, status=StageStatus.DONE, artifacts=("goal.md",))

        with patch.object(runner, "execute_stage", side_effect=fake_execute):
            runner.execute_pipeline(
                run_dir=run_dir, run_id="r", config=cfg, adapters=AdapterBundle(),
                from_stage=Stage.TOPIC_INIT, to_stage=Stage.TOPIC_INIT,
            )

        assert seen["stage_dir_present_at_start"] is False
        assert (run_dir / "stage-01_v1" / "goal.md").read_text(encoding="utf-8") == "first run"
