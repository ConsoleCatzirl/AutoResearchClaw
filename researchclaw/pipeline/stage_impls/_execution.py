"""Stages 11-13: Resource planning, experiment execution, and iterative refinement."""

from __future__ import annotations

import json
import logging
import math
import re
import time as _time
from pathlib import Path
from typing import Any

from researchclaw.adapters import AdapterBundle
from researchclaw.config import RCConfig
from researchclaw.experiment.validator import (
    CodeValidation,
    format_issues_for_llm,
    validate_code,
)
from researchclaw.llm.client import LLMClient
from researchclaw.pipeline._domain import _detect_domain
from researchclaw.pipeline.claim_schema import ClaimSet, vacuous_premise_ids
from researchclaw.pipeline._helpers import (
    StageResult,
    _chat_with_prompt,
    _detect_runtime_issues,
    _ensure_sandbox_deps,
    _extract_code_block,
    _extract_multi_file_blocks,
    _get_evolution_overlay,
    _load_hardware_profile,
    _parse_metrics_from_stdout,
    _read_prior_artifact,
    _safe_filename,
    _safe_json_loads,
    _utcnow_iso,
    _write_stage_meta,
)
from researchclaw.pipeline.stages import Stage, StageStatus
from researchclaw.prompts import PromptManager

logger = logging.getLogger(__name__)

# Hard ceiling on stage 13's derivation-repair loop (see
# _repair_vacuous_derivation), regardless of config.experiment
# .derivation_refine.max_cycles — mirrors experiment_repair.py's
# MAX_REPAIR_CYCLES pattern for the same reason: a config typo shouldn't
# be able to turn one stage into an unbounded LLM-call loop.
MAX_DERIVATION_REFINE_CYCLES = 5


def _execute_resource_planning(
    stage_dir: Path,
    run_dir: Path,
    config: RCConfig,
    adapters: AdapterBundle,
    *,
    llm: LLMClient | None = None,
    prompts: PromptManager | None = None,
) -> StageResult:
    exp_plan = _read_prior_artifact(run_dir, "exp_plan.yaml") or ""

    from researchclaw.pipeline._domain import resolve_evidence_method
    _evidence_method_11 = resolve_evidence_method(config, run_dir)
    if _evidence_method_11 in ("derived", "historic"):
        schedule = {
            "tasks": [],
            "total_gpu_budget": 0,
            "generated": _utcnow_iso(),
            "_meta": {
                "source": "nonexperimental_noop",
                "note": f"No compute schedule applies — evidence_method: {_evidence_method_11}.",
            },
        }
        (stage_dir / "schedule.json").write_text(
            json.dumps(schedule, indent=2), encoding="utf-8"
        )
        return StageResult(
            stage=Stage.RESOURCE_PLANNING,
            status=StageStatus.DONE,
            artifacts=("schedule.json",),
            evidence_refs=("stage-11/schedule.json",),
        )

    schedule: dict[str, Any] | None = None
    schedule_source = "template"
    if llm is not None:
        _pm = prompts or PromptManager()
        _overlay = _get_evolution_overlay(run_dir, "resource_planning")
        sp = _pm.for_stage("resource_planning", evolution_overlay=_overlay, exp_plan=exp_plan)
        resp = _chat_with_prompt(
            llm,
            sp.system,
            sp.user,
            json_mode=sp.json_mode,
            max_tokens=sp.max_tokens,
        )
        parsed = _safe_json_loads(resp.content, {})
        if (
            isinstance(parsed, dict)
            and isinstance(parsed.get("tasks"), list)
            and parsed["tasks"]
        ):
            schedule = parsed
            schedule_source = "model"
        elif isinstance(parsed, dict):
            logger.warning(
                "Stage 11: model response missing/empty 'tasks' list "
                "(received keys: %s); falling back to template",
                sorted(parsed.keys()),
            )
    if schedule is None:
        schedule = {
            "tasks": [
                {
                    "id": "baseline",
                    "name": "Run baseline",
                    "depends_on": [],
                    "gpu_count": 1,
                    "estimated_minutes": 20,
                    "priority": "high",
                },
                {
                    "id": "proposed",
                    "name": "Run proposed method",
                    "depends_on": ["baseline"],
                    "gpu_count": 1,
                    "estimated_minutes": 30,
                    "priority": "high",
                },
            ],
            "total_gpu_budget": 1,
            "generated": _utcnow_iso(),
        }
    schedule.setdefault("generated", _utcnow_iso())
    schedule["_meta"] = {"source": schedule_source}
    (stage_dir / "schedule.json").write_text(
        json.dumps(schedule, indent=2), encoding="utf-8"
    )
    return StageResult(
        stage=Stage.RESOURCE_PLANNING,
        status=StageStatus.DONE,
        artifacts=("schedule.json",),
        evidence_refs=("stage-11/schedule.json",),
    )


def _estimate_stage12_footprint_bytes(run_dir: Path) -> int:
    """Sum the on-disk size of stage-12 and any stage-12_v* siblings."""
    total = 0
    for d in run_dir.glob("stage-12*"):
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
            except OSError:
                continue
    return total


def _execute_experiment_run(
    stage_dir: Path,
    run_dir: Path,
    config: RCConfig,
    adapters: AdapterBundle,
    *,
    llm: LLMClient | None = None,
    prompts: PromptManager | None = None,
) -> StageResult:
    from researchclaw.experiment.factory import create_sandbox
    from researchclaw.experiment.runner import ExperimentRunner

    schedule_text = _read_prior_artifact(run_dir, "schedule.json") or "{}"
    # Try multi-file experiment directory first, fall back to single file
    exp_dir_path = _read_prior_artifact(run_dir, "experiment/")
    code_text = ""
    if exp_dir_path and Path(exp_dir_path).is_dir():
        main_path = Path(exp_dir_path) / "main.py"
        if main_path.exists():
            try:
                code_text = main_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                code_text = ""
    if not code_text:
        code_text = _read_prior_artifact(run_dir, "experiment.py") or ""

    runs_dir = stage_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    mode = config.experiment.mode

    # ── Non-computational bypass ─────────────────────────────────────────
    from researchclaw.pipeline._domain import resolve_evidence_method
    _evidence_method_12 = resolve_evidence_method(config, run_dir)
    if _evidence_method_12 in ("derived", "historic"):
        return _execute_nonexperimental_evidence_collection(
            stage_dir, run_dir, config, _evidence_method_12, llm=llm,
        )
    # ── End non-computational bypass ──────────────────────────────────────

    # ── ColliderAgent physics mode ─────────────────────────────────────
    if mode == "collider_agent":
        from researchclaw.experiment.collider_agent_sandbox import ColliderAgentSandbox

        # Read physics prompt from Stage 10 artifact (collider_plan.md)
        # or fall back to the experiment design plan
        prompt_text = _read_prior_artifact(run_dir, "collider_plan.md") or ""
        if not prompt_text:
            # Try exp_plan.yaml as fallback — Stage 9 artifact
            prompt_text = _read_prior_artifact(run_dir, "exp_plan.yaml") or ""
        if not prompt_text:
            logger.warning(
                "Stage 12 (collider_agent): no collider_plan.md found — "
                "using generic placeholder prompt"
            )
            prompt_text = (
                "# Physics Analysis Task\n\n"
                "Run the collider physics pipeline for the configured topic.\n"
                "Generate exclusion contours and output figures to output/figures/.\n"
            )

        ca_cfg = config.experiment.collider_agent
        workspace = runs_dir / (ca_cfg.working_dir or "collider_workspace")

        # Incremental re-entry: snapshot prior workspace under stage-12_v{N}
        # BEFORE the sandbox prepares the new prompt, so the merge step can
        # recover the previous results.json. Only fires when prior workspace
        # is non-empty (models/ or events/ contain artifacts).
        if (
            getattr(ca_cfg, "incremental", False)
            and workspace.is_dir()
            and (
                ((workspace / "models").is_dir() and any((workspace / "models").iterdir()))
                or ((workspace / "events").is_dir() and any((workspace / "events").iterdir()))
            )
        ):
            import shutil as _shutil_inc

            existing_versions = sorted(
                p for p in run_dir.glob("stage-12_v*")
                if p.is_dir() and p.name.replace("stage-12_v", "").isdigit()
            )
            next_v = (
                int(existing_versions[-1].name.replace("stage-12_v", "")) + 1
                if existing_versions
                else 1
            )
            snap_dir = run_dir / f"stage-12_v{next_v}"
            try:
                _shutil_inc.copytree(stage_dir, snap_dir, symlinks=False)
                logger.info(
                    "Incremental snapshot: %s → %s",
                    stage_dir.name,
                    snap_dir.name,
                )
            except OSError as _snap_err:
                logger.warning(
                    "Incremental snapshot failed: %s — proceeding without history",
                    _snap_err,
                )
            else:
                _summary_lines = [
                    f"timestamp: {_utcnow_iso()}",
                    "trigger: incremental re-entry",
                ]
                _prev_results = runs_dir / "results.json"
                if _prev_results.is_file():
                    try:
                        _pr = json.loads(_prev_results.read_text(encoding="utf-8"))
                        _summary_lines.append(
                            f"prior_metrics: {json.dumps(_pr.get('metrics', {}))[:300]}"
                        )
                    except (OSError, json.JSONDecodeError):
                        pass
                (snap_dir / "INCREMENTAL_SNAPSHOT.txt").write_text(
                    "\n".join(_summary_lines) + "\n", encoding="utf-8"
                )
                # Disk-guard: warn (do not abort) when cumulative footprint > 20 GB
                _footprint = _estimate_stage12_footprint_bytes(run_dir)
                _GB = 1024 * 1024 * 1024
                if _footprint > 20 * _GB:
                    logger.warning(
                        "Incremental footprint cumulative across stage-12*/ is "
                        "%.1f GB. Consider `rm -rf %s/stage-12_v*` to reclaim space.",
                        _footprint / _GB,
                        run_dir,
                    )

        workspace.mkdir(parents=True, exist_ok=True)

        sandbox = ColliderAgentSandbox(ca_cfg, workspace)
        result = sandbox.run(prompt_text, timeout_sec=ca_cfg.timeout_sec)

        # Read structured results.json written by ColliderAgentSandbox
        structured_results = None
        results_json_path = workspace / "results.json"
        if results_json_path.exists():
            try:
                import json as _json
                structured_results = _json.loads(results_json_path.read_text(encoding="utf-8"))
                # Copy to runs dir for easy access
                (runs_dir / "results.json").write_text(
                    results_json_path.read_text(encoding="utf-8"), encoding="utf-8"
                )
            except Exception:  # noqa: BLE001
                structured_results = None

        if result.returncode == 0 and not result.timed_out:
            run_status = "completed"
        elif result.timed_out and result.metrics:
            run_status = "partial"
        else:
            run_status = "failed"

        run_payload: dict[str, Any] = {
            "run_id": "run-1",
            "task_id": "collider-agent-main",
            "status": run_status,
            "metrics": result.metrics,
            "elapsed_sec": result.elapsed_sec,
            "stdout": result.stdout[:4000] if result.stdout else "",
            "stderr": result.stderr[:2000] if result.stderr else "",
            "timed_out": result.timed_out,
            "completed_at": _utcnow_iso(),
        }
        if structured_results is not None:
            run_payload["structured_results"] = structured_results

        import json as _json_io
        (runs_dir / "run-1.json").write_text(
            _json_io.dumps(run_payload, indent=2), encoding="utf-8"
        )

        return StageResult(
            stage=Stage.EXPERIMENT_RUN,
            status=StageStatus.DONE,
            artifacts=("runs/",),
            evidence_refs=("stage-12/runs/",),
        )
    # ── End ColliderAgent mode ──────────────────────────────────────────

    if mode in ("sandbox", "docker"):
        # P7: Auto-install missing dependencies before subprocess sandbox
        if mode == "sandbox":
            _all_code = code_text
            if exp_dir_path and Path(exp_dir_path).is_dir():
                for _pyf in Path(exp_dir_path).glob("*.py"):
                    try:
                        _all_code += "\n" + _pyf.read_text(encoding="utf-8")
                    except (OSError, UnicodeDecodeError):
                        pass
            _ensure_sandbox_deps(_all_code, config.experiment.sandbox.python_path)

        sandbox = create_sandbox(config.experiment, runs_dir / "sandbox")
        # Use run_project for multi-file, run for single-file
        if exp_dir_path and Path(exp_dir_path).is_dir():
            result = sandbox.run_project(
                Path(exp_dir_path), timeout_sec=config.experiment.time_budget_sec
            )
        else:
            result = sandbox.run(
                code_text, timeout_sec=config.experiment.time_budget_sec
            )
        # Try to read structured results.json from sandbox working dir
        structured_results: dict[str, Any] | None = None
        sandbox_project = runs_dir / "sandbox" / "_project"
        results_json_path = sandbox_project / "results.json"
        if results_json_path.exists():
            try:
                structured_results = json.loads(
                    results_json_path.read_text(encoding="utf-8")
                )
                # Copy results.json to runs dir for easy access
                (runs_dir / "results.json").write_text(
                    results_json_path.read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
            except (json.JSONDecodeError, OSError):
                structured_results = None

        # If sandbox metrics are empty, try to parse from stdout
        effective_metrics = result.metrics
        if not effective_metrics and result.stdout:
            effective_metrics = _parse_metrics_from_stdout(result.stdout)

        # Determine run status: completed / partial (timed out with data) / failed
        # R6-2: Detect stdout failure signals even when exit code is 0
        _stdout_has_failure = bool(
            result.stdout
            and not effective_metrics
            and any(
                sig in result.stdout
                for sig in ("FAIL:", "NaN/divergence", "Traceback (most recent")
            )
        )
        if result.returncode == 0 and not result.timed_out and not _stdout_has_failure:
            run_status = "completed"
        elif result.timed_out and effective_metrics:
            run_status = "partial"
            logger.warning(
                "Experiment timed out but captured %d partial metrics",
                len(effective_metrics),
            )
        else:
            run_status = "failed"
            if _stdout_has_failure:
                logger.warning(
                    "Experiment exited cleanly but stdout contains failure signals"
                )

        # P1: Warn if experiment completed suspiciously fast (trivially easy benchmark)
        if run_status == "completed" and result.elapsed_sec and result.elapsed_sec < 5.0:
            logger.warning(
                "Stage 12: Experiment completed in %.2fs — benchmark may be trivially easy. "
                "Consider increasing task difficulty.",
                result.elapsed_sec,
            )

        run_payload: dict[str, Any] = {
            "run_id": "run-1",
            "task_id": "sandbox-main",
            "status": run_status,
            "metrics": effective_metrics,
            "elapsed_sec": result.elapsed_sec,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "timed_out": result.timed_out,
            "completed_at": _utcnow_iso(),
        }
        if structured_results is not None:
            run_payload["structured_results"] = structured_results
        # Auto-generate results.json from parsed metrics if sandbox didn't produce one
        if structured_results is None and effective_metrics:
            auto_results = {"source": "stdout_parsed", "metrics": effective_metrics}
            (runs_dir / "results.json").write_text(
                json.dumps(auto_results, indent=2), encoding="utf-8"
            )
            logger.info("Stage 12: Auto-generated results.json from stdout metrics (%d keys)", len(effective_metrics))
        (runs_dir / "run-1.json").write_text(
            json.dumps(run_payload, indent=2), encoding="utf-8"
        )

        # R11-6: Time budget adequacy check
        if result.timed_out or (result.elapsed_sec and result.elapsed_sec > config.experiment.time_budget_sec * 0.9):
            # Parse stdout to estimate how many conditions/seeds completed
            _stdout = result.stdout or ""
            _completed_conditions = set()
            _completed_seeds = 0
            for _line in _stdout.splitlines():
                if "condition=" in _line and "seed=" in _line:
                    _completed_seeds += 1
                    _cond_match = re.match(r".*condition=(\S+)", _line)
                    if _cond_match:
                        _completed_conditions.add(_cond_match.group(1))
            _time_budget_warning = {
                "timed_out": result.timed_out,
                "elapsed_sec": result.elapsed_sec,
                "budget_sec": config.experiment.time_budget_sec,
                "conditions_completed": sorted(_completed_conditions),
                "total_seed_runs": _completed_seeds,
                "warning": (
                    f"Experiment used {result.elapsed_sec:.0f}s of "
                    f"{config.experiment.time_budget_sec}s budget. "
                    f"Only {len(_completed_conditions)} conditions completed "
                    f"({_completed_seeds} seed-runs). Consider increasing "
                    f"time_budget_sec for more complete results."
                ),
            }
            logger.warning(
                "Stage 12: %s", _time_budget_warning["warning"]
            )
            (stage_dir / "time_budget_warning.json").write_text(
                json.dumps(_time_budget_warning, indent=2), encoding="utf-8"
            )

        # FIX-8: Validate seed count from structured results
        if structured_results and isinstance(structured_results, dict):
            _sr_conditions = structured_results.get("conditions", structured_results.get("per_condition", {}))
            if isinstance(_sr_conditions, dict):
                for _cname, _cdata in _sr_conditions.items():
                    if isinstance(_cdata, dict):
                        _seeds_run = _cdata.get("seeds_run", _cdata.get("n_seeds", 0))
                        if isinstance(_seeds_run, (int, float)) and 0 < _seeds_run < 3:
                            logger.warning(
                                "Stage 12: Condition '%s' ran only %d seed(s) — "
                                "minimum 3 required for statistical validity",
                                _cname, int(_seeds_run),
                            )

    elif mode == "simulated":
        schedule = _safe_json_loads(schedule_text, {})
        tasks = schedule.get("tasks", []) if isinstance(schedule, dict) else []
        if not isinstance(tasks, list):
            tasks = []
        for idx, task in enumerate(tasks or [{"id": "task-1", "name": "simulated"}]):
            task_id = (
                str(task.get("id", f"task-{idx + 1}"))
                if isinstance(task, dict)
                else f"task-{idx + 1}"
            )
            payload = {
                "run_id": f"run-{idx + 1}",
                "task_id": task_id,
                "status": "simulated",
                "key_metrics": {
                    config.experiment.metric_key: round(0.3 + idx * 0.03, 4),
                    "secondary_metric": round(0.6 - idx * 0.04, 4),
                },
                "notes": "Simulated run result",
                "completed_at": _utcnow_iso(),
            }
            run_id = str(payload["run_id"])
            (runs_dir / f"{_safe_filename(run_id)}.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
    else:
        runner = ExperimentRunner(config.experiment, runs_dir / "workspace")
        history = runner.run_loop(code_text, run_id=f"exp-{run_dir.name}", llm=llm)
        runner.save_history(stage_dir / "experiment_history.json")
        for item in history.results:
            payload = {
                "run_id": f"run-{item.iteration}",
                "task_id": item.run_id,
                "status": "completed" if item.error is None else "failed",
                "metrics": item.metrics,
                "primary_metric": item.primary_metric,
                "improved": item.improved,
                "kept": item.kept,
                "elapsed_sec": item.elapsed_sec,
                "error": item.error,
                "completed_at": _utcnow_iso(),
            }
            run_id = str(payload["run_id"])
            (runs_dir / f"{_safe_filename(run_id)}.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
    # ---- Hard guard: block pipeline when experiment produced no real data ----
    # Issue #165 / fabrication-guard: An experiment that completes in seconds
    # with zero metrics (or only noise) must NOT proceed to paper writing.
    # The old code always returned DONE, which let fabricated papers through.
    _has_real_metrics = False
    if mode in ("sandbox", "docker"):
        # Check that we have at least one non-trivial float metric
        _real_metric_count = sum(
            1 for k, v in (effective_metrics or {}).items()
            if isinstance(v, (int, float)) and not math.isnan(v) and not math.isinf(v)
        )
        _has_real_metrics = _real_metric_count > 0
        if not _has_real_metrics and run_status == "failed":
            logger.error(
                "Stage 12: Experiment FAILED and produced zero real metrics. "
                "Refusing to mark as DONE to prevent fabricated results downstream."
            )
            return StageResult(
                stage=Stage.EXPERIMENT_RUN,
                status=StageStatus.FAILED,
                artifacts=("runs/",),
                evidence_refs=("stage-12/runs/",),
                error=(
                    f"Experiment failed with zero real metrics "
                    f"(status={run_status}, elapsed={result.elapsed_sec:.1f}s). "
                    f"Pipeline must not proceed to paper writing without experiment data."
                ),
            )
        if not _has_real_metrics and _stdout_has_failure:
            logger.error(
                "Stage 12: Experiment crashed (failure signals in stdout) with zero "
                "real metrics. Refusing to mark as DONE."
            )
            return StageResult(
                stage=Stage.EXPERIMENT_RUN,
                status=StageStatus.FAILED,
                artifacts=("runs/",),
                evidence_refs=("stage-12/runs/",),
                error=(
                    f"Experiment crashed with failure signals in stdout and zero "
                    f"real metrics (elapsed={result.elapsed_sec:.1f}s). "
                    f"Pipeline must not proceed without experiment data."
                ),
            )
        # Anomaly detection: suspiciously fast completion with empty metrics
        if (
            run_status == "completed"
            and not _has_real_metrics
            and result.elapsed_sec is not None
            and result.elapsed_sec < 30.0
        ):
            logger.error(
                "Stage 12: Experiment 'completed' in %.1fs with zero real metrics "
                "(time_budget=%ds). This is almost certainly a crash that was "
                "misclassified. Refusing to mark as DONE.",
                result.elapsed_sec,
                config.experiment.time_budget_sec,
            )
            return StageResult(
                stage=Stage.EXPERIMENT_RUN,
                status=StageStatus.FAILED,
                artifacts=("runs/",),
                evidence_refs=("stage-12/runs/",),
                error=(
                    f"Experiment 'completed' in {result.elapsed_sec:.1f}s with zero "
                    f"real metrics (budget was {config.experiment.time_budget_sec}s). "
                    f"Likely a misclassified crash. Pipeline must not proceed "
                    f"without experiment data."
                ),
            )
    return StageResult(
        stage=Stage.EXPERIMENT_RUN,
        status=StageStatus.DONE,
        artifacts=("runs/",),
        evidence_refs=("stage-12/runs/",),
    )


_MAX_CARD_EXCERPT_CHARS = 3000


def _normalize_ws(text: str) -> str:
    """Collapse runs of whitespace so a quote that wraps across lines in the
    source still matches."""
    return " ".join(text.split())


def _load_evidence_sources(run_dir: Path) -> list[dict[str, str]]:
    """Read stage-06 cards (and their cached full text via source_path) as
    candidate evidence sources for historic (textual-evidence) claim
    evaluation."""
    cards_dir_str = _read_prior_artifact(run_dir, "cards/")
    sources: list[dict[str, str]] = []
    if not cards_dir_str:
        return sources
    cards_dir = Path(cards_dir_str)
    for card_path in sorted(cards_dir.glob("*.md")):
        try:
            card_text = card_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        excerpt = card_text
        m = re.search(r"## Source_Path\n(.+)", card_text)
        if m:
            source_path = m.group(1).strip()
            if source_path:
                # source_path is read back from a card file, so confine it to
                # the shared artifacts directory rather than trusting it.
                artifacts_root = run_dir.parent.resolve()
                full_path = (run_dir.parent / source_path).resolve()
                if full_path.is_relative_to(artifacts_root):
                    try:
                        full_text = full_path.read_text(encoding="utf-8")
                        excerpt = full_text[:_MAX_CARD_EXCERPT_CHARS]
                    except (OSError, UnicodeDecodeError):
                        pass
                else:
                    logger.warning(
                        "Stage 12: ignoring card source_path outside the "
                        "artifacts directory: %s", source_path,
                    )
        sources.append({"cite_key": card_path.stem, "text": excerpt[:_MAX_CARD_EXCERPT_CHARS]})
    return sources


def _read_exp_plan_claims(run_dir: Path) -> list[dict[str, Any]]:
    exp_plan_text = _read_prior_artifact(run_dir, "exp_plan.yaml") or ""
    import yaml as _yaml_ec
    try:
        exp_plan = _yaml_ec.safe_load(exp_plan_text) or {}
    except _yaml_ec.YAMLError:
        exp_plan = {}
    claims = exp_plan.get("claims") if isinstance(exp_plan, dict) else None
    return claims if isinstance(claims, list) else []


def _execute_nonexperimental_evidence_collection(
    stage_dir: Path,
    run_dir: Path,
    config: RCConfig,
    mode: str,
    *,
    llm: LLMClient | None = None,
) -> StageResult:
    """Stage 12 for non-computational domains: gather the evidence for each
    claim in exp_plan.yaml, instead of running code.

    ``mode="historic"`` gathers quotes/citations from cached sources (stage
    6 cards); ``mode="derived"`` produces a mathematical/dialectical
    derivation instead — there is no external source to quote, so
    verification instead checks that each derivation step's dependencies
    resolve to a declared premise or an earlier step (no dangling/forward
    references), which is the structural analogue of "the quote actually
    appears in the source" for a proof.

    Writes ``runs/evidence_summary.json`` — the raw evidence bundle stage 14
    (RESULT_ANALYSIS) reads to produce claim verdicts and analysis.md.
    """
    claims = _read_exp_plan_claims(run_dir)
    runs_dir = stage_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    if mode == "derived":
        derivation_items = _collect_derivation_items(claims, llm=llm)

        # Content-schema check on the OUTPUT side (see claim_schema.py):
        # a plan can pass stage 9's input-side check and still produce a
        # hollow derivation, e.g. an ablation that's declared, targets a
        # real proposed claim, and is reported as "survives removal" only
        # because no derivation step ever depended on it in the first
        # place. check_coverage() can't see this — it only looks at
        # exp_plan.yaml's claims, not at what stage 12 actually derived.
        claim_set = ClaimSet.from_raw_list(claims)
        decision = claim_set.assess_derivation(derivation_items)
        for issue in decision.issues:
            logger.warning("Stage 12 (derived) content check: %s", issue)

        (runs_dir / "evidence_summary.json").write_text(
            json.dumps({
                "evidence_method": "derived",
                "claims": claims,
                "derivation_items": derivation_items,
                "content_warnings": [str(i) for i in decision.issues],
                "generated": _utcnow_iso(),
            }, indent=2),
            encoding="utf-8",
        )
        logger.info(
            "Stage 12 (derived): produced %d verified derivation step(s) across %d claims",
            len(derivation_items), len(claims),
        )

        if decision.action == "fail":
            logger.warning(
                "Stage 12 (derived): severe content loss (%s) — attempting "
                "repair before failing the stage", decision.reason,
            )
            _refine_cfg = config.experiment.derivation_refine
            if _refine_cfg.enabled and llm is not None:
                _max_cycles = min(_refine_cfg.max_cycles, MAX_DERIVATION_REFINE_CYCLES)
                derivation_items, _iterations = _repair_vacuous_derivation(
                    claims, derivation_items, llm=llm, max_cycles=_max_cycles,
                )
                decision = claim_set.assess_derivation(derivation_items)
                (runs_dir / "evidence_summary.json").write_text(
                    json.dumps({
                        "evidence_method": "derived",
                        "claims": claims,
                        "derivation_items": derivation_items,
                        "content_warnings": [str(i) for i in decision.issues],
                        "generated": _utcnow_iso(),
                    }, indent=2),
                    encoding="utf-8",
                )
                logger.info(
                    "Stage 12 (derived): repair ran %d cycle(s), decision now %s",
                    len(_iterations), decision.action,
                )
            if decision.action == "fail":
                logger.error(
                    "Stage 12 (derived): severe content loss persists after "
                    "repair — %s", decision.reason,
                )
                return StageResult(
                    stage=Stage.EXPERIMENT_RUN,
                    status=StageStatus.FAILED,
                    artifacts=("runs/",),
                    error=decision.reason,
                    evidence_refs=("stage-12/runs/evidence_summary.json",),
                )

        return StageResult(
            stage=Stage.EXPERIMENT_RUN,
            status=StageStatus.DONE,
            artifacts=("runs/",),
            evidence_refs=("stage-12/runs/evidence_summary.json",),
        )

    # mode == "historic"
    sources = _load_evidence_sources(run_dir)
    evidence_items: list[dict[str, Any]] = []
    content_warnings: list[str] = []
    gathering_failed = False
    _failure_error = (
        "evidence-gathering LLM call never returned a valid evidence_items "
        "list after retries"
    )
    # Say why nothing was gathered instead of writing an unlabeled empty
    # result that reads as "the sources support nothing".
    if not claims:
        content_warnings.append(
            "exp_plan.yaml declares no claims, so there was nothing to "
            "gather evidence for."
        )
    elif llm is None:
        content_warnings.append(
            "no LLM client was available, so no evidence was gathered — "
            "this is NOT a finding that the sources support nothing."
        )
    elif not sources:
        gathering_failed = True
        _failure_error = (
            "no cached sources (stage-06 cards) were available to gather "
            "evidence from"
        )
        content_warnings.append(
            f"{_failure_error}; the claims could not be evaluated."
        )
    if llm is not None and claims and sources:
        # Every collected source goes in, not just the first N: this used to
        # be sources[:20], an alphabetical-by-cite_key (case-sensitive, so
        # capitalized keys sorted first for reasons unrelated to relevance)
        # prefix that silently excluded whatever didn't fit — a relevant
        # source could never reach the LLM simply because its name sorts
        # past position 20. Each card is already capped at
        # _MAX_CARD_EXCERPT_CHARS, so there's no hard size ceiling here to
        # preserve.
        _sources_block = "\n\n".join(
            f"[{s['cite_key']}]\n{s['text']}" for s in sources
        )
        _valid_keys = {s["cite_key"] for s in sources}
        _source_text = {s["cite_key"]: _normalize_ws(s["text"]) for s in sources}
        # One LLM call PER CLAIM, not one combined call across every claim.
        # A single call asked to find evidence for a dozen claims against
        # dozens of sources needs a correspondingly large completion, and
        # can exhaust its max_tokens budget partway through while still
        # closing its JSON cleanly enough to parse — silently discarding
        # every claim after whichever one it happened to reach the limit
        # on, indistinguishable from "the sources genuinely support
        # nothing for them" (seen live: 13 items covering 6 of 12 claims, the
        # other 6 stuck at zero, with the analysis itself later inferring a
        # gathering failure from the pattern rather than the code ever
        # having detected it). Splitting by claim keeps each call's
        # required output small — one claim's worth of items instead of a
        # dozen claims' — and isolates a genuine per-claim failure from
        # every other claim's result instead of one bad call silently
        # zeroing out the whole batch.
        _failed_claim_ids: list[str] = []
        for claim in claims:
            _claim_id = str(claim.get("id", "?"))
            _prompt = (
                "Find evidence in the sources below that bears on this "
                "single claim (for it, against it, or neutral). Output "
                'ONLY valid JSON: {"evidence_items": [{"id": str, '
                '"cite_key": str (must match a source below), "quote": '
                "str (a real excerpt from that source's text — do NOT "
                'invent text not present in the source), "stance": '
                '"for"|"against"|"neutral"}]}. An empty list is a valid, '
                "honest answer if no source bears on this claim.\n\n"
                f"Claim {_claim_id}: {claim.get('text', '')}\n\n"
                f"Sources:\n{_sources_block}"
            )
            # Two independent layers of retry, mirroring the derived-mode
            # pattern (_collect_derivation_items + _repair_vacuous_derivation):
            # _chat_with_prompt's own retries=2 covers a raised exception
            # (subprocess/session failure); the loop below covers a call
            # that *succeeds* but returns something that doesn't parse
            # into the required {"evidence_items": [...]} shape at all, or
            # that the client itself flags as cut off by the token limit
            # (resp.truncated / finish_reason == "length") — both treated
            # as a failed attempt rather than accepted at face value. A
            # well-formed, untruncated response reporting zero matches is
            # still accepted as a legitimate null result (see
            # content_warnings below) rather than retried into fabricating
            # evidence just to clear a quota.
            parsed: Any = None
            _valid_shape = False
            for _attempt in range(2):
                try:
                    resp = _chat_with_prompt(
                        llm, "You output ONLY valid JSON. Nothing else.", _prompt,
                        json_mode=True, max_tokens=4096, retries=2,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.error(
                        "Stage 12 (historic): evidence-gathering LLM call "
                        "failed for claim %s (attempt %d/2): %s",
                        _claim_id, _attempt + 1, exc,
                    )
                    continue
                if getattr(resp, "truncated", False) or resp.finish_reason == "length":
                    logger.warning(
                        "Stage 12 (historic): evidence-gathering response "
                        "for claim %s was truncated by the token limit "
                        "(attempt %d/2) — treating as a failed attempt, "
                        "not a null finding.", _claim_id, _attempt + 1,
                    )
                    continue
                parsed = _safe_json_loads(resp.content, None)
                if isinstance(parsed, dict) and isinstance(parsed.get("evidence_items"), list):
                    _valid_shape = True
                    break
                logger.warning(
                    "Stage 12 (historic): evidence-gathering response for "
                    "claim %s did not contain a valid evidence_items list "
                    "(attempt %d/2): %r",
                    _claim_id, _attempt + 1, (resp.content[:300] if resp else resp),
                )

            if not _valid_shape:
                _failed_claim_ids.append(_claim_id)
                continue

            _claim_had_item = False
            for item in parsed["evidence_items"]:
                if not isinstance(item, dict):
                    continue
                cite_key = str(item.get("cite_key", ""))
                quote = str(item.get("quote", "")).strip()
                # Anti-fabrication: only keep evidence whose WHOLE quote
                # appears in the cited source's text (whitespace-normalized).
                # Checking only a prefix would let invented text trail a
                # genuine opening phrase, and downstream VerifiedRegistry
                # trusts every kept quote in full.
                if cite_key not in _valid_keys or not quote:
                    continue
                if _normalize_ws(quote) not in _source_text.get(cite_key, ""):
                    logger.warning(
                        "Stage 12 (historic): dropping unverifiable quote "
                        "attributed to %s (not found in source text)", cite_key,
                    )
                    continue
                item["claim_ids"] = [_claim_id]
                evidence_items.append(item)
                _claim_had_item = True
            if not _claim_had_item:
                content_warnings.append(
                    f"claim {_claim_id}: evidence-gathering returned a "
                    "well-formed but empty result — a genuine null "
                    "finding, not a parsing failure; treat with the same "
                    "scrutiny as any other reported result, not as "
                    "'gathering broke'."
                )

        if _failed_claim_ids:
            gathering_failed = True
            content_warnings.append(
                "evidence-gathering LLM call never returned a valid "
                "evidence_items list after retries for claim(s): "
                f"{', '.join(_failed_claim_ids)} — this means 'gathering "
                "failed' for those specific claims, NOT 'the sources "
                "support nothing for them'. Re-run Stage 12 instead of "
                "proceeding on it."
            )

    (runs_dir / "evidence_summary.json").write_text(
        json.dumps({
            "evidence_method": "historic",
            "claims": claims,
            "evidence_items": evidence_items,
            "sources_considered": [s["cite_key"] for s in sources],
            "content_warnings": content_warnings,
            "generated": _utcnow_iso(),
        }, indent=2),
        encoding="utf-8",
    )
    if gathering_failed:
        logger.error(
            "Stage 12 (historic): evidence-gathering failed after retries — "
            "failing the stage instead of proceeding on an unlabeled empty result"
        )
        return StageResult(
            stage=Stage.EXPERIMENT_RUN,
            status=StageStatus.FAILED,
            artifacts=("runs/",),
            error=_failure_error,
            evidence_refs=("stage-12/runs/evidence_summary.json",),
        )
    logger.info(
        "Stage 12 (historic): gathered %d verified evidence items across %d claims",
        len(evidence_items), len(claims),
    )
    return StageResult(
        stage=Stage.EXPERIMENT_RUN,
        status=StageStatus.DONE,
        artifacts=("runs/",),
        evidence_refs=("stage-12/runs/evidence_summary.json",),
    )


def _collect_derivation_items(
    claims: list[dict[str, Any]],
    *,
    llm: LLMClient | None,
    guidance: str = "",
) -> list[dict[str, Any]]:
    """Produce a verified derivation (mathematical/dialectical step chain)
    for each claim. Each step must declare its dependencies as either a
    claim premise (``"premise:<claim_id>"``) or an earlier step's id — a
    step referencing an undeclared premise or a step not yet emitted is
    dropped as unverifiable, the structural analogue of a fabricated quote.

    A `baseline`/`ablation` claim's ``targets`` (set by stage 9 when the
    Hypotheses input stated several independent hypotheses, each with its
    own baseline/ablations — see ``_TARGETS_FIELD_INSTRUCTIONS`` in
    ``_experiment_design.py``) is a list of the `proposed` claim id(s) it
    is the baseline/ablation FOR, surfaced to the model so it derives each
    `proposed` claim only from the premises that actually target it,
    never mixing premises across unrelated hypotheses.

    ``guidance``, when supplied, is appended to the prompt as-is — used by
    stage 13's ``_repair_vacuous_derivation`` to ask for a revised full
    derivation that actually uses specific premises a prior attempt left
    vacuous, rather than regenerating from a blank slate each cycle.
    """
    if llm is None or not claims:
        return []

    _claims_block = "\n".join(
        f"- {c.get('id', '?')} ({c.get('type')}"
        + (f", targets={c['targets']}" if c.get("type") != "proposed" and c.get("targets") else "")
        + f"): {c.get('text', '')}"
        for c in claims
    )
    _prompt = (
        "For each `proposed` claim below, derive it step by step using "
        "only the `baseline`/`ablation` claims whose `targets` include "
        "that `proposed` claim's `id` — do not mix in premises that "
        "target a different `proposed` claim when multiple independent "
        "hypotheses are present. Check whether the derivation survives "
        "each of its own targeting `ablation` claims' weakened premises.\n\n"
        "Output ONLY valid JSON: {\"derivation_items\": [{\"id\": str, "
        "\"claim_ids\": [str, ...] (the id of the `proposed` claim this "
        "step's chain is FOR — include it on EVERY step of that chain, "
        "not only the first step, and never put a baseline/ablation "
        "claim's own id here instead — that belongs in depends_on, not "
        "claim_ids), \"statement\": str (the proposition "
        "this step establishes), \"justification\": str (why it follows), "
        "\"depends_on\": [str, ...] (each entry is either "
        "\"premise:<claim_id>\" naming a baseline/ablation claim that "
        "targets THIS proposed claim, or the `id` of an earlier "
        "derivation_item in THIS list — list dependencies in the order "
        "they're needed, earliest steps first)}]}\n\n"
        f"Claims:\n{_claims_block}"
        + (f"\n\n{guidance}" if guidance else "")
    )
    resp = _chat_with_prompt(
        llm, "You output ONLY valid JSON. Nothing else.", _prompt,
        json_mode=True, max_tokens=8192,
    )
    parsed = _safe_json_loads(resp.content, {})
    raw_items = parsed.get("derivation_items") if isinstance(parsed, dict) else None
    if not isinstance(raw_items, list):
        return []

    _claim_ids = {str(c.get("id", "")) for c in claims}
    verified: list[dict[str, Any]] = []
    _seen_ids: set[str] = set()
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("id", "")).strip()
        depends_on = item.get("depends_on") or []
        if not item_id or not isinstance(depends_on, list):
            continue
        _ok = True
        for dep in depends_on:
            dep = str(dep)
            if dep.startswith("premise:"):
                if dep[len("premise:"):] not in _claim_ids:
                    _ok = False
                    break
            elif dep not in _seen_ids:
                # Forward/dangling reference — the structural analogue of a
                # fabricated quote not found in its cited source.
                _ok = False
                break
        if not _ok:
            logger.warning(
                "Stage 12 (derived): dropping derivation step %s — "
                "unresolved or forward-referenced dependency", item_id,
            )
            continue
        verified.append(item)
        _seen_ids.add(item_id)
    return verified


def _repair_vacuous_derivation(
    claims: list[dict[str, Any]],
    derivation_items: list[dict[str, Any]],
    *,
    llm: LLMClient | None,
    max_cycles: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The derived-mode analogue of ``experiment_repair.py``'s diagnose-
    fix-rerun loop, for papers with no code to run: re-derive up to
    *max_cycles* times, each attempt targeting only the `baseline`/
    `ablation` claims ``claim_schema.vacuous_premise_ids`` still finds
    vacuous (declared but never actually depended on by any derivation
    step — see that function and ``assess_derivation``).

    Called from two places: stage 12 itself, before hard-failing on
    ``assess_derivation``'s severe ("fail") threshold (a plan that's
    vacuous badly enough to distrust outright shouldn't need a second,
    manual pipeline invocation just to get the same repair stage 13
    would otherwise apply for a milder, warn-level case); and stage 13
    (``_execute_iterative_refine``), for whatever's still vacuous below
    that threshold.

    Each cycle's prompt names the specific ids still vacuous, so the
    guidance changes cycle to cycle even when reusing the same LLM
    session — a fixed, unchanging prompt re-sent to an already-resumed
    session risks the model just returning its own prior answer verbatim
    (an identical prompt against the same resumed session has been seen to
    produce a byte-for-byte identical response).

    Returns ``(final_derivation_items, iteration_log)``. Adopts each
    cycle's output unconditionally rather than only on improvement —
    a revised full derivation is never less informative than the one
    that produced it, since ``assess_derivation`` re-flags whatever's
    still vacuous either way, and discarding a same-or-worse attempt
    would just re-ask the identical question next cycle.
    """
    if llm is None or not claims:
        return derivation_items, []

    claim_set = ClaimSet.from_raw_list(claims)
    vacuous = vacuous_premise_ids(claim_set, derivation_items)
    iterations: list[dict[str, Any]] = []
    cycle = 0
    while vacuous and cycle < max_cycles:
        cycle += 1
        guidance = (
            "REVISION REQUIRED: a prior attempt at this derivation "
            "declared the following baseline/ablation premises but no "
            f"step ever actually depended on them: {sorted(vacuous)}. "
            "Output a REVISED, COMPLETE derivation (not a diff): for each "
            "proposed claim one of these premises targets, add or rewrite "
            "a step that is genuinely part of the chain reaching that "
            "claim's final conclusion (not an isolated side-note nothing "
            "else depends on) whose \"depends_on\" includes "
            "\"premise:<that id>\"."
        )
        new_items = _collect_derivation_items(claims, llm=llm, guidance=guidance)
        if not new_items:
            iterations.append({
                "cycle": cycle,
                "vacuous_before": sorted(vacuous),
                "vacuous_after": sorted(vacuous),
                "note": "repair call produced no usable derivation items",
            })
            break
        new_vacuous = vacuous_premise_ids(claim_set, new_items)
        iterations.append({
            "cycle": cycle,
            "vacuous_before": sorted(vacuous),
            "vacuous_after": sorted(new_vacuous),
        })
        derivation_items = new_items
        vacuous = new_vacuous
    return derivation_items, iterations


def _execute_iterative_refine(
    stage_dir: Path,
    run_dir: Path,
    config: RCConfig,
    adapters: AdapterBundle,
    *,
    llm: LLMClient | None = None,
    prompts: PromptManager | None = None,
) -> StageResult:
    from researchclaw.experiment.factory import create_sandbox

    def _to_float(value: Any) -> float | None:
        try:
            if value is None:
                return None
            f = float(value)
            # BUG-EX-01: NaN/Inf block all future improvement detection
            if math.isnan(f) or math.isinf(f):
                return None
            return f
        except (TypeError, ValueError):
            return None

    # Non-computational domains (theory, history): there is no code to
    # refine. If a claim's evidence/derivation was inconclusive, a fuller
    # loop would pull additional sources or attempt another derivation
    # path — for now, converge immediately on whatever evidence_summary.json
    # Stage 12 produced.
    from researchclaw.pipeline._domain import resolve_evidence_method
    _evidence_method_13 = resolve_evidence_method(config, run_dir)
    if _evidence_method_13 in ("derived", "historic"):
        import shutil as _shutil_te

        final_dir = stage_dir / "experiment_final"
        final_dir.mkdir(exist_ok=True)
        runs_artifact = _read_prior_artifact(run_dir, "runs/")
        if runs_artifact and Path(runs_artifact).is_dir():
            for _item in Path(runs_artifact).iterdir():
                if _item.is_file():
                    _shutil_te.copy2(_item, final_dir / _item.name)

        iterations: list[dict[str, Any]] = []
        skipped = True
        skip_reason = (
            f"No code to refine — evidence_method: {_evidence_method_13}. "
            "Converged on the evidence gathered in Stage 12."
        )

        # Derived mode only: historic mode's evidence_items carry no
        # premise-dependency graph for vacuous_premise_ids to apply to.
        # Stage 12's assess_derivation() may have flagged baseline/
        # ablation claims that were declared but never actually used by
        # any derivation step; there's no code to re-run, so the
        # analogous repair is re-deriving, targeting only what's still
        # vacuous — see _repair_vacuous_derivation.
        _evidence_path = final_dir / "evidence_summary.json"
        _refine_cfg = config.experiment.derivation_refine
        if (
            _evidence_method_13 == "derived"
            and _refine_cfg.enabled
            and llm is not None
            and _evidence_path.is_file()
        ):
            try:
                _evidence_data = json.loads(_evidence_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                _evidence_data = {}
            _claims = (
                _evidence_data.get("claims")
                if isinstance(_evidence_data.get("claims"), list) else []
            )
            _derivation_items = (
                _evidence_data.get("derivation_items")
                if isinstance(_evidence_data.get("derivation_items"), list) else []
            )
            _claim_set = ClaimSet.from_raw_list(_claims)
            _initial_vacuous = vacuous_premise_ids(_claim_set, _derivation_items)
            if _initial_vacuous:
                _max_cycles = min(_refine_cfg.max_cycles, MAX_DERIVATION_REFINE_CYCLES)
                logger.info(
                    "Stage 13 (derived): %d vacuous premise(s) found — "
                    "starting repair loop (max %d cycle(s)): %s",
                    len(_initial_vacuous), _max_cycles, sorted(_initial_vacuous),
                )
                _derivation_items, iterations = _repair_vacuous_derivation(
                    _claims, _derivation_items, llm=llm, max_cycles=_max_cycles,
                )
                _remaining_vacuous = vacuous_premise_ids(_claim_set, _derivation_items)
                _final_decision = _claim_set.assess_derivation(_derivation_items)
                _evidence_data["derivation_items"] = _derivation_items
                _evidence_data["content_warnings"] = [str(i) for i in _final_decision.issues]
                _evidence_path.write_text(
                    json.dumps(_evidence_data, indent=2), encoding="utf-8",
                )
                skipped = False
                skip_reason = (
                    f"Ran {len(iterations)} derivation-repair cycle(s) targeting "
                    f"initially-vacuous premises {sorted(_initial_vacuous)}; "
                    + (
                        "all are now genuinely used by the derivation."
                        if not _remaining_vacuous
                        else f"still vacuous after {_max_cycles} cycle(s): "
                        f"{sorted(_remaining_vacuous)}."
                    )
                )
                logger.info("Stage 13 (derived): %s", skip_reason)

        (stage_dir / "refinement_log.json").write_text(
            json.dumps({
                "generated": _utcnow_iso(),
                "evidence_method": _evidence_method_13,
                "skipped": skipped,
                "skip_reason": skip_reason,
                "iterations": iterations,
            }, indent=2),
            encoding="utf-8",
        )
        return StageResult(
            stage=Stage.ITERATIVE_REFINE,
            status=StageStatus.DONE,
            artifacts=("refinement_log.json", "experiment_final/"),
            evidence_refs=("stage-13/refinement_log.json",),
        )

    # Agent-based modes (collider_agent, biology_agent, stat_agent): no Python
    # refinement loop — the agent handled the full pipeline atomically in
    # Stage 12 and wrote a canonical results.json.  "Refining" python
    # source files that were never executed is wasted work; the only
    # meaningful refinement option is re-invoking the agent (which the
    # repair loop in pipeline/runner.py handles separately).  Create
    # placeholder artifacts and exit so downstream stages see a non-empty
    # experiment_final/.
    if config.experiment.mode in ("collider_agent", "biology_agent", "stat_agent"):
        agent_label = config.experiment.mode
        agent_pretty = {
            "collider_agent": "ColliderAgent",
            "biology_agent": "Biology-Agent",
            "stat_agent": "stat_research_agent",
        }.get(agent_label, agent_label)
        logger.info(
            "Stage 13: Skipping iterative refinement in %s mode "
            "(%s pipeline completed in Stage 12)",
            agent_label, agent_pretty,
        )
        import shutil as _shutil

        final_dir = stage_dir / "experiment_final"
        final_dir.mkdir(exist_ok=True)

        # Copy Stage 12 run artifacts into experiment_final/ for downstream stages
        runs_artifact = _read_prior_artifact(run_dir, "runs/")
        if runs_artifact and Path(runs_artifact).is_dir():
            for _item in Path(runs_artifact).iterdir():
                _dst = final_dir / _item.name
                if _item.is_file():
                    _shutil.copy2(_item, _dst)
        else:
            (final_dir / f"{agent_label}_results.md").write_text(
                f"# {agent_pretty} Results\n\nExperiment executed via {agent_pretty} in Stage 12.\n",
                encoding="utf-8",
            )

        log: dict[str, Any] = {
            "generated": _utcnow_iso(),
            "mode": agent_label,
            "skipped": True,
            "skip_reason": (
                f"Iterative refinement not applicable in {agent_label} mode — "
                f"{agent_pretty} ran the full pipeline in Stage 12"
            ),
            "metric_key": config.experiment.metric_key,
        }
        (stage_dir / "refinement_log.json").write_text(
            json.dumps(log, indent=2), encoding="utf-8"
        )
        return StageResult(
            stage=Stage.ITERATIVE_REFINE,
            status=StageStatus.DONE,
            artifacts=("refinement_log.json", "experiment_final/"),
            evidence_refs=("stage-13/refinement_log.json",),
        )

    # R10-Fix3: Skip iterative refinement in simulated mode (no real execution)
    if config.experiment.mode == "simulated":
        logger.info(
            "Stage 13: Skipping iterative refinement in simulated mode "
            "(no real code execution available)"
        )
        import shutil

        final_dir = stage_dir / "experiment_final"
        # Copy latest experiment code as final (directory or single file)
        copied = False
        for stage_num in (12, 10):
            src_dir = run_dir / f"stage-{stage_num:02d}" / "experiment"
            if src_dir.is_dir():
                if final_dir.exists():
                    shutil.rmtree(final_dir)
                shutil.copytree(src_dir, final_dir)
                copied = True
                break
            # Also check for single experiment.py
            src_file = run_dir / f"stage-{stage_num:02d}" / "experiment.py"
            if src_file.is_file():
                (stage_dir / "experiment_final.py").write_text(
                    src_file.read_text(encoding="utf-8"), encoding="utf-8"
                )
                copied = True
                break

        log: dict[str, Any] = {
            "generated": _utcnow_iso(),
            "mode": "simulated",
            "skipped": True,
            "skip_reason": "Iterative refinement not meaningful in simulated mode",
            "metric_key": config.experiment.metric_key,
        }
        (stage_dir / "refinement_log.json").write_text(
            json.dumps(log, indent=2), encoding="utf-8"
        )
        return StageResult(
            stage=Stage.ITERATIVE_REFINE,
            status=StageStatus.DONE,
            artifacts=("refinement_log.json",),
            evidence_refs=(),
        )

    metric_key = config.experiment.metric_key
    metric_direction = config.experiment.metric_direction

    # P9: Detect metric direction mismatch between config and experiment code.
    # The code-gen stage instructs experiments to print a line like:
    #   METRIC_DEF: primary_metric | direction=higher | desc=...
    # Log a warning if mismatch is detected, but trust the config value
    # (BUG-06 fix: no longer auto-override, since Stage 9 and 12 now
    # explicitly enforce config.metric_direction in prompts).
    _runs_dir_detect = _read_prior_artifact(run_dir, "runs/")
    if _runs_dir_detect and Path(_runs_dir_detect).is_dir():
        import re as _re_detect

        for _rf in sorted(Path(_runs_dir_detect).glob("*.json"))[:5]:
            try:
                _rp = _safe_json_loads(_rf.read_text(encoding="utf-8"), {})
                _stdout = _rp.get("stdout", "") if isinstance(_rp, dict) else ""
                _match = _re_detect.search(
                    r"METRIC_DEF:.*direction\s*=\s*(higher|lower)", _stdout
                )
                if _match:
                    _detected = _match.group(1)
                    _detected_dir = "maximize" if _detected == "higher" else "minimize"
                    if _detected_dir != metric_direction:
                        logger.warning(
                            "P9: Metric direction mismatch — config says '%s' but "
                            "experiment code declares 'direction=%s'. "
                            "Keeping config value '%s'. Code will be "
                            "corrected in next refinement cycle.",
                            metric_direction,
                            _detected,
                            metric_direction,
                        )
                    break
            except OSError:
                pass

    maximize = metric_direction == "maximize"

    def _is_better(candidate: float | None, current: float | None) -> bool:
        if candidate is None:
            return False
        if current is None:
            return True
        return candidate > current if maximize else candidate < current

    def _find_metric(metrics: dict[str, object], key: str) -> float | None:
        """R13-4: Find metric value with fuzzy key matching.

        Tries exact match first, then looks for aggregate keys that contain
        the metric name (e.g. 'primary_metric_mean' when key='primary_metric').
        """
        # Exact match
        val = _to_float(metrics.get(key))
        if val is not None:
            return val
        # Try aggregate/mean keys containing the metric name
        # Prefer keys ending with the metric name or containing '_mean'
        candidates: list[tuple[str, float]] = []
        for mk, mv in metrics.items():
            fv = _to_float(mv)
            if fv is None:
                continue
            if mk == key or mk.endswith(f"/{key}"):
                return fv  # Exact match via condition prefix
            if key in mk and ("mean" in mk or "avg" in mk):
                candidates.append((mk, fv))
            elif mk.endswith(f"_{key}") or mk.endswith(f"/{key}_mean"):
                candidates.append((mk, fv))
        if candidates:
            # Take the aggregate mean if available, otherwise first match
            for ck, cv in candidates:
                if "mean" in ck:
                    return cv
            return candidates[0][1]
        # Last resort: if there's an "overall" or root-level aggregate
        for mk, mv in metrics.items():
            fv = _to_float(mv)
            if fv is not None and key in mk and "/" not in mk and "seed" not in mk:
                return fv
        return None

    requested_iterations = int(getattr(config.experiment, "max_iterations", 10) or 10)
    max_iterations = max(1, min(requested_iterations, 10))

    # BUG-57: Wall-clock time cap for the entire refinement stage.
    # Default: 3× the per-iteration time budget (e.g., 2400s → 7200s = 2h).
    import time as _time_bug57
    _refine_start_time = _time_bug57.monotonic()
    _per_iter_budget = int(getattr(config.experiment, "time_budget_sec", 2400) or 2400)
    _max_refine_wall_sec = int(
        getattr(config.experiment, "max_refine_duration_sec", 0) or 0
    ) or int(_per_iter_budget * 1.5)

    # --- Collect baseline metrics from prior runs ---
    runs_dir_path: Path | None = None
    runs_dir_text = _read_prior_artifact(run_dir, "runs/")
    if runs_dir_text:
        runs_dir_path = Path(runs_dir_text)

    run_summaries: list[str] = []
    baseline_metric: float | None = None
    if runs_dir_path is not None:
        for run_file in sorted(runs_dir_path.glob("*.json"))[:40]:
            payload = _safe_json_loads(run_file.read_text(encoding="utf-8"), {})
            if not isinstance(payload, dict):
                continue
            # R5-5: Truncate stdout/stderr for context efficiency
            summary = dict(payload)
            if "stdout" in summary and isinstance(summary["stdout"], str):
                lines = summary["stdout"].splitlines()
                if len(lines) > 30:
                    summary["stdout"] = (
                        f"[...truncated {len(lines) - 30} lines...]\n"
                        + "\n".join(lines[-30:])
                    )
                if len(summary["stdout"]) > 2000:
                    summary["stdout"] = summary["stdout"][-2000:]
            if "stderr" in summary and isinstance(summary["stderr"], str):
                lines = summary["stderr"].splitlines()
                if len(lines) > 50:
                    summary["stderr"] = "\n".join(lines[-50:])
                if len(summary["stderr"]) > 2000:
                    summary["stderr"] = summary["stderr"][-2000:]
            run_summaries.append(json.dumps(summary, ensure_ascii=False))
            metrics = payload.get("metrics")
            if not isinstance(metrics, dict):
                metrics = (
                    payload.get("key_metrics")
                    if isinstance(payload.get("key_metrics"), dict)
                    else {}
                )
            metric_val = (
                _find_metric(metrics, metric_key)
                if isinstance(metrics, dict)
                else None
            )
            if metric_val is None:
                metric_val = _to_float(payload.get("primary_metric"))
            if _is_better(metric_val, baseline_metric):
                baseline_metric = metric_val

    # --- Read experiment project (multi-file or single-file) ---
    # BUG-58: When PIVOT rolls back to Stage 13, prefer the best refined code
    # from a previous cycle (stage-13_vX/experiment_final/) over the original
    # unrefined code (stage-12/experiment/ or stage-10/experiment/).
    # Enhanced: try ALL versioned directories (latest first) with fallback chain.
    exp_dir_text: str | None = None
    _prev_refine_dirs = sorted(
        run_dir.glob("stage-13_v*/experiment_final"),
        key=lambda p: p.parent.name,
        reverse=True,  # latest version first
    )
    # BUG-58 fix: Find the best version across ALL cycles (not just latest)
    _best_prev_metric: float | None = None
    _best_prev_dir: Path | None = None
    for _prd in _prev_refine_dirs:
        if not _prd.is_dir():
            continue
        _prd_log = _prd.parent / "refinement_log.json"
        if _prd_log.is_file():
            _prd_data = _safe_json_loads(
                _prd_log.read_text(encoding="utf-8"), {}
            )
            _prd_metric = _prd_data.get("best_metric") if isinstance(_prd_data, dict) else None
            if isinstance(_prd_metric, (int, float)) and _is_better(_prd_metric, _best_prev_metric):
                _best_prev_metric = _prd_metric
                _best_prev_dir = _prd
        elif _best_prev_dir is None:
            # No log but directory exists — use as fallback
            _best_prev_dir = _prd
    if _best_prev_dir is not None:
        exp_dir_text = str(_best_prev_dir)
        logger.info(
            "BUG-58: Recovered best refined code from PIVOT cycle: %s (metric=%s)",
            _best_prev_dir.parent.name,
            f"{_best_prev_metric:.4f}" if _best_prev_metric is not None else "N/A",
        )
    if not exp_dir_text:
        exp_dir_text = _read_prior_artifact(run_dir, "experiment/")
    best_files: dict[str, str] = {}
    if exp_dir_text and Path(exp_dir_text).is_dir():
        # BUG-EX-02: Load ALL text files (not just .py) — requirements.txt,
        # setup.py, config files are needed for Docker sandbox phases.
        for src_file in sorted(Path(exp_dir_text).iterdir()):
            if src_file.is_file() and src_file.suffix in (
                ".py", ".txt", ".yaml", ".yml", ".json", ".cfg", ".ini", ".sh",
            ):
                try:
                    best_files[src_file.name] = src_file.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    pass  # skip binary files
    if not best_files:
        # Backward compat: single experiment.py
        original_code = _read_prior_artifact(run_dir, "experiment.py") or ""
        if original_code:
            best_files = {"main.py": original_code}

    # --- Detect if prior experiment timed out ---
    prior_timed_out = False
    prior_time_budget = config.experiment.time_budget_sec
    if runs_dir_path is not None:
        for run_file in sorted(runs_dir_path.glob("*.json"))[:5]:
            try:
                payload = _safe_json_loads(run_file.read_text(encoding="utf-8"), {})
                if isinstance(payload, dict) and payload.get("timed_out"):
                    prior_timed_out = True
                    break
            except OSError:
                pass

    best_metric = baseline_metric
    best_version = "experiment/"
    # BUG-58: Recover best_metric from best previous PIVOT cycle
    if _best_prev_metric is not None and _is_better(_best_prev_metric, best_metric):
        best_metric = _best_prev_metric
        logger.info(
            "BUG-58: Recovered best_metric=%.4f from previous PIVOT",
            best_metric,
        )
    no_improve_streak = 0
    consecutive_no_metrics = 0

    log: dict[str, Any] = {
        "generated": _utcnow_iso(),
        "mode": config.experiment.mode,
        "metric_key": metric_key,
        "metric_direction": metric_direction,
        "max_iterations_requested": requested_iterations,
        "max_iterations_executed": max_iterations,
        "baseline_metric": baseline_metric,
        "project_files": list(best_files.keys()),
        "iterations": [],
        "converged": False,
        "stop_reason": "max_iterations_reached",
    }

    # --- Helper: write files to a directory ---
    def _write_project(target_dir: Path, project_files: dict[str, str]) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname, code in project_files.items():
            (target_dir / fname).write_text(code, encoding="utf-8")

    # --- Helper: format all files for LLM context ---
    def _files_to_context(project_files: dict[str, str]) -> str:
        parts = []
        for fname, code in sorted(project_files.items()):
            parts.append(f"```filename:{fname}\n{code}\n```")
        return "\n\n".join(parts)

    def _write_refinement_log() -> None:
        (stage_dir / "refinement_log.json").write_text(
            json.dumps(log, indent=2), encoding="utf-8"
        )

    def _pause_refinement(
        *,
        reason: str,
        stop_reason: str,
        iteration: int | None = None,
    ) -> StageResult:
        log.update(
            {
                "paused": True,
                "converged": False,
                "stop_reason": stop_reason,
                "pause_reason": reason,
                "best_metric": best_metric,
                "best_version": best_version,
                "iterations_completed": len(log["iterations"]),
            }
        )
        if iteration is not None:
            log["pause_iteration"] = iteration
        _write_refinement_log()
        artifacts = ("refinement_log.json",)
        return StageResult(
            stage=Stage.ITERATIVE_REFINE,
            status=StageStatus.PAUSED,
            artifacts=artifacts,
            error=reason,
            decision="resume",
            evidence_refs=tuple(f"stage-13/{a}" for a in artifacts),
        )

    if llm is None:
        logger.info("Stage 13: LLM unavailable, saving original experiment as final")
        final_dir = stage_dir / "experiment_final"
        _write_project(final_dir, best_files)
        # Backward compat
        if "main.py" in best_files:
            (stage_dir / "experiment_final.py").write_text(
                best_files["main.py"], encoding="utf-8"
            )
        log.update(
            {
                "converged": True,
                "stop_reason": "llm_unavailable",
                "best_metric": best_metric,
                "best_version": "experiment_final/",
                "iterations": [
                    {
                        "iteration": 0,
                        "version_dir": "experiment_final/",
                        "source": "fallback_original",
                        "metric": best_metric,
                    }
                ],
            }
        )
        _write_refinement_log()
        artifacts = ("refinement_log.json", "experiment_final/")
        return StageResult(
            stage=Stage.ITERATIVE_REFINE,
            status=StageStatus.DONE,
            artifacts=artifacts,
            evidence_refs=tuple(f"stage-13/{a}" for a in artifacts),
        )

    _pm = prompts or PromptManager()
    timeout_refine_attempts = 0

    # R7-3: Read experiment plan to detect condition coverage gaps
    _exp_plan_text = _read_prior_artifact(run_dir, "exp_plan.yaml") or ""
    _condition_coverage_hint = ""
    if _exp_plan_text and run_summaries:
        # Check if stdout contains condition labels
        _all_stdout = " ".join(run_summaries)
        _has_condition_labels = "condition=" in _all_stdout
        if not _has_condition_labels and _exp_plan_text.strip():
            _condition_coverage_hint = (
                "\nCONDITION COVERAGE GAP DETECTED:\n"
                "The experiment plan specifies multiple conditions/treatments, "
                "but the output contains NO condition labels (no 'condition=...' in stdout).\n"
                "You MUST:\n"
                "1. Run ALL conditions/treatments from the experiment plan independently\n"
                "2. Label each metric output: `condition=<name> {metric_key}: <value>`\n"
                "3. Print a SUMMARY line comparing all conditions after completion\n"
                "This is the MOST IMPORTANT improvement — a single unlabeled metric stream "
                "cannot support any comparative conclusions.\n\n"
            )
            logger.info(
                "Stage 13: condition coverage gap detected, injecting multi-condition hint"
            )

    # P1: Track metrics history for saturation detection
    _metrics_history: list[float | None] = [baseline_metric]

    for iteration in range(1, max_iterations + 1):
        # BUG-57: Check wall-clock time before starting a new iteration
        _elapsed = _time_bug57.monotonic() - _refine_start_time
        if _elapsed > _max_refine_wall_sec:
            logger.warning(
                "Stage 13: Wall-clock time cap reached (%.0fs > %ds). "
                "Stopping refinement after %d iterations.",
                _elapsed, _max_refine_wall_sec, iteration - 1,
            )
            log["stop_reason"] = "wall_clock_time_cap"
            break
        logger.info("Stage 13: refinement iteration %d/%d (%.0fs elapsed, cap %ds)",
                    iteration, max_iterations, _elapsed, _max_refine_wall_sec)

        # P1: Detect metric saturation and inject difficulty upgrade hint
        _saturation_hint = ""
        _valid_metrics = [m for m in _metrics_history if m is not None]
        if len(_valid_metrics) >= 2:
            _last_two = _valid_metrics[-2:]
            _saturated = False
            # Use relative change rate instead of hard-coded thresholds
            _change_rate = abs(_last_two[-1] - _last_two[-2]) / max(abs(_last_two[-2]), 1e-8)
            if metric_direction == "minimize":
                _saturated = all(m <= 0.001 for m in _last_two) or (
                    _change_rate < 0.001 and _last_two[-1] < 0.01
                )
            else:
                _saturated = all(m >= 0.999 for m in _last_two) or (
                    _change_rate < 0.001 and _last_two[-1] > 0.99
                )
            if _saturated:
                _saturation_hint = (
                    "\n\nWARNING — BENCHMARK SATURATION DETECTED:\n"
                    "All methods achieve near-perfect scores, making the task too easy "
                    "to discriminate between methods.\n"
                    "YOU MUST increase benchmark difficulty in this iteration:\n"
                    "1. Increase the number of actions/decisions from 8 to at least 20\n"
                    "2. Increase the horizon from 12-18 to at least 50-100 steps\n"
                    "3. Increase noise level to at least 0.3-0.5\n"
                    "4. Add partial observability (agent cannot see full state)\n"
                    "5. Add delayed rewards (reward only at episode end)\n"
                    "6. Ensure random search achieves < 50% success rate\n"
                    "Without this change, the experiment produces meaningless results.\n"
                )
                logger.warning("Stage 13: metric saturation detected, injecting difficulty upgrade hint")

        files_context = _files_to_context(best_files)
        # BUG-10 fix: anchor refinement to original experiment plan
        _exp_plan_anchor = ""
        if _exp_plan_text.strip():
            _exp_plan_anchor = (
                "Original experiment plan (exp_plan.yaml):\n"
                "```yaml\n" + _exp_plan_text[:4000] + "\n```\n"
                "You MUST preserve ALL condition names from this plan.\n\n"
            )
        ip = _pm.sub_prompt(
            "iterative_improve",
            metric_key=metric_key,
            metric_direction=metric_direction,
            files_context=files_context,
            run_summaries=chr(10).join(run_summaries[:20]),
            condition_coverage_hint=_condition_coverage_hint,
            topic=config.research.topic,
            exp_plan_anchor=_exp_plan_anchor,
        )

        # --- Timeout-aware prompt injection ---
        user_prompt = ip.user + _saturation_hint
        if prior_timed_out and baseline_metric is None:
            timeout_refine_attempts += 1
            timeout_hint = (
                f"\n\nCRITICAL: The experiment TIMED OUT after {prior_time_budget}s "
                f"with NO results. You MUST drastically reduce the experiment scale:\n"
                f"- Reduce total runs to ≤50\n"
                f"- Reduce steps per run to ≤2000\n"
                f"- Remove conditions that are not essential\n"
                f"- Add time.time() checks to stop gracefully before timeout\n"
                f"- Print intermediate metrics frequently so partial data is captured\n"
                f"- Time budget is {prior_time_budget}s — design for ≤{int(prior_time_budget * 0.7)}s\n"
            )
            user_prompt = user_prompt + timeout_hint
            logger.warning(
                "Stage 13: injecting timeout-aware prompt (attempt %d)",
                timeout_refine_attempts,
            )

        try:
            response = _chat_with_prompt(
                llm,
                ip.system,
                user_prompt,
                max_tokens=ip.max_tokens or 8192,
            )
        except RuntimeError as exc:
            if "ACP prompt timed out after" in str(exc):
                logger.warning(
                    "Stage 13: ACP prompt timed out during iteration %d; pausing for resume",
                    iteration,
                )
                return _pause_refinement(
                    reason=str(exc),
                    stop_reason="acp_prompt_timeout",
                    iteration=iteration,
                )
            raise
        extracted_files = _extract_multi_file_blocks(response.content)
        # If LLM returns only single block, treat as main.py update
        if not extracted_files:
            single_code = _extract_code_block(response.content)
            if single_code.strip():
                extracted_files = {"main.py": single_code}
        # R8-2: Merge with best_files to preserve supporting modules
        # (e.g., graphs.py, game.py) that the LLM didn't rewrite
        candidate_files = dict(best_files)
        if extracted_files:
            candidate_files.update(extracted_files)
        # If LLM returned nothing at all, candidate_files == best_files (unchanged)

        # BUG-R6-02: Preserve entry point when LLM strips main() function.
        # The LLM often returns only class/function improvements without the
        # main() entry point, causing the script to exit with no output.
        _new_main = candidate_files.get("main.py", "")
        _old_main = best_files.get("main.py", "")
        if (
            _new_main
            and _old_main
            and "if __name__" not in _new_main
            and "if __name__" in _old_main
        ):
            # Extract the entry-point block from original main.py
            _ep_idx = _old_main.rfind("\ndef main(")
            if _ep_idx == -1:
                _ep_idx = _old_main.rfind("\nif __name__")
            if _ep_idx != -1:
                _entry_block = _old_main[_ep_idx:]
                candidate_files["main.py"] = _new_main.rstrip() + "\n\n" + _entry_block
                logger.info(
                    "Stage 13 iter %d: restored entry point stripped by LLM "
                    "(%d chars appended from original main.py)",
                    iteration,
                    len(_entry_block),
                )

        # Validate main.py
        main_code = candidate_files.get("main.py", "")
        validation = validate_code(main_code)
        issue_text = ""
        repaired = False

        if not validation.ok:
            issue_text = format_issues_for_llm(validation)
            logger.info(
                "Stage 13 iteration %d validation failed: %s",
                iteration,
                validation.summary(),
            )
            irp = _pm.sub_prompt(
                "iterative_repair",
                issue_text=issue_text,
                all_files_ctx=_files_to_context(candidate_files),
            )
            try:
                repair_response = _chat_with_prompt(llm, irp.system, irp.user)
            except RuntimeError as exc:
                if "ACP prompt timed out after" in str(exc):
                    logger.warning(
                        "Stage 13: ACP repair prompt timed out during iteration %d; pausing for resume",
                        iteration,
                    )
                    return _pause_refinement(
                        reason=str(exc),
                        stop_reason="acp_prompt_timeout",
                        iteration=iteration,
                    )
                raise
            candidate_files["main.py"] = _extract_code_block(repair_response.content)
            validation = validate_code(candidate_files["main.py"])
            repaired = True

        # Save version directory
        version_dir = stage_dir / f"experiment_v{iteration}"
        _write_project(version_dir, candidate_files)

        iter_record: dict[str, Any] = {
            "iteration": iteration,
            "version_dir": f"experiment_v{iteration}/",
            "files": list(candidate_files.keys()),
            "validation_ok": validation.ok,
            "validation_summary": validation.summary(),
            "repaired": repaired,
            "metric": None,
            "improved": False,
        }
        if issue_text:
            iter_record["validation_issues"] = issue_text

        metric_val = None  # R6-3: initialize before conditional block
        if validation.ok and config.experiment.mode in ("sandbox", "docker"):
            # P7: Ensure deps for refined code (subprocess sandbox only)
            if config.experiment.mode == "sandbox":
                _refine_code = "\n".join(candidate_files.values())
                _ensure_sandbox_deps(_refine_code, config.experiment.sandbox.python_path)

            sandbox = create_sandbox(
                config.experiment,
                stage_dir / f"refine_sandbox_v{iteration}",
            )
            rerun = sandbox.run_project(
                version_dir,
                timeout_sec=config.experiment.time_budget_sec,
            )
            metric_val = _find_metric(rerun.metrics, metric_key)
            # R19-1: Store stdout (capped) so PAIRED lines survive for Stage 14
            _stdout_cap = rerun.stdout[:50000] if rerun.stdout else ""
            iter_record["sandbox"] = {
                "returncode": rerun.returncode,
                "metrics": rerun.metrics,
                "elapsed_sec": rerun.elapsed_sec,
                "timed_out": rerun.timed_out,
                "stderr": rerun.stderr[:2000] if rerun.stderr else "",
                "stdout": _stdout_cap,
            }
            iter_record["metric"] = metric_val

            # BUG-110: Parse ABLATION_CHECK lines from stdout
            if rerun.stdout:
                import re as _re_ablation
                _ablation_checks = _re_ablation.findall(
                    r"ABLATION_CHECK:\s*(\S+)\s+vs\s+(\S+)\s+outputs_differ=(True|False)",
                    rerun.stdout,
                )
                if _ablation_checks:
                    _identical_pairs = [
                        (c1, c2) for c1, c2, diff in _ablation_checks if diff == "False"
                    ]
                    iter_record["ablation_checks"] = [
                        {"cond1": c1, "cond2": c2, "differ": diff == "True"}
                        for c1, c2, diff in _ablation_checks
                    ]
                    if _identical_pairs:
                        _pairs_str = ", ".join(f"{c1} vs {c2}" for c1, c2 in _identical_pairs)
                        logger.warning(
                            "BUG-110: Identical ablation outputs detected: %s. "
                            "Ablation conditions may not be wired correctly.",
                            _pairs_str,
                        )
                        iter_record["ablation_identical"] = True

            # --- Track timeout in refine sandbox ---
            if rerun.timed_out:
                prior_timed_out = True
                timeout_refine_attempts += 1
                logger.warning(
                    "Stage 13 iteration %d: sandbox timed out after %.1fs",
                    iteration,
                    rerun.elapsed_sec,
                )
                # If still no metrics after timeout, use partial stdout metrics
                if not rerun.metrics and rerun.stdout:
                    from researchclaw.experiment.sandbox import parse_metrics as _parse_sb_metrics
                    partial = _parse_sb_metrics(rerun.stdout)
                    if partial:
                        iter_record["sandbox"]["metrics"] = partial
                        metric_val = _find_metric(partial, metric_key)
                        iter_record["metric"] = metric_val
                        logger.info(
                            "Stage 13 iteration %d: recovered %d partial metrics from timeout stdout",
                            iteration,
                            len(partial),
                        )

            # --- Detect runtime issues (NaN/Inf, stderr warnings) ---
            runtime_issues = _detect_runtime_issues(rerun)
            if runtime_issues:
                iter_record["runtime_issues"] = runtime_issues
                logger.info(
                    "Stage 13 iteration %d: runtime issues detected: %s",
                    iteration,
                    runtime_issues[:200],
                )
                # Attempt LLM repair with runtime context
                rrp = _pm.sub_prompt(
                    "iterative_repair",
                    issue_text=runtime_issues,
                    all_files_ctx=_files_to_context(candidate_files),
                )
                try:
                    repair_resp = _chat_with_prompt(llm, rrp.system, rrp.user)
                except RuntimeError as exc:
                    if "ACP prompt timed out after" in str(exc):
                        logger.warning(
                            "Stage 13: ACP runtime-repair prompt timed out during iteration %d; pausing for resume",
                            iteration,
                        )
                        return _pause_refinement(
                            reason=str(exc),
                            stop_reason="acp_prompt_timeout",
                            iteration=iteration,
                        )
                    raise
                repaired_files = _extract_multi_file_blocks(repair_resp.content)
                if not repaired_files:
                    single = _extract_code_block(repair_resp.content)
                    if single.strip():
                        repaired_files = dict(candidate_files)
                        repaired_files["main.py"] = single
                if repaired_files:
                    # BUG-106 fix: merge instead of replace to preserve
                    # supporting modules (trainers.py, utils.py, etc.)
                    merged = dict(candidate_files)
                    merged.update(repaired_files)
                    candidate_files = merged
                    _write_project(version_dir, candidate_files)
                    # Re-run after runtime fix
                    sandbox2 = create_sandbox(
                        config.experiment,
                        stage_dir / f"refine_sandbox_v{iteration}_fix",
                    )
                    rerun2 = sandbox2.run_project(
                        version_dir,
                        timeout_sec=config.experiment.time_budget_sec,
                    )
                    metric_val = _find_metric(rerun2.metrics, metric_key)
                    iter_record["sandbox_after_fix"] = {
                        "returncode": rerun2.returncode,
                        "metrics": rerun2.metrics,
                        "elapsed_sec": rerun2.elapsed_sec,
                        "timed_out": rerun2.timed_out,
                    }
                    iter_record["metric"] = metric_val
                    iter_record["runtime_repaired"] = True

            if metric_val is not None:
                consecutive_no_metrics = 0
                # R6-1: Only count toward no_improve_streak when we have real metrics
                if _is_better(metric_val, best_metric):
                    best_metric = metric_val
                    best_files = dict(candidate_files)
                    best_version = f"experiment_v{iteration}/"
                    iter_record["improved"] = True
                    no_improve_streak = 0
                else:
                    no_improve_streak += 1
            else:
                consecutive_no_metrics += 1
        elif validation.ok and best_version == "experiment/":
            best_files = dict(candidate_files)
            best_version = f"experiment_v{iteration}/"

        # P1: Track metric for saturation detection
        _metrics_history.append(metric_val)

        log["iterations"].append(iter_record)

        if consecutive_no_metrics >= 3:
            log["stop_reason"] = "consecutive_no_metrics"
            logger.warning("Stage 13: Aborting after %d consecutive iterations without metrics", consecutive_no_metrics)
            break

        if no_improve_streak >= 2:
            log["converged"] = True
            log["stop_reason"] = "no_improvement_for_2_iterations"
            logger.info(
                "Stage 13 converged after %d iterations (no improvement streak=%d)",
                iteration,
                no_improve_streak,
            )
            break

    # Write final experiment directory
    final_dir = stage_dir / "experiment_final"
    _write_project(final_dir, best_files)
    # Backward compat: also write experiment_final.py (copy of main.py)
    if "main.py" in best_files:
        (stage_dir / "experiment_final.py").write_text(
            best_files["main.py"], encoding="utf-8"
        )

    log["best_metric"] = best_metric
    log["best_version"] = best_version
    log["final_version"] = "experiment_final/"
    # BUG-110: Aggregate ablation check results across iterations
    _all_ablation_identical = any(
        iter_rec.get("ablation_identical", False)
        for iter_rec in log.get("iterations", [])
        if isinstance(iter_rec, dict)
    )
    if _all_ablation_identical:
        log["ablation_identical_warning"] = True
    _write_refinement_log()

    artifacts = ["refinement_log.json", "experiment_final/"]
    artifacts.extend(
        entry["version_dir"]
        for entry in log["iterations"]
        if isinstance(entry, dict) and isinstance(entry.get("version_dir"), str)
    )
    return StageResult(
        stage=Stage.ITERATIVE_REFINE,
        status=StageStatus.DONE,
        artifacts=tuple(artifacts),
        evidence_refs=tuple(f"stage-13/{a}" for a in artifacts),
    )
