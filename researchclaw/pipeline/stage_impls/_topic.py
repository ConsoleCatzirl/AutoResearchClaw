"""Stages 1-2: Topic initialization and problem decomposition."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from researchclaw.adapters import AdapterBundle
from researchclaw.config import RCConfig
from researchclaw.hardware import detect_hardware, ensure_torch_available
from researchclaw.llm.client import LLMClient
from researchclaw.pipeline._domain import _detect_domain
from researchclaw.pipeline._helpers import (
    _chat_with_prompt,
    StageResult,
    _get_evolution_overlay,
    _read_prior_artifact,
    _safe_json_loads,
    _utcnow_iso,
)
from researchclaw.pipeline.stages import Stage, StageStatus
from researchclaw.prompts import PromptManager

logger = logging.getLogger(__name__)


def _load_rweb_paper_context(rweb_file: str, paper_id: str) -> dict[str, Any]:
    """Load a paper's attributes from a .rweb file.

    Returns an empty dict if the file is missing or unparseable, or the
    paper_id is not found, so callers can proceed without checking.
    """
    path = Path(rweb_file)
    if not path.exists():
        logger.warning(
            "research_web.rweb_file %r not found; skipping rweb context", rweb_file
        )
        return {}
    try:
        from researchclaw.research_web import load as rweb_load

        paper = rweb_load(str(path)).papers.get(paper_id)
        if paper is None:
            logger.warning(
                "Paper %r not found in %r; skipping rweb context", paper_id, rweb_file
            )
            return {}
        return dict(paper.attrs)
    except Exception:  # noqa: BLE001
        logger.exception(
            "Failed to load rweb context for %r from %r", paper_id, rweb_file
        )
        return {}


def _rweb_context_block(paper_id: str, attrs: dict[str, Any]) -> str:
    """Format a .rweb paper's attrs as a markdown context block."""
    if not attrs:
        return ""
    lines = [f"## Research Web Context — {paper_id}"]
    lines += [f"- **{key}**: {val}" for key, val in attrs.items() if val not in ("", None)]
    return "\n".join(lines)


_GOAL_REQUIRED_SECTIONS = (
    "topic", "novel angle", "scope", "smart goal", "constraints", "success criteria",
)


def _goal_md_missing_required_sections(goal_md: str) -> bool:
    """True if *goal_md* names fewer than 5 of the 6 sections topic_init's
    prompt requires.

    ``_degenerate_response_reason``'s narration check is length-capped so it
    does not flag a harmless wrapper line ahead of otherwise-complete content.
    A narrated goal ("Done, I've created a rigorous SMART goal...") can be
    long while containing none of the document itself, so length is the wrong
    signal here; completeness of the required structure is the right one.
    """
    lowered = goal_md.lower()
    return sum(1 for sec in _GOAL_REQUIRED_SECTIONS if sec in lowered) < 5


def _execute_topic_init(
    stage_dir: Path,
    run_dir: Path,
    config: RCConfig,
    adapters: AdapterBundle,
    *,
    llm: LLMClient | None = None,
    prompts: PromptManager | None = None,
) -> StageResult:
    topic = config.research.topic
    domains = (
        ", ".join(config.research.domains) if config.research.domains else "general"
    )
    if llm is not None:
        _pm = prompts or PromptManager()
        _overlay = _get_evolution_overlay(run_dir, "topic_init")
        sp = _pm.for_stage(
            "topic_init",
            evolution_overlay=_overlay,
            topic=topic,
            domains=domains,
            project_name=config.project.name,
            quality_threshold=config.research.quality_threshold,
        )
        resp = _chat_with_prompt(llm, sp.system, sp.user, retries=1)
        goal_md = resp.content
        if _goal_md_missing_required_sections(goal_md):
            logger.warning(
                "topic_init response names fewer than 5 of the 6 required "
                "goal.md sections: it looks like a narrated summary ('Done, "
                "I've created...') rather than the goal document itself; "
                "retrying once with an explicit corrective instruction."
            )
            _corrective_user = (
                sp.user
                + "\n\nIMPORTANT: Your response must BE the goal document, "
                "not a narration or summary of it. Respond with only the "
                "markdown document itself, starting directly with its "
                "required sections (Topic, Novel Angle, Scope, SMART Goal, "
                "Constraints, Success Criteria, Generated) -- no preamble "
                "like 'Done' or 'I've created...', no bullet-point summary "
                "of what the sections contain."
            )
            resp = _chat_with_prompt(llm, sp.system, _corrective_user, retries=1)
            if _goal_md_missing_required_sections(resp.content):
                logger.warning(
                    "topic_init retry still missing required sections; "
                    "keeping it anyway (best available)."
                )
            goal_md = resp.content
        # Prepend a disclaimer so downstream stages treat any benchmark/SOTA
        # figures in this file as provisional estimates, not verified facts.
        # Actual citation and SOTA verification happens in later stages.
        disclaimer = (
            "> **Note (Stage 01 — unverified draft):** Benchmark names and SOTA "
            "claims in this file are LLM-generated estimates. "
            "They will be verified during the literature search stage.\n\n"
        )
        goal_md = disclaimer + goal_md
    else:
        goal_md = f"""# Research Goal

## Topic
{topic}

## Scope
Investigate the topic with emphasis on reproducible methods and measurable outcomes.

## SMART Goal
- Specific: Build a focused research plan for {topic}
- Measurable: Produce literature shortlist, hypotheses, experiment plan, and final paper
- Achievable: Complete through staged pipeline with gate checks
- Relevant: Aligned with project {config.project.name}
- Time-bound: Constrained by pipeline execution budget

## Constraints
- Quality threshold: {config.research.quality_threshold}
- Daily paper target: {config.research.daily_paper_count}

## Success Criteria
- At least 2 falsifiable hypotheses
- Executable experiment code and results analysis
- Revised paper passing quality gate

## Generated
{_utcnow_iso()}
"""
    (stage_dir / "goal.md").write_text(goal_md, encoding="utf-8")

    # --- Hardware detection (GPU / MPS / CPU) ---
    # When using ssh_remote, detect hardware on the remote host instead of locally
    _ssh_cfg = config.experiment.ssh_remote if config.experiment.mode == "ssh_remote" else None
    hw = detect_hardware(ssh_config=_ssh_cfg)
    (stage_dir / "hardware_profile.json").write_text(
        json.dumps(hw.to_dict(), indent=2), encoding="utf-8"
    )
    if hw.warning:
        logger.warning("Hardware advisory: %s", hw.warning)
    else:
        logger.info("Hardware detected: %s (%s, %s MB VRAM)", hw.gpu_name, hw.gpu_type, hw.vram_mb)

    # --- Optionally ensure PyTorch is available ---
    if hw.has_gpu and config.experiment.mode == "sandbox":
        torch_ok = ensure_torch_available(config.experiment.sandbox.python_path, hw.gpu_type)
        if torch_ok:
            logger.info("PyTorch is available for sandbox experiments")
        else:
            logger.warning("PyTorch could not be installed; sandbox will use CPU-only packages")
    elif hw.has_gpu and config.experiment.mode == "docker":
        logger.info("Docker sandbox: PyTorch pre-installed in container image")

    return StageResult(
        stage=Stage.TOPIC_INIT,
        status=StageStatus.DONE,
        artifacts=("goal.md", "hardware_profile.json"),
        evidence_refs=("stage-01/goal.md", "stage-01/hardware_profile.json"),
    )


def _execute_problem_decompose(
    stage_dir: Path,
    run_dir: Path,
    config: RCConfig,
    adapters: AdapterBundle,
    *,
    llm: LLMClient | None = None,
    prompts: PromptManager | None = None,
) -> StageResult:
    goal_text = _read_prior_artifact(run_dir, "goal.md") or ""

    # Add this paper's attributes from the .rweb file, if configured.
    rweb_cfg = config.research_web
    rweb_block = ""
    if rweb_cfg.rweb_file and rweb_cfg.paper_id:
        rweb_block = _rweb_context_block(
            rweb_cfg.paper_id,
            _load_rweb_paper_context(rweb_cfg.rweb_file, rweb_cfg.paper_id),
        )

    if llm is not None:
        _pm = prompts or PromptManager()
        _overlay = _get_evolution_overlay(run_dir, "problem_decompose")
        sp = _pm.for_stage(
            "problem_decompose",
            evolution_overlay=_overlay,
            topic=config.research.topic,
            goal_text=f"{goal_text}\n\n{rweb_block}" if rweb_block else goal_text,
        )
        resp = llm.chat(
            [{"role": "user", "content": sp.user}],
            system=sp.system,
        )
        body = resp.content
    else:
        rweb_section = f"\n{rweb_block}\n" if rweb_block else ""
        body = f"""# Problem Decomposition

## Source
Derived from `goal.md` for topic: {config.research.topic}
{rweb_section}
## Sub-questions
1. Which problem settings and benchmarks define current SOTA?
2. Which methodological gaps remain unresolved?
3. Which hypotheses are testable under realistic constraints?
4. Which datasets and metrics best discriminate method quality?
5. Which failure modes can invalidate expected gains?

## Priority Ranking
1. Problem framing and benchmark setup
2. Gap identification and hypothesis formulation
3. Experiment and metric design
4. Failure analysis and robustness checks

## Risks
- Ambiguous task definition
- Dataset leakage or metric mismatch

## Generated
{_utcnow_iso()}
"""
    (stage_dir / "problem_tree.md").write_text(body, encoding="utf-8")

    # IMP-35: Topic/title quality pre-evaluation
    # Quick LLM check: is the topic well-scoped for a conference paper?
    if llm is not None:
        try:
            _eval_resp = llm.chat(
                [
                    {
                        "role": "user",
                        "content": (
                            "Evaluate this research topic for a top ML conference paper. "
                            "Score 1-10 on: (a) novelty, (b) specificity, (c) feasibility. "
                            "If overall score < 5, suggest a refined topic.\n\n"
                            f"Topic: {config.research.topic}\n\n"
                            "Reply as JSON: {\"novelty\": N, \"specificity\": N, "
                            "\"feasibility\": N, \"overall\": N, \"suggestion\": \"...\"}"
                        ),
                    }
                ],
                system=(
                    f"You are a senior {_detect_domain(config.research.topic, config.research.domains)[1]} "
                    f"researcher evaluating research topic quality."
                ),
            )
            _eval_data = _safe_json_loads(_eval_resp.content, {})
            if isinstance(_eval_data, dict):
                overall = _eval_data.get("overall", 10)
                if isinstance(overall, (int, float)) and overall < 5:
                    logger.warning(
                        "IMP-35: Topic quality score %s/10 — consider refining: %s",
                        overall,
                        _eval_data.get("suggestion", ""),
                    )
                else:
                    logger.info("IMP-35: Topic quality score %s/10", overall)
                (stage_dir / "topic_evaluation.json").write_text(
                    json.dumps(_eval_data, indent=2), encoding="utf-8"
                )
        except Exception:  # noqa: BLE001
            logger.debug("IMP-35: Topic evaluation skipped (non-blocking)")

    return StageResult(
        stage=Stage.PROBLEM_DECOMPOSE,
        status=StageStatus.DONE,
        artifacts=("problem_tree.md",),
        evidence_refs=("stage-02/problem_tree.md",),
    )
