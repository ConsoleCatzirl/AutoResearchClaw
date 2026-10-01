"""ResearchClaw config loading and validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import re
import sys
import yaml

DEFAULT_PYTHON_PATH = (
    ".venv/Scripts/python.exe" if sys.platform == "win32" else ".venv/bin/python3"
)

CONFIG_SEARCH_ORDER: tuple[str, ...] = ("config.arc.yaml", "config.yaml")


def _safe_int(val: Any, default: int) -> int:
    """Convert value to int, handling None/null YAML values."""
    if val is None:
        return default
    try:
        return int(val)
    except (ValueError, TypeError):
        return default


_VALID_NETWORK_POLICIES = {"none", "setup_only", "pip_only", "full"}


def _validate_network_policy(val: object, default: str = "setup_only") -> str:
    """Validate network_policy, falling back to *default* on bad values."""
    s = str(val).strip().lower() if val else default
    if s not in _VALID_NETWORK_POLICIES:
        import logging as _cfg_log

        _cfg_log.getLogger(__name__).warning(
            "Invalid network_policy %r, using %r",
            val,
            default,
        )
        return default
    return s


def _safe_float(val: Any, default: float) -> float:
    """Convert value to float, handling None/null YAML values.

    BUG-DA8-11: Also rejects NaN/Inf which YAML can produce via .nan/.inf.
    """
    if val is None:
        return default
    try:
        import math

        result = float(val)
        if not math.isfinite(result):
            return default
        return result
    except (ValueError, TypeError):
        return default


EXAMPLE_CONFIG = "config.researchclaw.example.yaml"


def resolve_config_path(explicit: str | None) -> Path | None:
    """Return first existing config from search order, or explicit path if given."""
    if explicit is not None:
        return Path(explicit)
    for name in CONFIG_SEARCH_ORDER:
        candidate = Path(name)
        if candidate.exists():
            return candidate
    return None


REQUIRED_FIELDS = (
    "project.name",
    "research.topic",
    "runtime.timezone",
    "notifications.channel",
    "knowledge_base.root",
    "llm.base_url",
    "llm.api_key_env",
)
KB_SUBDIRS = (
    "questions",
    "literature",
    "experiments",
    "findings",
    "decisions",
    "reviews",
)
PROJECT_MODES = {"docs-first", "semi-auto", "full-auto"}
KB_BACKENDS = {"markdown", "obsidian"}
EXPERIMENT_MODES = {
    "simulated",
    "sandbox",
    "docker",
    "ssh_remote",
    "colab_drive",
    "agentic",
    "collider_agent",  # Physics: ColliderAgent via Claude Code + Magnus
    "biology_agent",   # Biology: Biology-Agent (FBA / pFBA / FVA via COBRApy + BIGG) via Claude Code
    "stat_agent",      # Statistics: stat_research_agent (sim studies, CI/coverage) via Claude Code
}
CLI_AGENT_PROVIDERS = {"llm", "claude_code", "codex"}


def _get_by_path(data: dict[str, Any], dotted_key: str) -> Any:
    cur: Any = data
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    mode: str = "docs-first"
    profile: str = ""  # empty = auto-detect; non-empty forces domain profile by id


@dataclass(frozen=True)
class ResearchConfig:
    topic: str
    domains: tuple[str, ...] = ()
    daily_paper_count: int = 0
    quality_threshold: float = 0.0
    graceful_degradation: bool = True


@dataclass(frozen=True)
class RuntimeConfig:
    timezone: str
    max_parallel_tasks: int = 1
    approval_timeout_hours: int = 12
    retry_limit: int = 0


@dataclass(frozen=True)
class NotificationsConfig:
    channel: str
    target: str = ""
    on_stage_start: bool = False
    on_stage_fail: bool = False
    on_gate_required: bool = True


@dataclass(frozen=True)
class KnowledgeBaseConfig:
    backend: str
    root: str
    obsidian_vault: str = ""


@dataclass(frozen=True)
class OpenClawBridgeConfig:
    use_cron: bool = False
    use_message: bool = False
    use_memory: bool = False
    use_sessions_spawn: bool = False
    use_web_fetch: bool = False
    use_browser: bool = False


@dataclass(frozen=True)
class AcpConfig:
    """ACP (Agent Client Protocol) settings."""

    agent: str = "claude"
    cwd: str = "."
    acpx_command: str = ""
    session_name: str = "researchclaw"
    timeout_sec: int = 1800
    max_turns: int = 1


@dataclass(frozen=True)
class ClaudeCliConfig:
    """Settings for the ``claude_cli`` LLM provider.

    Each LLM call shells out to ``claude -p`` with ``--model`` and
    ``--resume {session_uuid}`` so model selection and a persistent
    conversation both work without an API key (auth is whatever Claude Code
    is logged into).

    ``session_id`` is a human-friendly slug; the client derives a
    deterministic UUIDv5 from it so the same config resumes the same
    conversation across pipeline runs.

    ``auto_compact_granularity`` (default ``"stage"``):
      - ``"stage"`` -- send ``/compact`` right after every successful stage,
        while that stage's own session is fresh; a stage that is re-run
        later resumes an already-compacted conversation
      - ``"phase"`` -- send ``/compact`` only at phase boundaries (last
        stage of each phase in PHASE_MAP)
      - ``"none"`` -- never auto-compact

    ``cwd``: working directory for the ``claude -p`` subprocess. Empty
    (default) scopes it automatically to the active stage's ``run_dir`` when
    the pipeline supplies one, which keeps relative-path writes the agent
    makes on its own initiative contained to that run's directory instead of
    the orchestrator's cwd. Set explicitly to override.

    ``output_style`` is passed via ``--settings {"outputStyle": ...}``, which
    takes precedence over any project/local ``.claude/settings*.json``.
    Defaults to "default"; never use "Learning" or "Explanatory", which
    inject "Insight" callouts meant for interactive sessions into every
    response and corrupt pipeline artifacts.
    """

    binary: str = "claude"
    session_id: str = "researchclaw"
    extra_args: tuple[str, ...] = ()
    allowed_tools: str = ""
    timeout_sec: int = 1800
    max_budget_usd: float = 0.0
    output_format: str = "text"
    auto_compact_granularity: str = "stage"
    cwd: str = ""
    output_style: str = "default"
    # When a "claude-fable*" model is blocked by usage-policy safeguards (a
    # false positive on dense academic prompts), retry once with this model.
    # Empty disables the retry.
    safeguard_fallback_model: str = "claude-opus-5-5"


@dataclass(frozen=True)
class LlmConfig:
    provider: str
    base_url: str = ""
    wire_api: str = "chat_completions"
    api_key_env: str = ""
    api_key: str = ""
    primary_model: str = ""
    fallback_models: tuple[str, ...] = ()
    # Per-stage model overrides as ((stage_name, model_id), ...). Stage names
    # are lowercased Stage enum names (e.g. "literature_screen"). While a
    # stage runs, the executor promotes the override to the front of the
    # model chain, so fallback_models still serve as a resilience tier.
    stage_models: tuple[tuple[str, str], ...] = ()
    # Per-stage output-style overrides for the claude_cli provider, as
    # ((stage_name, style), ...); configured under ``llm.claude_cli.
    # stage_output_styles``. Unset stages use ``claude_cli.output_style``.
    stage_output_styles: tuple[tuple[str, str], ...] = ()
    # Provider-agnostic default reasoning effort; empty means "don't ask for
    # extended reasoning". Translated per provider: OpenAI-style
    # ``reasoning_effort``/``reasoning.effort`` (low/medium/high), Anthropic
    # extended-thinking ``budget_tokens`` (low/medium/high), or claude_cli's
    # ``--effort`` flag passed straight through (also accepts xhigh/max).
    # Not wired for the acp provider.
    reasoning_effort: str = ""
    # Per-stage reasoning-effort overrides, as ((stage_name, effort), ...).
    stage_effort: tuple[tuple[str, str], ...] = ()
    s2_api_key: str = ""
    notes: str = ""
    timeout_sec: int = 600
    # Independent reviewer/judge model: breaks the generator == judge
    # self-preference in peer review and the quality gate.
    # Empty reviewer_model => reviewing/judging reuses the generator model
    # (backward-compatible). If only reviewer_model is set, the reviewer reuses
    # the main provider/base_url/key but with a different model. Set
    # reviewer_provider/base_url/api_key(_env) for a fully independent provider
    # (e.g. generator=GPT, reviewer=Claude).
    reviewer_model: str = ""
    reviewer_provider: str = ""
    reviewer_base_url: str = ""
    reviewer_api_key: str = ""
    reviewer_api_key_env: str = ""
    # Multi-model debate engine. Opt-in; the debate panel reuses existing models
    # (primary_model + reviewer_model + fallback_models, deduped), each role
    # bound to a different model. The judge reuses reviewer_model.
    debate_enabled: bool = False
    debate_rounds: int = 1
    # Best-of-N tournament selection. Opt-in; generate N diverse candidates
    # (round-robin over the debate panel when available), then an independent
    # judge (reviewer_model) scores/ranks and the single winner proceeds. Keeps
    # the pipeline linear (one canonical artifact per stage).
    # tournament_candidates < 2 disables the tournament.
    tournament_enabled: bool = False
    tournament_candidates: int = 3
    acp: AcpConfig = field(default_factory=AcpConfig)
    claude_cli: ClaudeCliConfig = field(default_factory=ClaudeCliConfig)

    def model_for_stage(self, stage_name: str) -> str | None:
        """Return the overridden model for *stage_name*, or None.

        *stage_name* is matched case-insensitively against the keys in
        ``stage_models``.
        """
        key = stage_name.lower()
        for name, model in self.stage_models:
            if name.lower() == key:
                return model
        return None

    def output_style_for_stage(self, stage_name: str) -> str | None:
        """Return the overridden output style for *stage_name*, or None.

        *stage_name* is matched case-insensitively against the keys in
        ``stage_output_styles``.
        """
        key = stage_name.lower()
        for name, style in self.stage_output_styles:
            if name.lower() == key:
                return style
        return None

    def effort_for_stage(self, stage_name: str) -> str | None:
        """Return the overridden reasoning effort for *stage_name*, or None.

        *stage_name* is matched case-insensitively against the keys in
        ``stage_effort``. Falls back to the global ``reasoning_effort``
        default when the stage has no explicit override and a default is
        set; returns None when neither is configured.
        """
        key = stage_name.lower()
        for name, effort in self.stage_effort:
            if name.lower() == key:
                return effort
        return self.reasoning_effort or None


@dataclass(frozen=True)
class LiteratureSearchConfig:
    """Configuration for Stage 4 academic literature search backends."""

    sources: tuple[str, ...] = ("openalex", "crossref", "semantic_scholar", "arxiv")
    max_results_per_query: int = 40
    inter_query_delay_sec: float = 1.5
    openalex_email: str = "researchclaw@users.noreply.github.com"
    openalex_api_key: str = ""
    openalex_api_key_env: str = "OPENALEX_API_KEY"
    s2_api_key: str = ""
    s2_api_key_env: str = "S2_API_KEY"


@dataclass(frozen=True)
class LiteratureFiltersConfig:
    """Project-tunable filters and seeding applied to literature collection.

    Complements ``LiteratureSearchConfig`` (which backends to query): these
    narrow OpenAlex hits to a field, drop common noise patterns, and let a
    project pin canonical works.
    """

    # OpenAlex concept IDs to filter `concepts.id:C123|C456`. Empty = no filter.
    # Common IDs: Computer science=C41008148, Philosophy=C138885662,
    # Psychology=C15744967.
    openalex_concept_ids: tuple[str, ...] = ()

    # Drop candidates whose citation_count exceeds this. On niche topics,
    # ultra-cited papers are often cross-domain noise. None = no cap.
    max_citation_count: int | None = None

    # Drop candidates with empty/missing abstracts (cannot be screened).
    require_abstract: bool = False

    # Per-config foundational/seminal paper seed list. When set, the YAML at
    # this path REPLACES the global researchclaw/data/seminal_papers.yaml
    # (which is ML-domain-only and can contaminate non-ML runs by keyword
    # substring match). Empty = use the global default. Same schema: a
    # top-level `papers:` (or `seeds:`) list of dicts with
    # `title, authors, year, venue, cite_key, keywords`.
    seed_file: str = ""

    # When True, all papers in seed_file are merged into the Stage 5
    # shortlist after LLM screening, regardless of whether the screener
    # selected them, so canonical foundational works cannot be dropped.
    preserve_seeds: bool = False

    # Seed Stage 4 candidates (and the Stage 5 widen pass's queries) from
    # papers that `grounds`/`enables` this one in a research_web .rweb file.
    # No-ops silently if research_web.rweb_file/paper_id are unset or the
    # neighbor has not run yet.
    enable_cross_paper_seeding: bool = True

    # Whether Stage 6 downloads each shortlisted source's full text into the
    # shared source cache (so cards can point at real text on disk, and
    # historic evidence quotes can be verified against it).
    #   "auto"   - only for evidence_method "historic" (needs quote checks)
    #   "always" - for every paper
    #   "never"  - never fetch
    fetch_full_text: str = "auto"

    # Wall-clock budget (seconds) for all of Stage 6's full-text fetching.
    # Fetches still unfinished when it expires are abandoned; the cards are
    # kept without a source_path.
    fetch_full_text_budget_sec: int = 300

    # Cap on how much of the final Stage 5 shortlist may be backfilled
    # ("Supplemented...") rather than LLM-screened relevant. If the
    # keyword_overlap>=2 backfill pool can't fill up to this fraction, Stage 5
    # accepts a smaller-than-target shortlist (flagged `shortlist_below_target`
    # in screen_meta.json) rather than lower the relevance bar further.
    max_backfill_fraction: float = 0.4

    # Stage 6 keeps every knowledge-extract card ever produced (additive
    # across reruns: a source dropped from a later shortlist rerun is never
    # deleted, only excluded from that run's shortlist). Stage 7 synthesis
    # always includes cards for the *current* shortlist and fills any
    # remaining budget with these additive "pool" leftovers, but only ones
    # whose original Stage 5 relevance_score is at or above this floor.
    # Below it, a pool card stays on disk but dormant instead of resurfacing
    # into synthesis. A pool card with no recorded score counts as 0.
    pool_reincorporation_min_relevance: float = 0.5


@dataclass(frozen=True)
class SecurityConfig:
    hitl_required_stages: tuple[int, ...] = (5, 9, 20)
    allow_publish_without_approval: bool = False
    redact_sensitive_logs: bool = True


@dataclass(frozen=True)
class SandboxConfig:
    python_path: str = DEFAULT_PYTHON_PATH
    gpu_required: bool = False
    allowed_imports: tuple[str, ...] = (
        "math",
        "random",
        "json",
        "csv",
        "numpy",
        "torch",
        "sklearn",
    )
    max_memory_mb: int = 4096


@dataclass(frozen=True)
class SshRemoteConfig:
    host: str = ""
    user: str = ""
    port: int = 22
    key_path: str = ""
    gpu_ids: tuple[int, ...] = ()
    remote_workdir: str = "/tmp/researchclaw_experiments"
    remote_python: str = "python3"
    setup_commands: tuple[str, ...] = ()
    use_docker: bool = False
    docker_image: str = "researchclaw/experiment:latest"
    docker_network_policy: str = "none"
    docker_memory_limit_mb: int = 8192
    docker_shm_size_mb: int = 2048
    timeout_sec: int = 600  # default 10 min for experiment execution
    scp_timeout_sec: int = 300  # default 5 min for file uploads
    setup_timeout_sec: int = 300  # default 5 min for setup commands


@dataclass(frozen=True)
class ColabDriveConfig:
    """Configuration for Google Drive-based async Colab execution."""

    drive_root: str = ""  # local mount path, e.g. ~/Google Drive/MyDrive/researchclaw
    poll_interval_sec: int = 30
    timeout_sec: int = 3600
    setup_script: str = ""  # commands to run before experiment, written to setup.sh


@dataclass(frozen=True)
class DockerSandboxConfig:
    """Configuration for Docker-based experiment sandbox."""

    image: str = "researchclaw/experiment:latest"
    gpu_enabled: bool = True
    gpu_device_ids: tuple[int, ...] = ()
    memory_limit_mb: int = 8192
    network_policy: str = "setup_only"  # none | setup_only | pip_only | full
    pip_pre_install: tuple[str, ...] = ()
    auto_install_deps: bool = True
    shm_size_mb: int = 2048
    container_python: str = "/usr/bin/python3"
    keep_containers: bool = False


@dataclass(frozen=True)
class AgenticConfig:
    """Configuration for the agentic experiment mode.

    Launches a coding agent (e.g. Claude Code) inside a Docker container
    with full shell access so it can run arbitrary CLI commands, write code,
    and iteratively complete the experiment.
    """

    image: str = "researchclaw/experiment:latest"
    agent_cli: str = "claude"
    agent_install_cmd: str = "npm install -g @anthropic-ai/claude-code"
    network_policy: str = "full"  # Agent needs network access
    timeout_sec: int = 1800  # 30 min per session
    memory_limit_mb: int = 8192
    gpu_enabled: bool = False
    mount_skills: bool = True
    allow_shell_commands: bool = True
    max_turns: int = 50


@dataclass(frozen=True)
class ColliderAgentConfig:
    """Configuration for ColliderAgent physics experiment mode.

    Uses Claude Code CLI together with ColliderAgent skills (FeynRules,
    MadGraph5, MadAnalysis5 via Magnus cloud) to run end-to-end collider
    physics simulations from a natural-language Lagrangian description.

    Workflow:
    1. Stage 10 generates a detailed physics prompt (collider_plan.md)
    2. Stage 12 invokes ``claude -p`` with ColliderAgent skills mounted
    3. Claude Code orchestrates the pheno-pipeline (model → events → analysis)
    4. Figures and data files are collected as experiment artifacts
    """

    # Path to ColliderAgent repository (for skills/agents directories).
    # Default points at the symlink under external/agents/ (see
    # external/agents/README.md).  Upstream:
    # https://github.com/HET-AGI/ColliderAgent
    collider_agent_dir: str = "external/agents/ColliderAgent"
    # Working directory for the physics simulation workspace
    working_dir: str = "collider_workspace"
    # Timeout for the full Claude Code session (seconds)
    timeout_sec: int = 7200  # 2 hours — HEP sims can take a while
    # Claude Code binary (empty = auto-detect via PATH)
    claude_binary: str = ""
    # Extra CLI arguments passed to ``claude`` (e.g. permissions bypass)
    extra_args: tuple[str, ...] = ("--dangerously-skip-permissions",)
    # Whether to install skills/agents to ~/.claude before running
    install_skills: bool = True
    # Max conversation turns for the Claude Code session
    max_turns: int = 150
    # Magnus cloud credentials (empty = use ~/.magnus/config.json)
    magnus_address: str = ""
    magnus_token: str = ""
    # Incremental re-entry: when True, Stage 12 preserves the existing
    # collider workspace, snapshots it under stage-12_v{N}/, and assembles
    # a delta prompt so ColliderAgent ADDS new artifacts rather than
    # regenerating prior ones. See
    # docs/superpowers/specs/2026-04-24-hep-ph-hitl-incremental-design.md
    incremental: bool = False


@dataclass(frozen=True)
class BiologyAgentConfig:
    """Configuration for Biology-Agent (constraint-based metabolic modelling).

    Uses Claude Code CLI together with Biology-Agent skills (gsmm-builder,
    fba-simulator, flux-analyzer, etc.) to run end-to-end FBA / pFBA / FVA /
    knockout pipelines from a natural-language biology prompt. Mirrors the
    ColliderAgent integration but targets COBRApy + BIGG genome-scale
    metabolic modelling instead of HEP Monte-Carlo simulation.

    Workflow:
    1. Stage 10 generates a biology execution prompt (biology_plan.md).
    2. Stage 12 invokes ``claude -p`` with Biology-Agent skills mounted.
    3. Claude Code orchestrates the metabolic pipeline (model -> medium ->
       FBA -> pFBA -> FVA -> knockout screen -> figures).
    4. Figures, CSV flux tables, and JSON results are collected as
       experiment artifacts.
    """

    # Path to Biology-Agent repository (for skills/agents directories,
    # which live at the repo ROOT — NOT under src/ — for this project).
    # Default points at the symlink under external/agents/ (see
    # external/agents/README.md for attribution).
    biology_agent_dir: str = "external/agents/Biology-Agent"
    # Working directory for the metabolic-modelling workspace.
    working_dir: str = "biology_workspace"
    # Timeout for the full Claude Code session (seconds).
    timeout_sec: int = 3600  # 1 hour — typical FBA / scan runs are minutes
    # Claude Code binary (empty = auto-detect via PATH).
    claude_binary: str = ""
    # Extra CLI arguments passed to ``claude`` (e.g. permissions bypass).
    extra_args: tuple[str, ...] = ("--dangerously-skip-permissions",)
    # Whether to install skills/agents to ~/.claude before running.
    install_skills: bool = True
    # Max conversation turns for the Claude Code session.
    max_turns: int = 100
    # Magnus cloud credentials (empty = use ~/.magnus/config.json if present;
    # Biology-Agent runs locally in the default install but Magnus support
    # is plumbed through here for future cloud-FBA backends).
    magnus_address: str = ""
    magnus_token: str = ""


@dataclass(frozen=True)
class StatAgentConfig:
    """Configuration for stat_research_agent (statistical research domain).

    Mirrors :class:`BiologyAgentConfig` / :class:`ColliderAgentConfig` but
    targets simulation-study / inference research via Claude Code +
    stat_research_agent skills (stat-problem-formulator,
    stat-method-proposer, stat-experiment-designer, ...).

    The agent is plain CPU Python (numpy/scipy/pandas/sklearn/statsmodels)
    so there is no Magnus dependency — fields are kept for symmetry.
    """

    # Path to stat_research_agent repository (skills/agents live at the
    # repo ROOT, mirroring Biology-Agent's layout).
    stat_agent_dir: str = "external/agents/stat_research_agent"
    # Working directory for the statistics experiment workspace.
    working_dir: str = "stat_workspace"
    # Timeout for the full Claude Code session (seconds).
    timeout_sec: int = 1800  # 30 min — sim studies are usually fast
    # Claude Code binary (empty = auto-detect via PATH).
    claude_binary: str = ""
    # Extra CLI arguments passed to ``claude``.
    extra_args: tuple[str, ...] = ("--dangerously-skip-permissions",)
    # Whether to install skills/agents to ~/.claude before running.
    install_skills: bool = True
    # Max conversation turns for the Claude Code session.
    max_turns: int = 100
    # Magnus credentials kept for symmetry; unused by statistics today.
    magnus_address: str = ""
    magnus_token: str = ""


@dataclass(frozen=True)
class CodeAgentConfig:
    """Configuration for the advanced multi-phase code generation agent."""

    enabled: bool = True
    # Phase 1: Blueprint planning (deep implementation blueprint)
    architecture_planning: bool = True
    # Phase 2: Sequential file generation (one-by-one following blueprint)
    sequential_generation: bool = True
    # Phase 2.5: Hard validation gates (AST-based)
    hard_validation: bool = True
    hard_validation_max_repairs: int = 4
    # Phase 3: Execution-in-the-loop (run → parse error → fix)
    exec_fix_max_iterations: int = 3
    exec_fix_timeout_sec: int = 60
    # Phase 4: Solution tree search (off by default — higher cost)
    tree_search_enabled: bool = False
    tree_search_candidates: int = 3
    tree_search_max_depth: int = 2
    tree_search_eval_timeout_sec: int = 120
    # Phase 5: Multi-agent review dialog
    review_max_rounds: int = 2


@dataclass(frozen=True)
class OpenCodeConfig:
    """OpenCode 'Beast Mode' — external AI coding agent for complex experiments.

    Requires: npm i -g opencode-ai@latest
    """

    enabled: bool = True
    auto: bool = True  # Auto-trigger without user confirmation
    complexity_threshold: float = 0.2  # 0.0-1.0
    model: str = ""  # Empty = use llm.primary_model
    timeout_sec: int = 600  # Max seconds for opencode run
    max_retries: int = 1
    workspace_cleanup: bool = True


@dataclass(frozen=True)
class BenchmarkAgentConfig:
    """Configuration for the BenchmarkAgent multi-agent system."""

    enabled: bool = True
    # Surveyor
    enable_hf_search: bool = True
    max_hf_results: int = 10
    # Surveyor — web search
    enable_web_search: bool = True
    max_web_results: int = 5
    web_search_min_local: int = 3  # skip web search when local benchmarks >= this
    # Selector
    tier_limit: int = 2
    min_benchmarks: int = 1
    min_baselines: int = 2
    prefer_cached: bool = True
    # Orchestrator
    max_iterations: int = 2


@dataclass(frozen=True)
class FigureAgentConfig:
    """Configuration for the FigureAgent multi-agent system."""

    enabled: bool = True
    # Planner
    min_figures: int = 3
    max_figures: int = 8
    # Orchestrator
    max_iterations: int = 3  # max CodeGen→Renderer→Critic retry loops
    # Renderer security
    render_timeout_sec: int = 30
    use_docker: bool | None = None  # None = auto-detect, True/False to force
    docker_image: str = "researchclaw/experiment:latest"
    # Code generation output format
    output_format: str = "python"  # "python" (matplotlib) or "latex" (TikZ/PGFPlots)
    # Nano Banana (Gemini image generation)
    gemini_api_key: str = ""  # or set GEMINI_API_KEY / GOOGLE_API_KEY env var
    gemini_model: str = "gemini-2.5-flash-image"
    nano_banana_enabled: bool = True  # enable/disable Gemini image generation
    # Critic
    strict_mode: bool = False
    # Output
    dpi: int = 300


@dataclass(frozen=True)
class ExperimentRepairConfig:
    """Experiment repair loop — diagnose and fix failed experiments before paper writing.

    When enabled, after Stage 14 (result_analysis) the pipeline:
    1. Diagnoses experiment failures (missing deps, crashes, OOM, time guard, etc.)
    2. Assesses experiment quality (full_paper / preliminary_study / technical_report)
    3. If quality is insufficient, generates targeted repair prompts
    4. Re-runs experiment with fixes, up to ``max_cycles`` times
    5. Selects best results across all cycles for paper writing
    """

    enabled: bool = True
    max_cycles: int = 3
    min_completion_rate: float = 0.5  # At least 50% conditions must complete
    min_conditions: int = 2  # At least 2 conditions for a valid experiment
    use_opencode: bool = True  # Use OpenCode agent for repairs (vs LLM prompt)
    timeout_sec_per_cycle: int = 600  # Max time per repair cycle


@dataclass(frozen=True)
class DerivationRefineConfig:
    """Stage 13 (ITERATIVE_REFINE) repair loop for non-computational
    (``evidence_method: derived``) papers — the analogue of
    ``ExperimentRepairConfig`` for a paper with no code to re-run.

    When Stage 12's ``claim_schema.assess_derivation()`` flags a
    `baseline`/`ablation` claim as vacuous (declared but never actually
    depended on by any derivation step), Stage 13 re-derives up to
    ``max_cycles`` times, each attempt targeting only the still-vacuous
    premises, before accepting whatever remains. Historic-mode papers
    have no premise-dependency graph for this check to apply to, so this
    config has no effect there.
    """

    enabled: bool = True
    max_cycles: int = 5


@dataclass(frozen=True)
class CliAgentConfig:
    """CLI-based code generation backend for Stages 10 & 13.

    provider: "llm"          — use existing LLM chat API (default, backward-compatible)
              "claude_code"  — Claude Code CLI (``claude -p``)
              "codex"        — OpenAI Codex CLI (``codex exec``)

    Auth for claude_code: ANTHROPIC_AUTH_TOKEN + ANTHROPIC_BASE_URL env vars.
    Auth for codex:       OPENAI_API_KEY env var.
    """

    provider: str = "llm"
    binary_path: str = ""  # auto-detected via PATH if empty
    model: str = ""  # model override for the CLI agent
    max_budget_usd: float = 5.0
    timeout_sec: int = 600
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExperimentConfig:
    mode: str = "simulated"
    time_budget_sec: int = 300
    max_iterations: int = 10
    max_refine_duration_sec: int = 0  # 0 = auto (3× time_budget_sec)
    metric_key: str = "primary_metric"
    metric_direction: str = "minimize"
    keep_threshold: float = 0.0
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    docker: DockerSandboxConfig = field(default_factory=DockerSandboxConfig)
    agentic: AgenticConfig = field(default_factory=AgenticConfig)
    collider_agent: ColliderAgentConfig = field(default_factory=ColliderAgentConfig)
    biology_agent: BiologyAgentConfig = field(default_factory=BiologyAgentConfig)
    stat_agent: StatAgentConfig = field(default_factory=StatAgentConfig)
    ssh_remote: SshRemoteConfig = field(default_factory=SshRemoteConfig)
    colab_drive: ColabDriveConfig = field(default_factory=ColabDriveConfig)
    code_agent: CodeAgentConfig = field(default_factory=CodeAgentConfig)
    opencode: OpenCodeConfig = field(default_factory=OpenCodeConfig)
    benchmark_agent: BenchmarkAgentConfig = field(default_factory=BenchmarkAgentConfig)
    figure_agent: FigureAgentConfig = field(default_factory=FigureAgentConfig)
    repair: ExperimentRepairConfig = field(default_factory=ExperimentRepairConfig)
    derivation_refine: DerivationRefineConfig = field(default_factory=DerivationRefineConfig)
    cli_agent: CliAgentConfig = field(default_factory=CliAgentConfig)


@dataclass(frozen=True)
class MetaClawPRMConfig:
    """PRM quality gate settings for MetaClaw bridge."""

    enabled: bool = False
    api_base: str = ""
    api_key_env: str = ""
    api_key: str = ""
    model: str = "gpt-5.4"
    votes: int = 3
    temperature: float = 0.6
    gate_stages: tuple[int, ...] = (5, 9, 15, 20)


@dataclass(frozen=True)
class MetaClawLessonToSkillConfig:
    """Settings for converting lessons into MetaClaw skills."""

    enabled: bool = True
    min_severity: str = "warning"
    max_skills_per_run: int = 3


@dataclass(frozen=True)
class MetaClawBridgeConfig:
    """MetaClaw integration bridge configuration."""

    enabled: bool = False
    proxy_url: str = "http://localhost:30000"
    skills_dir: str = "~/.metaclaw/skills"
    fallback_url: str = ""
    fallback_api_key: str = ""
    prm: MetaClawPRMConfig = field(default_factory=MetaClawPRMConfig)
    lesson_to_skill: MetaClawLessonToSkillConfig = field(
        default_factory=MetaClawLessonToSkillConfig
    )


@dataclass(frozen=True)
class WebSearchConfig:
    """Configuration for web search and crawling capabilities."""

    enabled: bool = True
    tavily_api_key: str = ""
    tavily_api_key_env: str = "TAVILY_API_KEY"
    enable_scholar: bool = True
    enable_crawling: bool = True
    enable_pdf_extraction: bool = True
    max_web_results: int = 10
    max_scholar_results: int = 10
    max_crawl_urls: int = 5


@dataclass(frozen=True)
class ExportConfig:
    """Configuration for paper export and LaTeX generation."""

    target_conference: str = "neurips_2025"
    authors: str = "Anonymous"
    bib_file: str = "references"


@dataclass(frozen=True)
class PromptsConfig:
    """Configuration for prompt externalization.

    ``custom_file`` points at a YAML that can override whole stage templates.
    ``extra_prompts`` maps ``stage_name -> path|inline`` and is appended to
    the user prompt of that stage at render time (alongside evolution-overlay
    memory). Values are treated as file paths when the path exists on disk,
    otherwise as inline text. Useful for domain hints that don't warrant a
    full template override — e.g. extra physics-specific guidance for
    ``synthesis`` or ``paper_draft`` in an HEP run.
    """

    custom_file: str = ""  # Path to custom prompts YAML (empty = use defaults)
    extra_prompts: tuple[tuple[str, str], ...] = ()  # (stage_name, path_or_text)


# ── Agent B: Intelligence & Memory configs ────────────────────────


@dataclass(frozen=True)
class MemoryConfig:
    """Configuration for the persistent evolutionary memory system."""

    enabled: bool = True
    store_dir: str = ".researchclaw/memory"
    embedding_model: str = "text-embedding-3-small"
    max_entries_per_category: int = 500
    decay_half_life_days: int = 90
    confidence_threshold: float = 0.3
    inject_at_stages: tuple[int, ...] = (1, 9, 10, 17)


@dataclass(frozen=True)
class SkillsConfig:
    """Configuration for the dynamic skills library."""

    enabled: bool = True
    builtin_dir: str = ""  # empty = use package default
    custom_dirs: tuple[str, ...] = ()
    external_dirs: tuple[str, ...] = ()
    auto_match: bool = True
    max_skills_per_stage: int = 3
    fallback_matching: bool = True


@dataclass(frozen=True)
class KnowledgeGraphConfig:
    """Configuration for the research knowledge graph."""

    enabled: bool = False
    store_path: str = ".researchclaw/knowledge_graph"
    max_entities: int = 10000
    auto_update: bool = True


# ── Web platform configs (Agent A) ──────────────────────────────


@dataclass(frozen=True)
class ServerConfig:
    """Web server configuration."""

    enabled: bool = False
    host: str = "0.0.0.0"
    port: int = 8080
    cors_origins: tuple[str, ...] = ("*",)
    auth_token: str = ""  # empty = no authentication
    voice_enabled: bool = False
    whisper_model: str = "whisper-1"
    whisper_api_url: str = ""  # empty = use OpenAI default


@dataclass(frozen=True)
class DashboardConfig:
    """Dashboard configuration."""

    enabled: bool = True
    refresh_interval_sec: int = 5
    max_log_lines: int = 1000
    browser_notifications: bool = True


# ── Agent C: Infrastructure configs ────────────────────────────────


@dataclass(frozen=True)
class MultiProjectConfig:
    """C1: Multi-project parallel management."""

    enabled: bool = False
    projects_dir: str = ".researchclaw/projects"
    max_concurrent: int = 2
    shared_knowledge: bool = True


@dataclass(frozen=True)
class ServerEntryConfig:
    """Single compute server entry for C2."""

    name: str = ""
    host: str = ""
    server_type: str = "ssh"
    gpu: str = ""
    vram_gb: int = 0
    priority: int = 1
    cost_per_hour: float = 0.0
    scheduler: str = ""
    cloud_provider: str = ""


@dataclass(frozen=True)
class ServersConfig:
    """C2: Multi-server resource scheduling."""

    enabled: bool = False
    servers: tuple[ServerEntryConfig, ...] = ()
    prefer_free: bool = True
    failover: bool = True
    monitor_interval_sec: int = 60


@dataclass(frozen=True)
class MCPIntegrationConfig:
    """C3: MCP standardized integration."""

    server_enabled: bool = False
    server_port: int = 3000
    server_transport: str = "stdio"
    external_servers: tuple[dict, ...] = ()


@dataclass(frozen=True)
class OverleafConfig:
    """C4: Overleaf bidirectional sync."""

    enabled: bool = False
    git_url: str = ""
    branch: str = "main"
    auto_push: bool = True
    auto_pull: bool = False
    poll_interval_sec: int = 300


COPILOT_MODES = ("co-pilot", "auto-pilot", "zero-touch")


@dataclass(frozen=True)
class TrendsConfig:
    """D1: Research trend tracking."""

    enabled: bool = False
    domains: tuple[str, ...] = ()
    daily_digest: bool = True
    digest_time: str = "08:00"
    max_papers_per_day: int = 20
    trend_window_days: int = 30
    sources: tuple[str, ...] = ("arxiv", "semantic_scholar")


@dataclass(frozen=True)
class CoPilotConfig:
    """D2: Interactive co-pilot mode."""

    mode: str = "auto-pilot"
    pause_at_gates: bool = True
    pause_at_every_stage: bool = False
    feedback_timeout_sec: int = 3600
    allow_branching: bool = True
    max_branches: int = 3


@dataclass(frozen=True)
class QualityAssessorConfig:
    """D3: Paper quality assessor."""

    enabled: bool = True
    dimensions: tuple[str, ...] = (
        "novelty",
        "rigor",
        "clarity",
        "impact",
        "experiments",
    )
    venue_recommendation: bool = True
    score_history: bool = True


@dataclass(frozen=True)
class CalendarConfig:
    """D4: Conference deadline calendar."""

    enabled: bool = False
    target_venues: tuple[str, ...] = ()
    reminder_days_before: tuple[int, ...] = (30, 14, 7, 3, 1)
    auto_plan: bool = True


@dataclass(frozen=True)
class ResearchWebConfig:
    """Integration with a .rweb research-web file (multi-paper dependency DAG).

    When ``paper_id`` is set, runs for this config write to a stable
    ``<artifacts_dir>/<paper_id>/`` directory (instead of a timestamped one),
    so several papers can share one ``artifacts/`` root and interleave stages.
    When ``rweb_file`` is also set, the paper's attributes from the web are
    added to the problem-decomposition context.
    """

    rweb_file: str = ""
    paper_id: str = ""
    artifacts_dir: str = "artifacts"


@dataclass(frozen=True)
class RCConfig:
    project: ProjectConfig
    research: ResearchConfig
    runtime: RuntimeConfig
    notifications: NotificationsConfig
    knowledge_base: KnowledgeBaseConfig
    openclaw_bridge: OpenClawBridgeConfig
    llm: LlmConfig
    literature_search: LiteratureSearchConfig = field(
        default_factory=LiteratureSearchConfig
    )
    literature_filters: LiteratureFiltersConfig = field(
        default_factory=LiteratureFiltersConfig
    )
    security: SecurityConfig = field(default_factory=SecurityConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    prompts: PromptsConfig = field(default_factory=PromptsConfig)
    web_search: WebSearchConfig = field(default_factory=WebSearchConfig)
    metaclaw_bridge: MetaClawBridgeConfig = field(default_factory=MetaClawBridgeConfig)
    # Agent B: Intelligence & Memory
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    skills: SkillsConfig = field(default_factory=SkillsConfig)
    knowledge_graph: KnowledgeGraphConfig = field(default_factory=KnowledgeGraphConfig)
    # Agent C: Infrastructure
    multi_project: MultiProjectConfig = field(default_factory=MultiProjectConfig)
    compute_servers: ServersConfig = field(default_factory=ServersConfig)
    mcp: MCPIntegrationConfig = field(default_factory=MCPIntegrationConfig)
    overleaf: OverleafConfig = field(default_factory=OverleafConfig)
    # Agent A: Web platform
    server: ServerConfig = field(default_factory=ServerConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    # Agent D: Research Enhancement
    trends: TrendsConfig = field(default_factory=TrendsConfig)
    copilot: CoPilotConfig = field(default_factory=CoPilotConfig)
    quality_assessor: QualityAssessorConfig = field(
        default_factory=QualityAssessorConfig
    )
    calendar: CalendarConfig = field(default_factory=CalendarConfig)
    research_web: ResearchWebConfig = field(default_factory=ResearchWebConfig)
    # HITL Co-Pilot System
    hitl: object = field(default=None)  # HITLConfig (lazy import avoids circular dep)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        project_root: Path | None = None,
        check_paths: bool = True,
    ) -> RCConfig:
        result = validate_config(
            data, project_root=project_root, check_paths=check_paths
        )
        if not result.ok:
            raise ValueError("; ".join(result.errors))

        project = data["project"]
        research = data["research"]
        runtime = data["runtime"]
        notifications = data["notifications"]
        knowledge_base = data["knowledge_base"]
        bridge = data.get("openclaw_bridge") or {}
        llm = data["llm"]
        literature_search = data.get("literature_search") or {}
        literature_filters_data = data.get("literature_filters") or {}
        security = data.get("security") or {}
        experiment = data.get("experiment") or {}
        export = data.get("export") or {}
        prompts = data.get("prompts") or {}
        web_search = data.get("web_search") or {}
        metaclaw = data.get("metaclaw_bridge") or {}
        memory_data = data.get("memory") or {}
        skills_data = data.get("skills") or {}
        knowledge_graph_data = data.get("knowledge_graph") or {}
        multi_project = data.get("multi_project") or {}
        compute_servers = data.get("compute_servers") or {}
        mcp_data = data.get("mcp") or {}
        overleaf = data.get("overleaf") or {}
        server = data.get("server") or {}
        dashboard_data = data.get("dashboard") or {}
        trends_data = data.get("trends") or {}
        copilot_data = data.get("copilot") or {}
        quality_assessor_data = data.get("quality_assessor") or {}
        calendar_data = data.get("calendar") or {}
        research_web_data = data.get("research_web") or {}
        hitl_data = data.get("hitl") or {}

        return cls(
            project=ProjectConfig(
                name=project["name"],
                mode=project.get("mode", "docs-first"),
                profile=str(project.get("profile", "") or ""),
            ),
            research=ResearchConfig(
                topic=research["topic"],
                domains=tuple(research.get("domains") or ()),
                daily_paper_count=int(research.get("daily_paper_count", 0)),
                quality_threshold=float(research.get("quality_threshold", 0.0)),
                graceful_degradation=bool(research.get("graceful_degradation", True)),
            ),
            runtime=RuntimeConfig(
                timezone=runtime["timezone"],
                max_parallel_tasks=int(runtime.get("max_parallel_tasks", 1)),
                approval_timeout_hours=int(runtime.get("approval_timeout_hours", 12)),
                retry_limit=int(runtime.get("retry_limit", 0)),
            ),
            notifications=NotificationsConfig(
                channel=notifications["channel"],
                target=notifications.get("target", ""),
                on_stage_start=bool(notifications.get("on_stage_start", False)),
                on_stage_fail=bool(notifications.get("on_stage_fail", False)),
                on_gate_required=bool(notifications.get("on_gate_required", True)),
            ),
            knowledge_base=KnowledgeBaseConfig(
                backend=knowledge_base.get("backend", "markdown"),
                root=knowledge_base["root"],
                obsidian_vault=knowledge_base.get("obsidian_vault", ""),
            ),
            openclaw_bridge=OpenClawBridgeConfig(
                use_cron=bool(bridge.get("use_cron", False)),
                use_message=bool(bridge.get("use_message", False)),
                use_memory=bool(bridge.get("use_memory", False)),
                use_sessions_spawn=bool(bridge.get("use_sessions_spawn", False)),
                use_web_fetch=bool(bridge.get("use_web_fetch", False)),
                use_browser=bool(bridge.get("use_browser", False)),
            ),
            llm=_parse_llm_config(llm),
            literature_search=_parse_literature_search_config(literature_search),
            literature_filters=_parse_literature_filters_config(
                literature_filters_data
            ),
            security=SecurityConfig(
                hitl_required_stages=tuple(
                    int(s) for s in security.get("hitl_required_stages", (5, 9, 20))
                ),
                allow_publish_without_approval=bool(
                    security.get("allow_publish_without_approval", False)
                ),
                redact_sensitive_logs=bool(security.get("redact_sensitive_logs", True)),
            ),
            experiment=_parse_experiment_config(experiment),
            export=ExportConfig(
                target_conference=export.get("target_conference", "neurips_2025"),
                authors=export.get("authors", "Anonymous"),
                bib_file=export.get("bib_file", "references"),
            ),
            prompts=PromptsConfig(
                custom_file=prompts.get("custom_file", ""),
                extra_prompts=tuple(
                    (str(stage), str(value))
                    for stage, value in (prompts.get("extra_prompts") or {}).items()
                    if str(stage).strip() and str(value).strip()
                ),
            ),
            web_search=WebSearchConfig(
                enabled=bool(web_search.get("enabled", True)),
                tavily_api_key=str(web_search.get("tavily_api_key", "")),
                tavily_api_key_env=str(
                    web_search.get("tavily_api_key_env", "TAVILY_API_KEY")
                ),
                enable_scholar=bool(web_search.get("enable_scholar", True)),
                enable_crawling=bool(web_search.get("enable_crawling", True)),
                enable_pdf_extraction=bool(
                    web_search.get("enable_pdf_extraction", True)
                ),
                max_web_results=int(web_search.get("max_web_results", 10)),
                max_scholar_results=int(web_search.get("max_scholar_results", 10)),
                max_crawl_urls=int(web_search.get("max_crawl_urls", 5)),
            ),
            metaclaw_bridge=_parse_metaclaw_bridge_config(metaclaw),
            memory=_parse_memory_config(memory_data),
            skills=_parse_skills_config(skills_data),
            knowledge_graph=_parse_knowledge_graph_config(knowledge_graph_data),
            multi_project=_parse_multi_project_config(multi_project),
            compute_servers=_parse_servers_config(compute_servers),
            mcp=_parse_mcp_config(mcp_data),
            overleaf=_parse_overleaf_config(overleaf),
            server=_parse_server_config(server),
            dashboard=_parse_dashboard_config(dashboard_data),
            trends=_parse_trends_config(trends_data),
            copilot=_parse_copilot_config(copilot_data),
            quality_assessor=_parse_quality_assessor_config(quality_assessor_data),
            calendar=_parse_calendar_config(calendar_data),
            research_web=_parse_research_web_config(research_web_data),
            hitl=_parse_hitl_config(hitl_data),
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        project_root: str | Path | None = None,
        check_paths: bool = True,
        profile_override: str | None = None,
    ) -> RCConfig:
        config_path = Path(path).expanduser().resolve()
        with config_path.open(encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        if not isinstance(data, dict):
            raise ValueError(
                f"Config root must be a mapping, got {type(data).__name__}. "
                f"Check that {config_path} is valid YAML."
            )

        # Profile-driven deployment: if a domain profile is named (via
        # ``project.profile:`` or --profile), let its deployment defaults fill
        # gaps in the config dict. The user's config.yaml always wins; the
        # profile only supplies keys the user left unset.
        profile_id = profile_override
        if not profile_id:
            proj_section = data.get("project") or {}
            if isinstance(proj_section, dict):
                profile_id = proj_section.get("profile") or None
        if profile_id:
            try:
                from researchclaw.domains.deploy import apply_profile_defaults

                data = apply_profile_defaults(data, str(profile_id).strip())
                project_section = data.get("project")
                if not isinstance(project_section, dict):
                    project_section = {}
                project_section["profile"] = str(profile_id).strip()
                data["project"] = project_section
            except FileNotFoundError as exc:
                import logging as _cfg_log

                _cfg_log.getLogger(__name__).warning(
                    "Profile '%s' not found — continuing without deployment defaults: %s",
                    profile_id,
                    exc,
                )

        resolved_root = (
            Path(project_root).expanduser().resolve()
            if project_root
            else config_path.parent
        )
        return cls.from_dict(data, project_root=resolved_root, check_paths=check_paths)


def _check_rweb_paper(
    data: dict[str, Any],
    paper_id: str,
    project_root: Path | None,
    errors: list[str],
    warnings: list[str],
) -> None:
    """Parse and validate ``research_web.rweb_file`` and require that
    *paper_id* is a paper in it. Without this check a typo only shows up as
    an empty web context and zero literature neighbors."""
    rweb_file = _get_by_path(data, "research_web.rweb_file")
    if _is_blank(rweb_file):
        return
    path = Path(str(rweb_file))
    if not path.is_absolute() and project_root is not None and not path.exists():
        path = project_root / path
    if not path.is_file():
        warnings.append(f"research_web.rweb_file not found: {rweb_file}")
        return
    from researchclaw.research_web import load as rweb_load
    from researchclaw.research_web import validate as rweb_validate

    try:
        web = rweb_load(str(path))
    except Exception as exc:  # noqa: BLE001 -- any parse failure is a config error
        errors.append(f"research_web.rweb_file {rweb_file!r} does not parse: {exc}")
        return
    for err in rweb_validate(web):
        errors.append(f"research_web.rweb_file {rweb_file!r}: {err}")
    if paper_id not in web.papers:
        errors.append(
            f"research_web.paper_id {paper_id!r} is not a paper in {rweb_file!r} "
            f"(known: {', '.join(sorted(web.papers)) or 'none'})"
        )


def validate_config(
    data: dict[str, Any],
    *,
    project_root: Path | None = None,
    check_paths: bool = True,
) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []

    llm_provider = _get_by_path(data, "llm.provider")
    for key in REQUIRED_FIELDS:
        # ACP, Ollama and claude_cli don't need api_key_env (local/keyless)
        if llm_provider in ("acp", "ollama", "claude_cli") and key == "llm.api_key_env":
            continue
        if llm_provider in ("acp", "claude_cli") and key == "llm.base_url":
            continue
        value = _get_by_path(data, key)
        if _is_blank(value):
            errors.append(f"Missing required field: {key}")

    project_mode = _get_by_path(data, "project.mode")
    if not _is_blank(project_mode) and project_mode not in PROJECT_MODES:
        errors.append(f"Invalid project.mode: {project_mode}")

    kb_backend = _get_by_path(data, "knowledge_base.backend")
    if not _is_blank(kb_backend) and kb_backend not in KB_BACKENDS:
        errors.append(f"Invalid knowledge_base.backend: {kb_backend}")

    paper_id = _get_by_path(data, "research_web.paper_id")
    if not _is_blank(paper_id):
        # It becomes a directory name under research_web.artifacts_dir, next
        # to the shared "sources/" cache.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", str(paper_id)):
            errors.append(
                f"Invalid research_web.paper_id: {paper_id!r} (use letters, "
                "digits, '-' and '_'; it is used as a directory name)"
            )
        elif str(paper_id).lower() == "sources":
            errors.append(
                "Invalid research_web.paper_id: 'sources' is reserved for the "
                "shared source cache directory"
            )
        else:
            _check_rweb_paper(data, str(paper_id), project_root, errors, warnings)

    llm_wire_api = _get_by_path(data, "llm.wire_api")
    if not _is_blank(llm_wire_api) and llm_wire_api not in (
        "chat_completions",
        "responses",
    ):
        errors.append(f"Invalid llm.wire_api: {llm_wire_api}")

    hitl_required_stages = _get_by_path(data, "security.hitl_required_stages")
    if hitl_required_stages is not None:
        if not isinstance(hitl_required_stages, list):
            errors.append("security.hitl_required_stages must be a list")
        else:
            for stage in hitl_required_stages:
                if not isinstance(stage, int) or not 1 <= stage <= 23:
                    errors.append(
                        f"Invalid security.hitl_required_stages entry: {stage}"
                    )

    exp_mode = _get_by_path(data, "experiment.mode")
    if not _is_blank(exp_mode) and exp_mode not in EXPERIMENT_MODES:
        errors.append(f"Invalid experiment.mode: {exp_mode}")

    exp_direction = _get_by_path(data, "experiment.metric_direction")
    if not _is_blank(exp_direction) and exp_direction not in ("minimize", "maximize"):
        errors.append(f"Invalid experiment.metric_direction: {exp_direction}")

    cli_agent_provider = _get_by_path(data, "experiment.cli_agent.provider")
    if (
        not _is_blank(cli_agent_provider)
        and cli_agent_provider not in CLI_AGENT_PROVIDERS
    ):
        errors.append(f"Invalid experiment.cli_agent.provider: {cli_agent_provider}")

    topic_for_signal = _get_by_path(data, "research.topic")
    profile_for_signal = _get_by_path(data, "project.profile")
    if not _is_blank(topic_for_signal) and _is_blank(profile_for_signal):
        from researchclaw.domains.detector import philosophy_topic_signal

        hits = philosophy_topic_signal(str(topic_for_signal))
        if hits:
            warnings.append(
                f"Topic looks philosophy-flavored ({', '.join(hits[:3])}) but "
                "project.profile is unset. Philosophy/theory topics are not "
                'auto-detected — set project.profile: "theory" explicitly if '
                "this is a philosophy paper, or the pipeline will silently "
                "fall back to a computational profile."
            )

    kb_root_raw = _get_by_path(data, "knowledge_base.root")
    if check_paths and not _is_blank(kb_root_raw) and project_root is not None:
        kb_root = project_root / str(kb_root_raw)
        if not kb_root.exists():
            errors.append(f"Missing path: {kb_root}")
        else:
            for subdir in KB_SUBDIRS:
                candidate = kb_root / subdir
                if not candidate.exists():
                    warnings.append(f"Missing recommended kb subdir: {candidate}")

    return ValidationResult(
        ok=not errors, errors=tuple(errors), warnings=tuple(warnings)
    )


def _parse_stage_pairs(
    raw: Any, *, lower_value: bool = False
) -> tuple[tuple[str, str], ...]:
    """Normalize a ``{stage: value}`` mapping (or ``[[stage, value], ...]``)
    into ``((lowercased stage, value), ...)``, dropping blank entries."""
    items = raw.items() if isinstance(raw, dict) else (raw or ())
    pairs: list[tuple[str, str]] = []
    for item in items:
        if len(item) != 2:
            continue
        name, value = str(item[0]).strip().lower(), str(item[1]).strip()
        if lower_value:
            value = value.lower()
        if name and value:
            pairs.append((name, value))
    return tuple(pairs)


def _parse_llm_config(data: dict[str, Any]) -> LlmConfig:
    acp_data = data.get("acp") or {}
    cli_data = data.get("claude_cli") or {}
    stage_models_pairs = _parse_stage_pairs(data.get("stage_models"))
    stage_output_styles_pairs = _parse_stage_pairs(cli_data.get("stage_output_styles"))
    stage_effort_pairs = _parse_stage_pairs(data.get("stage_effort"), lower_value=True)
    return LlmConfig(
        provider=data.get("provider", "openai-compatible"),
        base_url=data.get("base_url", ""),
        wire_api=data.get("wire_api", "chat_completions"),
        api_key_env=data.get("api_key_env", ""),
        api_key=data.get("api_key", ""),
        primary_model=data.get("primary_model", ""),
        fallback_models=tuple(data.get("fallback_models") or ()),
        stage_models=stage_models_pairs,
        stage_output_styles=stage_output_styles_pairs,
        reasoning_effort=str(data.get("reasoning_effort", "") or "").strip().lower(),
        stage_effort=stage_effort_pairs,
        s2_api_key=data.get("s2_api_key", ""),
        notes=data.get("notes", ""),
        timeout_sec=_safe_int(data.get("timeout_sec"), 600),
        reviewer_model=data.get("reviewer_model", ""),
        reviewer_provider=data.get("reviewer_provider", ""),
        reviewer_base_url=data.get("reviewer_base_url", ""),
        reviewer_api_key=data.get("reviewer_api_key", ""),
        reviewer_api_key_env=data.get("reviewer_api_key_env", ""),
        debate_enabled=bool(data.get("debate_enabled", False)),
        debate_rounds=_safe_int(data.get("debate_rounds"), 1),
        tournament_enabled=bool(data.get("tournament_enabled", False)),
        tournament_candidates=_safe_int(data.get("tournament_candidates"), 3),
        acp=AcpConfig(
            agent=acp_data.get("agent", "claude"),
            cwd=acp_data.get("cwd", "."),
            acpx_command=acp_data.get("acpx_command", ""),
            session_name=acp_data.get("session_name", "researchclaw"),
            timeout_sec=int(acp_data.get("timeout_sec", 1800)),
            max_turns=_safe_int(acp_data.get("max_turns"), 1),
        ),
        claude_cli=ClaudeCliConfig(
            binary=str(cli_data.get("binary", "claude")),
            session_id=str(cli_data.get("session_id", "researchclaw")),
            extra_args=tuple(cli_data.get("extra_args") or ()),
            allowed_tools=str(cli_data.get("allowed_tools", "")),
            timeout_sec=int(cli_data.get("timeout_sec", 1800)),
            max_budget_usd=float(cli_data.get("max_budget_usd") or 0.0),
            output_format=str(cli_data.get("output_format", "text")),
            auto_compact_granularity=str(
                cli_data.get("auto_compact_granularity", "stage")
            ).lower(),
            cwd=str(cli_data.get("cwd", "")),
            output_style=str(cli_data.get("output_style", "default")),
            safeguard_fallback_model=str(
                cli_data.get("safeguard_fallback_model", "claude-opus-5-5") or ""
            ),
        ),
    )


_FETCH_FULL_TEXT_MODES = ("auto", "always", "never")


def _parse_fetch_full_text(value: Any) -> str:
    """Normalize ``fetch_full_text``; YAML booleans map to always/never."""
    if value is True:
        return "always"
    if value is False:
        return "never"
    text = str(value or "auto").strip().lower()
    return text if text in _FETCH_FULL_TEXT_MODES else "auto"


def _parse_literature_filters_config(
    data: dict[str, Any],
) -> LiteratureFiltersConfig:
    d = LiteratureFiltersConfig()
    max_cites = data.get("max_citation_count")
    return LiteratureFiltersConfig(
        openalex_concept_ids=tuple(
            str(c) for c in (data.get("openalex_concept_ids") or ())
        ),
        max_citation_count=int(max_cites) if max_cites is not None else None,
        require_abstract=bool(data.get("require_abstract", d.require_abstract)),
        seed_file=str(data.get("seed_file") or ""),
        preserve_seeds=bool(data.get("preserve_seeds", d.preserve_seeds)),
        enable_cross_paper_seeding=bool(
            data.get("enable_cross_paper_seeding", d.enable_cross_paper_seeding)
        ),
        fetch_full_text=_parse_fetch_full_text(
            data.get("fetch_full_text", d.fetch_full_text)
        ),
        fetch_full_text_budget_sec=max(
            1,
            _safe_int(
                data.get("fetch_full_text_budget_sec"),
                d.fetch_full_text_budget_sec,
            ),
        ),
        max_backfill_fraction=float(
            data.get("max_backfill_fraction", d.max_backfill_fraction)
        ),
        pool_reincorporation_min_relevance=float(
            data.get(
                "pool_reincorporation_min_relevance",
                d.pool_reincorporation_min_relevance,
            )
        ),
    )


def _parse_literature_search_config(data: dict[str, Any]) -> LiteratureSearchConfig:
    if not data:
        return LiteratureSearchConfig()

    sources_raw = data.get("sources", LiteratureSearchConfig.sources)
    if isinstance(sources_raw, str):
        sources = tuple(
            source.strip()
            for source in sources_raw.split(",")
            if source.strip()
        )
    else:
        sources = tuple(str(source) for source in (sources_raw or ()))
    if not sources:
        sources = LiteratureSearchConfig.sources

    return LiteratureSearchConfig(
        sources=sources,
        max_results_per_query=max(
            1,
            _safe_int(
                data.get("max_results_per_query"),
                LiteratureSearchConfig.max_results_per_query,
            ),
        ),
        inter_query_delay_sec=max(
            0.0,
            _safe_float(
                data.get("inter_query_delay_sec"),
                LiteratureSearchConfig.inter_query_delay_sec,
            ),
        ),
        openalex_email=str(
            data.get("openalex_email", LiteratureSearchConfig.openalex_email)
        ),
        openalex_api_key=str(data.get("openalex_api_key", "")),
        openalex_api_key_env=str(
            data.get(
                "openalex_api_key_env",
                LiteratureSearchConfig.openalex_api_key_env,
            )
        ),
        s2_api_key=str(data.get("s2_api_key", "")),
        s2_api_key_env=str(
            data.get("s2_api_key_env", LiteratureSearchConfig.s2_api_key_env)
        ),
    )


def _parse_agentic_config(data: dict[str, Any]) -> AgenticConfig:
    if not data:
        return AgenticConfig()
    return AgenticConfig(
        image=data.get("image", "researchclaw/experiment:latest"),
        agent_cli=data.get("agent_cli", "claude"),
        agent_install_cmd=data.get(
            "agent_install_cmd", "npm install -g @anthropic-ai/claude-code"
        ),
        network_policy=data.get("network_policy", "full"),
        timeout_sec=int(data.get("timeout_sec", 1800)),
        memory_limit_mb=int(data.get("memory_limit_mb", 8192)),
        gpu_enabled=bool(data.get("gpu_enabled", False)),
        mount_skills=bool(data.get("mount_skills", True)),
        allow_shell_commands=bool(data.get("allow_shell_commands", True)),
        max_turns=int(data.get("max_turns", 50)),
    )


def _parse_collider_agent_config(data: dict[str, Any]) -> ColliderAgentConfig:
    if not data:
        return ColliderAgentConfig()
    extra_raw = data.get("extra_args", ("--dangerously-skip-permissions",))
    if isinstance(extra_raw, str):
        extra_raw = [extra_raw]
    return ColliderAgentConfig(
        collider_agent_dir=data.get("collider_agent_dir", "external/agents/ColliderAgent"),
        working_dir=data.get("working_dir", "collider_workspace"),
        timeout_sec=_safe_int(data.get("timeout_sec"), 7200),
        claude_binary=data.get("claude_binary", ""),
        extra_args=tuple(extra_raw),
        install_skills=bool(data.get("install_skills", True)),
        max_turns=_safe_int(data.get("max_turns"), 150),
        magnus_address=data.get("magnus_address", ""),
        magnus_token=data.get("magnus_token", ""),
    )


def _parse_biology_agent_config(data: dict[str, Any]) -> BiologyAgentConfig:
    if not data:
        return BiologyAgentConfig()
    extra_raw = data.get("extra_args", ("--dangerously-skip-permissions",))
    if isinstance(extra_raw, str):
        extra_raw = [extra_raw]
    return BiologyAgentConfig(
        biology_agent_dir=data.get("biology_agent_dir", "external/agents/Biology-Agent"),
        working_dir=data.get("working_dir", "biology_workspace"),
        timeout_sec=_safe_int(data.get("timeout_sec"), 3600),
        claude_binary=data.get("claude_binary", ""),
        extra_args=tuple(extra_raw),
        install_skills=bool(data.get("install_skills", True)),
        max_turns=_safe_int(data.get("max_turns"), 100),
        magnus_address=data.get("magnus_address", ""),
        magnus_token=data.get("magnus_token", ""),
    )


def _parse_stat_agent_config(data: dict[str, Any]) -> StatAgentConfig:
    if not data:
        return StatAgentConfig()
    extra_raw = data.get("extra_args", ("--dangerously-skip-permissions",))
    if isinstance(extra_raw, str):
        extra_raw = [extra_raw]
    return StatAgentConfig(
        stat_agent_dir=data.get("stat_agent_dir", "external/agents/stat_research_agent"),
        working_dir=data.get("working_dir", "stat_workspace"),
        timeout_sec=_safe_int(data.get("timeout_sec"), 1800),
        claude_binary=data.get("claude_binary", ""),
        extra_args=tuple(extra_raw),
        install_skills=bool(data.get("install_skills", True)),
        max_turns=_safe_int(data.get("max_turns"), 100),
        magnus_address=data.get("magnus_address", ""),
        magnus_token=data.get("magnus_token", ""),
    )


def _parse_experiment_config(data: dict[str, Any]) -> ExperimentConfig:
    sandbox_data = data.get("sandbox") or {}
    docker_data = data.get("docker") or {}
    ssh_data = data.get("ssh_remote") or {}
    colab_data = data.get("colab_drive") or {}
    return ExperimentConfig(
        mode=data.get("mode", "simulated"),
        time_budget_sec=_safe_int(data.get("time_budget_sec"), 300),
        max_iterations=_safe_int(data.get("max_iterations"), 10),
        max_refine_duration_sec=_safe_int(data.get("max_refine_duration_sec"), 0),
        metric_key=data.get("metric_key", "primary_metric"),
        metric_direction=data.get("metric_direction", "minimize"),
        keep_threshold=_safe_float(data.get("keep_threshold"), 0.0),
        sandbox=SandboxConfig(
            python_path=sandbox_data.get("python_path", DEFAULT_PYTHON_PATH),
            gpu_required=bool(sandbox_data.get("gpu_required", False)),
            allowed_imports=tuple(
                sandbox_data.get("allowed_imports", SandboxConfig.allowed_imports)
            ),
            max_memory_mb=_safe_int(sandbox_data.get("max_memory_mb"), 4096),
        ),
        docker=DockerSandboxConfig(
            image=docker_data.get("image", "researchclaw/experiment:latest"),
            gpu_enabled=bool(docker_data.get("gpu_enabled", True)),
            gpu_device_ids=tuple(int(g) for g in docker_data.get("gpu_device_ids", ())),
            memory_limit_mb=_safe_int(docker_data.get("memory_limit_mb"), 8192),
            network_policy=_validate_network_policy(
                docker_data.get("network_policy", "setup_only"),
            ),
            pip_pre_install=tuple(docker_data.get("pip_pre_install", ())),
            auto_install_deps=bool(docker_data.get("auto_install_deps", True)),
            shm_size_mb=_safe_int(docker_data.get("shm_size_mb"), 2048),
            container_python=docker_data.get("container_python", "/usr/bin/python3"),
            keep_containers=bool(docker_data.get("keep_containers", False)),
        ),
        ssh_remote=SshRemoteConfig(
            host=ssh_data.get("host", ""),
            user=ssh_data.get("user", ""),
            port=_safe_int(ssh_data.get("port"), 22),
            key_path=ssh_data.get("key_path", ""),
            gpu_ids=tuple(int(g) for g in ssh_data.get("gpu_ids", ())),
            remote_workdir=ssh_data.get(
                "remote_workdir", "/tmp/researchclaw_experiments"
            ),
            remote_python=ssh_data.get("remote_python", "python3"),
            setup_commands=tuple(ssh_data.get("setup_commands") or ()),
            use_docker=bool(ssh_data.get("use_docker", False)),
            docker_image=ssh_data.get("docker_image", "researchclaw/experiment:latest"),
            docker_network_policy=_validate_network_policy(
                ssh_data.get("docker_network_policy", "none"),
            ),
            docker_memory_limit_mb=_safe_int(
                ssh_data.get("docker_memory_limit_mb"), 8192
            ),
            docker_shm_size_mb=_safe_int(ssh_data.get("docker_shm_size_mb"), 2048),
            timeout_sec=_safe_int(ssh_data.get("timeout_sec"), 600),
            scp_timeout_sec=_safe_int(ssh_data.get("scp_timeout_sec"), 300),
            setup_timeout_sec=_safe_int(ssh_data.get("setup_timeout_sec"), 300),
        ),
        colab_drive=ColabDriveConfig(
            drive_root=colab_data.get("drive_root", ""),
            poll_interval_sec=_safe_int(colab_data.get("poll_interval_sec"), 30),
            timeout_sec=_safe_int(colab_data.get("timeout_sec"), 3600),
            setup_script=colab_data.get("setup_script", ""),
        ),
        agentic=_parse_agentic_config(data.get("agentic") or {}),
        collider_agent=_parse_collider_agent_config(data.get("collider_agent") or {}),
        biology_agent=_parse_biology_agent_config(data.get("biology_agent") or {}),
        stat_agent=_parse_stat_agent_config(data.get("stat_agent") or {}),
        code_agent=_parse_code_agent_config(data.get("code_agent") or {}),
        opencode=_parse_opencode_config(data.get("opencode") or {}),
        benchmark_agent=_parse_benchmark_agent_config(
            data.get("benchmark_agent") or {}
        ),
        figure_agent=_parse_figure_agent_config(data.get("figure_agent") or {}),
        repair=_parse_experiment_repair_config(data.get("repair") or {}),
        derivation_refine=_parse_derivation_refine_config(data.get("derivation_refine") or {}),
        cli_agent=_parse_cli_agent_config(data.get("cli_agent") or {}),
    )


def _parse_benchmark_agent_config(data: dict[str, Any]) -> BenchmarkAgentConfig:
    if not data:
        return BenchmarkAgentConfig()
    return BenchmarkAgentConfig(
        enabled=bool(data.get("enabled", True)),
        enable_hf_search=bool(data.get("enable_hf_search", True)),
        max_hf_results=_safe_int(data.get("max_hf_results"), 10),
        enable_web_search=bool(data.get("enable_web_search", True)),
        max_web_results=_safe_int(data.get("max_web_results"), 5),
        web_search_min_local=_safe_int(data.get("web_search_min_local"), 3),
        tier_limit=_safe_int(data.get("tier_limit"), 2),
        min_benchmarks=_safe_int(data.get("min_benchmarks"), 1),
        min_baselines=_safe_int(data.get("min_baselines"), 2),
        prefer_cached=bool(data.get("prefer_cached", True)),
        max_iterations=_safe_int(data.get("max_iterations"), 2),
    )


def _parse_figure_agent_config(data: dict[str, Any]) -> FigureAgentConfig:
    if not data:
        return FigureAgentConfig()
    use_docker_raw = data.get("use_docker", None)
    return FigureAgentConfig(
        enabled=bool(data.get("enabled", True)),
        min_figures=_safe_int(data.get("min_figures"), 3),
        max_figures=_safe_int(data.get("max_figures"), 8),
        max_iterations=_safe_int(data.get("max_iterations"), 3),
        render_timeout_sec=_safe_int(data.get("render_timeout_sec"), 30),
        use_docker=(None if use_docker_raw is None else bool(use_docker_raw)),
        docker_image=data.get("docker_image", "researchclaw/experiment:latest"),
        output_format=data.get("output_format", "python"),
        gemini_api_key=data.get("gemini_api_key", ""),
        gemini_model=data.get("gemini_model", "gemini-2.5-flash-image"),
        nano_banana_enabled=bool(data.get("nano_banana_enabled", True)),
        strict_mode=bool(data.get("strict_mode", False)),
        dpi=_safe_int(data.get("dpi"), 300),
    )


def _parse_experiment_repair_config(data: dict[str, Any]) -> ExperimentRepairConfig:
    if not data:
        return ExperimentRepairConfig()
    return ExperimentRepairConfig(
        enabled=bool(data.get("enabled", True)),
        max_cycles=_safe_int(data.get("max_cycles"), 3),
        min_completion_rate=_safe_float(data.get("min_completion_rate"), 0.5),
        min_conditions=_safe_int(data.get("min_conditions"), 2),
        use_opencode=bool(data.get("use_opencode", True)),
        timeout_sec_per_cycle=_safe_int(data.get("timeout_sec_per_cycle"), 600),
    )


def _parse_derivation_refine_config(data: dict[str, Any]) -> DerivationRefineConfig:
    if not data:
        return DerivationRefineConfig()
    return DerivationRefineConfig(
        enabled=bool(data.get("enabled", True)),
        max_cycles=_safe_int(data.get("max_cycles"), 5),
    )


def _parse_cli_agent_config(data: dict[str, Any]) -> CliAgentConfig:
    if not data:
        return CliAgentConfig()
    return CliAgentConfig(
        provider=data.get("provider", "llm"),
        binary_path=data.get("binary_path", ""),
        model=data.get("model", ""),
        max_budget_usd=_safe_float(data.get("max_budget_usd"), 5.0),
        timeout_sec=_safe_int(data.get("timeout_sec"), 600),
        extra_args=tuple(data.get("extra_args") or ()),
    )


def _parse_code_agent_config(data: dict[str, Any]) -> CodeAgentConfig:
    if not data:
        return CodeAgentConfig()
    return CodeAgentConfig(
        enabled=bool(data.get("enabled", True)),
        architecture_planning=bool(data.get("architecture_planning", True)),
        sequential_generation=bool(data.get("sequential_generation", True)),
        hard_validation=bool(data.get("hard_validation", True)),
        hard_validation_max_repairs=_safe_int(
            data.get("hard_validation_max_repairs"), 4
        ),
        exec_fix_max_iterations=_safe_int(data.get("exec_fix_max_iterations"), 3),
        exec_fix_timeout_sec=_safe_int(data.get("exec_fix_timeout_sec"), 60),
        tree_search_enabled=bool(data.get("tree_search_enabled", False)),
        tree_search_candidates=_safe_int(data.get("tree_search_candidates"), 3),
        tree_search_max_depth=_safe_int(data.get("tree_search_max_depth"), 2),
        tree_search_eval_timeout_sec=_safe_int(
            data.get("tree_search_eval_timeout_sec"), 120
        ),
        review_max_rounds=_safe_int(data.get("review_max_rounds"), 2),
    )


def _parse_opencode_config(data: dict[str, Any]) -> OpenCodeConfig:
    if not data:
        return OpenCodeConfig()
    return OpenCodeConfig(
        enabled=bool(data.get("enabled", True)),
        auto=bool(data.get("auto", True)),
        complexity_threshold=_safe_float(data.get("complexity_threshold"), 0.2),
        model=str(data.get("model", "")),
        timeout_sec=_safe_int(data.get("timeout_sec"), 600),
        max_retries=_safe_int(data.get("max_retries"), 1),
        workspace_cleanup=bool(data.get("workspace_cleanup", True)),
    )


def _parse_metaclaw_bridge_config(data: dict[str, Any]) -> MetaClawBridgeConfig:
    prm_data = data.get("prm") or {}
    l2s_data = data.get("lesson_to_skill") or {}
    return MetaClawBridgeConfig(
        enabled=bool(data.get("enabled", False)),
        proxy_url=data.get("proxy_url", "http://localhost:30000"),
        skills_dir=data.get("skills_dir", "~/.metaclaw/skills"),
        fallback_url=data.get("fallback_url", ""),
        fallback_api_key=data.get("fallback_api_key", ""),
        prm=MetaClawPRMConfig(
            enabled=bool(prm_data.get("enabled", False)),
            api_base=prm_data.get("api_base", ""),
            api_key_env=prm_data.get("api_key_env", ""),
            api_key=prm_data.get("api_key", ""),
            model=prm_data.get("model", "gpt-5.4"),
            votes=_safe_int(prm_data.get("votes"), 3),
            temperature=_safe_float(prm_data.get("temperature"), 0.6),
            gate_stages=tuple(
                int(s) for s in prm_data.get("gate_stages", (5, 9, 15, 20))
            ),
        ),
        lesson_to_skill=MetaClawLessonToSkillConfig(
            enabled=bool(l2s_data.get("enabled", True)),
            min_severity=l2s_data.get("min_severity", "warning"),
            max_skills_per_run=_safe_int(l2s_data.get("max_skills_per_run"), 3),
        ),
    )


def _parse_memory_config(data: dict[str, Any]) -> MemoryConfig:
    if not data:
        return MemoryConfig()
    stages = data.get("inject_at_stages", (1, 9, 10, 17))
    return MemoryConfig(
        enabled=bool(data.get("enabled", True)),
        store_dir=str(data.get("store_dir", ".researchclaw/memory")),
        embedding_model=str(data.get("embedding_model", "text-embedding-3-small")),
        max_entries_per_category=int(data.get("max_entries_per_category", 500)),
        decay_half_life_days=int(data.get("decay_half_life_days", 90)),
        confidence_threshold=float(data.get("confidence_threshold", 0.3)),
        inject_at_stages=tuple(int(s) for s in stages),
    )


def _parse_skills_config(data: dict[str, Any]) -> SkillsConfig:
    if not data:
        return SkillsConfig()
    return SkillsConfig(
        enabled=bool(data.get("enabled", True)),
        builtin_dir=str(data.get("builtin_dir", "")),
        custom_dirs=tuple(str(d) for d in (data.get("custom_dirs") or ())),
        external_dirs=tuple(str(d) for d in (data.get("external_dirs") or ())),
        auto_match=bool(data.get("auto_match", True)),
        max_skills_per_stage=int(data.get("max_skills_per_stage", 3)),
        fallback_matching=bool(data.get("fallback_matching", True)),
    )


def _parse_knowledge_graph_config(data: dict[str, Any]) -> KnowledgeGraphConfig:
    if not data:
        return KnowledgeGraphConfig()
    return KnowledgeGraphConfig(
        enabled=bool(data.get("enabled", False)),
        store_path=str(data.get("store_path", ".researchclaw/knowledge_graph")),
        max_entities=int(data.get("max_entities", 10000)),
        auto_update=bool(data.get("auto_update", True)),
    )


def _parse_multi_project_config(data: dict[str, Any]) -> MultiProjectConfig:
    if not data:
        return MultiProjectConfig()
    return MultiProjectConfig(
        enabled=bool(data.get("enabled", False)),
        projects_dir=data.get("projects_dir", ".researchclaw/projects"),
        max_concurrent=int(data.get("max_concurrent", 2)),
        shared_knowledge=bool(data.get("shared_knowledge", True)),
    )


def _parse_servers_config(data: dict[str, Any]) -> ServersConfig:
    if not data:
        return ServersConfig()
    raw_servers = data.get("servers") or ()
    servers = tuple(
        ServerEntryConfig(
            name=s.get("name", ""),
            host=s.get("host", ""),
            server_type=s.get("server_type", "ssh"),
            gpu=s.get("gpu", ""),
            vram_gb=int(s.get("vram_gb", 0)),
            priority=int(s.get("priority", 1)),
            cost_per_hour=float(s.get("cost_per_hour", 0.0)),
            scheduler=s.get("scheduler", ""),
            cloud_provider=s.get("cloud_provider", ""),
        )
        for s in raw_servers
    )
    return ServersConfig(
        enabled=bool(data.get("enabled", False)),
        servers=servers,
        prefer_free=bool(data.get("prefer_free", True)),
        failover=bool(data.get("failover", True)),
        monitor_interval_sec=int(data.get("monitor_interval_sec", 60)),
    )


def _parse_mcp_config(data: dict[str, Any]) -> MCPIntegrationConfig:
    if not data:
        return MCPIntegrationConfig()
    return MCPIntegrationConfig(
        server_enabled=bool(data.get("server_enabled", False)),
        server_port=int(data.get("server_port", 3000)),
        server_transport=data.get("server_transport", "stdio"),
        external_servers=tuple(data.get("external_servers") or ()),
    )


def _parse_overleaf_config(data: dict[str, Any]) -> OverleafConfig:
    if not data:
        return OverleafConfig()
    return OverleafConfig(
        enabled=bool(data.get("enabled", False)),
        git_url=data.get("git_url", ""),
        branch=data.get("branch", "main"),
        auto_push=bool(data.get("auto_push", True)),
        auto_pull=bool(data.get("auto_pull", False)),
        poll_interval_sec=int(data.get("poll_interval_sec", 300)),
    )


def _parse_server_config(data: dict[str, Any]) -> ServerConfig:
    if not data:
        return ServerConfig()
    cors = data.get("cors_origins")
    if isinstance(cors, list):
        cors = tuple(cors)
    elif cors is None:
        cors = ("*",)
    else:
        cors = (str(cors),)
    return ServerConfig(
        enabled=bool(data.get("enabled", False)),
        host=data.get("host", "0.0.0.0"),
        port=int(data.get("port", 8080)),
        cors_origins=cors,
        auth_token=data.get("auth_token", ""),
        voice_enabled=bool(data.get("voice_enabled", False)),
        whisper_model=data.get("whisper_model", "whisper-1"),
        whisper_api_url=data.get("whisper_api_url", ""),
    )


def _parse_dashboard_config(data: dict[str, Any]) -> DashboardConfig:
    if not data:
        return DashboardConfig()
    return DashboardConfig(
        enabled=bool(data.get("enabled", True)),
        refresh_interval_sec=int(data.get("refresh_interval_sec", 5)),
        max_log_lines=int(data.get("max_log_lines", 1000)),
        browser_notifications=bool(data.get("browser_notifications", True)),
    )


def _parse_trends_config(data: dict[str, Any]) -> TrendsConfig:
    if not data:
        return TrendsConfig()
    sources = data.get("sources", ("arxiv", "semantic_scholar"))
    if isinstance(sources, list):
        sources = tuple(sources)
    domains = data.get("domains", ())
    if isinstance(domains, list):
        domains = tuple(domains)
    return TrendsConfig(
        enabled=bool(data.get("enabled", False)),
        domains=domains,
        daily_digest=bool(data.get("daily_digest", True)),
        digest_time=data.get("digest_time", "08:00"),
        max_papers_per_day=int(data.get("max_papers_per_day", 20)),
        trend_window_days=int(data.get("trend_window_days", 30)),
        sources=sources,
    )


def _parse_copilot_config(data: dict[str, Any]) -> CoPilotConfig:
    if not data:
        return CoPilotConfig()
    return CoPilotConfig(
        mode=data.get("mode", "auto-pilot"),
        pause_at_gates=bool(data.get("pause_at_gates", True)),
        pause_at_every_stage=bool(data.get("pause_at_every_stage", False)),
        feedback_timeout_sec=int(data.get("feedback_timeout_sec", 3600)),
        allow_branching=bool(data.get("allow_branching", True)),
        max_branches=int(data.get("max_branches", 3)),
    )


def _parse_quality_assessor_config(data: dict[str, Any]) -> QualityAssessorConfig:
    if not data:
        return QualityAssessorConfig()
    dimensions = data.get(
        "dimensions", ("novelty", "rigor", "clarity", "impact", "experiments")
    )
    if isinstance(dimensions, list):
        dimensions = tuple(dimensions)
    return QualityAssessorConfig(
        enabled=bool(data.get("enabled", True)),
        dimensions=dimensions,
        venue_recommendation=bool(data.get("venue_recommendation", True)),
        score_history=bool(data.get("score_history", True)),
    )


def _parse_research_web_config(data: dict[str, Any]) -> ResearchWebConfig:
    return ResearchWebConfig(
        rweb_file=str(data.get("rweb_file", "") or ""),
        paper_id=str(data.get("paper_id", "") or ""),
        artifacts_dir=str(data.get("artifacts_dir", "artifacts") or "artifacts"),
    )


def _parse_calendar_config(data: dict[str, Any]) -> CalendarConfig:
    if not data:
        return CalendarConfig()
    venues = data.get("target_venues", ())
    if isinstance(venues, list):
        venues = tuple(venues)
    reminder = data.get("reminder_days_before", (30, 14, 7, 3, 1))
    if isinstance(reminder, list):
        reminder = tuple(reminder)
    return CalendarConfig(
        enabled=bool(data.get("enabled", False)),
        target_venues=venues,
        reminder_days_before=reminder,
        auto_plan=bool(data.get("auto_plan", True)),
    )


def _parse_hitl_config(data: dict[str, Any]) -> object:
    """Parse HITL config section. Returns HITLConfig or None."""
    if not data:
        return None
    try:
        from researchclaw.hitl.config import HITLConfig

        return HITLConfig.from_dict(data)
    except Exception:
        return None


def load_config(
    path: str | Path,
    *,
    project_root: str | Path | None = None,
    check_paths: bool = True,
    profile_override: str | None = None,
) -> RCConfig:
    return RCConfig.load(
        path,
        project_root=project_root,
        check_paths=check_paths,
        profile_override=profile_override,
    )
