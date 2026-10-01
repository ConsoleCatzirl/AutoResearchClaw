"""Stages 3-6: Search strategy, literature collection, screening, and knowledge extraction."""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import yaml

from researchclaw.adapters import AdapterBundle
from researchclaw.config import RCConfig
from researchclaw.llm.client import LLMClient
from researchclaw.literature.primary_sources import (
    PRIMARY_SOURCE_YEAR_THRESHOLD,
    search_primary_sources,
)
from researchclaw.pipeline._helpers import (
    StageResult,
    _build_fallback_queries,
    _chat_with_prompt,
    _extract_topic_keywords,
    _extract_yaml_block,
    _get_evolution_overlay,
    _repair_partial_quoted_scalars,
    _repair_unquoted_colon_scalars,
    _parse_jsonl_rows,
    _read_prior_artifact,
    _safe_filename,
    _safe_json_loads,
    _utcnow_iso,
    _write_jsonl,
    latest_own_version_dir,
)
from researchclaw.pipeline.stages import Stage, StageStatus
from researchclaw.prompts import PromptManager
from researchclaw.web.source_cache import SourceCache

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Local helpers
# ---------------------------------------------------------------------------


def _parse_card_markdown(text: str) -> dict[str, str]:
    """Parse a knowledge-extract card's ``## Field`` blocks back into a dict.

    Keys are lowercased to match the lowercase field names used throughout
    ``_execute_knowledge_extract`` (the file itself titlecases them for
    display via ``key.title()``).
    """
    fields: dict[str, str] = {}
    current_key: str | None = None
    current_lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if current_key is not None:
                fields[current_key] = "\n".join(current_lines).strip()
            current_key = line[3:].strip().lower()
            current_lines = []
        else:
            current_lines.append(line)
    if current_key is not None:
        fields[current_key] = "\n".join(current_lines).strip()
    return fields


def _card_is_complete(parsed: dict[str, str], required_fields: tuple[str, ...]) -> bool:
    """True if every required field is present and non-empty in a parsed card."""
    return all(parsed.get(field, "").strip() for field in required_fields)


def _expand_search_queries(queries: list[str], topic: str) -> list[str]:
    """Expand search queries for broader literature coverage.

    Generates additional queries by extracting key phrases from the topic
    and creating focused sub-queries. This ensures we find papers even when
    the original queries are too narrow or specific for arXiv.
    """
    expanded = list(queries)  # keep originals
    seen = {q.lower().strip() for q in queries}

    # Use extracted keywords rather than raw `topic.split()`: `research.topic`
    # is often an essay-length paragraph, and naive first-N/last-N word
    # slicing produced grammatical fragments ("establishes that a survey")
    # instead of usable search terms.
    topic_keywords = _extract_topic_keywords(topic)

    if topic_keywords:
        # Broader query from the first handful of keywords
        broad = " ".join(topic_keywords[:5])
        if broad.lower().strip() not in seen:
            expanded.append(broad)
            seen.add(broad.lower().strip())

        # A second, distinct broader query from a later slice of keywords
        if len(topic_keywords) > 5:
            tail = " ".join(topic_keywords[5:10])
            if tail.lower().strip() not in seen:
                expanded.append(tail)
                seen.add(tail.lower().strip())

        # Add "survey" and "benchmark" variants of the topic
        short_topic = " ".join(topic_keywords[:4])
        for suffix in ("survey", "benchmark", "comparison"):
            variant = f"{short_topic} {suffix}"
            if variant.lower().strip() not in seen:
                expanded.append(variant)
                seen.add(variant.lower().strip())

    return expanded


# ---------------------------------------------------------------------------
# Stage executors
# ---------------------------------------------------------------------------


def _collect_queries(raw: Any, out: list[str]) -> None:
    """Append query strings from ``raw`` into ``out``.

    Search plans come back in several shapes depending on the model: a list
    of plain strings, or a list of dicts wrapping the query under an
    arbitrary key (``{"query": "..."}``, ``{"boolean": "..."}``). Accepting
    both keeps a plan from silently yielding zero queries.
    """
    if not isinstance(raw, list):
        return
    for q in raw:
        if isinstance(q, str) and q.strip():
            out.append(q.strip())
        elif isinstance(q, dict):
            for v in q.values():
                if isinstance(v, str) and v.strip():
                    out.append(v.strip())


# `date_window: "YYYY-YYYY"` — accepts ASCII hyphen or en-dash between years.
_DATE_WINDOW_RE = re.compile(r"\s*(\d{4})\s*[-–]\s*\d{4}")


def _extract_plan_year_min(plan: object, *, default: int) -> int:
    """Resolve `year_min` from a search plan, with fallback to `date_window`.

    Lookup order:
      1. ``plan.filters.min_year`` (canonical field). An explicit ``null``
         here means "no year filter" (e.g. a history-profile plan citing
         pre-2020 primary/secondary scholarship) and resolves to ``0``,
         the sentinel ``search_papers_multi_query`` treats as unfiltered —
         it must NOT fall through to *default*, or an intentional
         no-filter plan silently gets an unwanted year floor.
      2. ``plan.date_window`` lower bound (older plan shape)
      3. *default*

    Pure helper — kept out of the stage executor so it can be unit-tested.
    """
    if not isinstance(plan, dict):
        return default
    filters = plan.get("filters", {})
    if isinstance(filters, dict) and "min_year" in filters:
        min_year = filters["min_year"]
        if min_year is None:
            return 0
        try:
            return int(min_year)
        except (ValueError, TypeError):
            pass
    date_window = plan.get("date_window")
    if isinstance(date_window, str):
        m = _DATE_WINDOW_RE.match(date_window)
        if m:
            try:
                return int(m.group(1))
            except (ValueError, TypeError):
                pass
    return default


def _literature_search_kwargs(config: RCConfig) -> dict[str, Any]:
    """Backend/credential/filter kwargs shared by every ``search_papers_multi_query``
    call (Stage 4 collect and Stage 5 widen), so both honor the same config."""
    lit = config.literature_search
    return {
        "limit_per_query": lit.max_results_per_query,
        "sources": lit.sources,
        "s2_api_key": (
            lit.s2_api_key
            or config.llm.s2_api_key
            or os.environ.get(lit.s2_api_key_env, "")
        ),
        "openalex_email": lit.openalex_email,
        "openalex_api_key": (
            lit.openalex_api_key or os.environ.get(lit.openalex_api_key_env, "")
        ),
        "inter_query_delay": lit.inter_query_delay_sec,
        "openalex_concept_ids": config.literature_filters.openalex_concept_ids,
    }


def _execute_search_strategy(
    stage_dir: Path,
    run_dir: Path,
    config: RCConfig,
    adapters: AdapterBundle,
    *,
    llm: LLMClient | None = None,
    prompts: PromptManager | None = None,
) -> StageResult:
    problem_tree = _read_prior_artifact(run_dir, "problem_tree.md") or ""
    topic = config.research.topic
    plan: dict[str, Any] | None = None
    sources: list[dict[str, Any]] | None = None
    # Track *why* the LLM plan didn't land so downstream artifacts can show
    # it instead of silently rolling to the fallback. None = LLM path
    # succeeded; a string code = LLM was tried and failed at the stated step.
    plan_parse_error: str | None = "llm_unavailable"
    # Captured for the strategy_response.raw.txt / .meta.json instrumentation
    # below. Mirrors the same pattern stage 5 uses to diagnose silent
    # structured-output failures.
    resp: Any = None
    sp: Any = None
    payload: Any = None
    if llm is not None:
        _pm = prompts or PromptManager()
        _overlay = _get_evolution_overlay(run_dir, "search_strategy")
        sp = _pm.for_stage("search_strategy", evolution_overlay=_overlay, topic=topic, problem_tree=problem_tree)
        resp = _chat_with_prompt(
            llm,
            sp.system,
            sp.user,
            json_mode=sp.json_mode,
            max_tokens=sp.max_tokens,
        )
        payload = _safe_json_loads(resp.content, {})
        if not isinstance(payload, dict) or not payload:
            plan_parse_error = "response_not_json_object"
        else:
            yaml_text = str(payload.get("search_plan_yaml", "")).strip()
            if not yaml_text:
                plan_parse_error = "missing_search_plan_yaml_field"
            else:
                yaml_block = _extract_yaml_block(yaml_text)
                try:
                    parsed = yaml.safe_load(yaml_block)
                except yaml.YAMLError:
                    # Two independent, composable LLM quoting mistakes: a
                    # list item whose quoted scalar is closed too early
                    # (_repair_partial_quoted_scalars), and a plain scalar
                    # (list item or mapping value) containing a bare
                    # embedded colon (_repair_unquoted_colon_scalars, e.g.
                    # "type: ignore" inside an unquoted topic/query string).
                    # Apply both — order doesn't matter, they match disjoint
                    # line shapes — before giving up.
                    repaired = _repair_unquoted_colon_scalars(yaml_block)
                    repaired = _repair_partial_quoted_scalars(repaired)
                    try:
                        parsed = yaml.safe_load(repaired)
                    except yaml.YAMLError as exc:
                        parsed = None
                        plan_parse_error = f"search_plan_yaml_invalid: {exc.__class__.__name__}"
                if isinstance(parsed, dict):
                    plan = parsed
                    plan_parse_error = None
                elif plan_parse_error is None or "search_plan_yaml_invalid" not in (plan_parse_error or ""):
                    plan_parse_error = "search_plan_yaml_not_a_dict"
            src = payload.get("sources", [])
            if isinstance(src, list):
                sources = [item for item in src if isinstance(item, dict)]
    model_plan_parsed = plan is not None

    # Debug: persist the raw model output + parse outcome so silent fallbacks
    # can be diagnosed (response not JSON? missing search_plan_yaml field?
    # markdown-wrapped YAML the json parser can't peel?). Mirrors the
    # `screen_response.raw.txt` / `.meta.json` pair stage 5 writes.
    if resp is not None:
        try:
            stage_dir.mkdir(parents=True, exist_ok=True)
            (stage_dir / "strategy_response.raw.txt").write_text(
                resp.content or "", encoding="utf-8"
            )
            (stage_dir / "strategy_response.meta.json").write_text(
                json.dumps(
                    {
                        "response_length_chars": len(resp.content or ""),
                        "model": getattr(resp, "model", None),
                        "finish_reason": getattr(resp, "finish_reason", None),
                        "truncated": getattr(resp, "truncated", None),
                        "prompt_tokens": getattr(resp, "prompt_tokens", None),
                        "completion_tokens": getattr(resp, "completion_tokens", None),
                        "total_tokens": getattr(resp, "total_tokens", None),
                        "max_tokens_requested": getattr(sp, "max_tokens", None),
                        "json_mode": getattr(sp, "json_mode", None),
                        "json_parse_ok": isinstance(payload, dict) and bool(payload),
                        "search_plan_yaml_present": isinstance(payload, dict)
                        and bool(str(payload.get("search_plan_yaml", "")).strip()),
                        "plan_parse_error": plan_parse_error,
                        "model_plan_parsed": model_plan_parsed,
                    },
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )
        except Exception:  # noqa: BLE001 — instrumentation must not break the stage
            logger.warning("Failed to persist strategy LLM response", exc_info=True)
    if plan is None:
        logger.warning(
            "Stage 3: LLM plan unavailable (%s); using topic-derived fallback plan. "
            "Fallback hardcodes min_year=2020 and naive topic-chunk queries — "
            "edit search_plan.yaml AND queries.json before continuing if this matters.",
            plan_parse_error,
        )
        # Build smart fallback queries by extracting key terms from topic
        # instead of using the raw (often very long) topic string.
        _fallback_queries = _build_fallback_queries(topic)
        plan = {
            "topic": topic,
            "generated": _utcnow_iso(),
            "search_strategies": [
                {
                    "name": "keyword_core",
                    "queries": _fallback_queries[:5],
                    "sources": ["arxiv", "semantic_scholar", "openreview"],
                    "max_results_per_query": 60,
                },
                {
                    "name": "backward_forward_citation",
                    "queries": _fallback_queries[5:10] or _fallback_queries[:3],
                    "sources": ["semantic_scholar", "google_scholar"],
                    "depth": 1,
                },
            ],
            "filters": {
                "min_year": 2020,
                "language": ["en"],
                "peer_review_preferred": True,
            },
            "deduplication": {"method": "title_doi_hash", "fuzzy_threshold": 0.9},
        }
    if not sources:
        sources = [
            {
                "id": "arxiv",
                "name": "arXiv",
                "type": "api",
                "url": "https://export.arxiv.org/api/query",
                "status": "available",
                "query": topic,
                "verified_at": _utcnow_iso(),
            },
            {
                "id": "semantic_scholar",
                "name": "Semantic Scholar",
                "type": "api",
                "url": "https://api.semanticscholar.org/graph/v1/paper/search",
                "status": "available",
                "query": topic,
                "verified_at": _utcnow_iso(),
            },
        ]
    if config.openclaw_bridge.use_web_fetch:
        for src in sources:
            try:
                response = adapters.web_fetch.fetch(str(src.get("url", "")))
                src["status"] = (
                    "verified"
                    if response.status_code in (200, 301, 302, 405)
                    else "unreachable"
                )
                src["http_status"] = response.status_code
            except Exception:  # noqa: BLE001
                src["status"] = "unknown"
    (stage_dir / "search_plan.yaml").write_text(
        yaml.dump(plan, default_flow_style=False, allow_unicode=True),
        encoding="utf-8",
    )
    (stage_dir / "sources.json").write_text(
        json.dumps(
            {"sources": sources, "count": len(sources), "generated": _utcnow_iso()},
            indent=2,
        ),
        encoding="utf-8",
    )

    # F1.5: Extract queries from plan for Stage 4 real literature search
    queries_list: list[str] = []
    year_min = 2020
    if isinstance(plan, dict):
        strategies = (
            plan.get("search_strategies")
            or plan.get("search_phases")
            or plan.get("phases")
            or []
        )
        if isinstance(strategies, list):
            for strat in strategies:
                if isinstance(strat, dict):
                    qs = strat.get("queries", [])
                    if isinstance(qs, list):
                        _collect_queries(qs, queries_list)
        # Alternate schema: queries under
        # query_strategies.<sub_question>.{boolean_seeds, queries}.
        if not queries_list:
            qstrats = plan.get("query_strategies", {})
            if isinstance(qstrats, dict):
                for sub in qstrats.values():
                    if not isinstance(sub, dict):
                        continue
                    for key in ("boolean_seeds", "queries"):
                        _collect_queries(sub.get(key, []), queries_list)
        # Alternate schema: a flat top-level `queries` list.
        if not queries_list:
            _collect_queries(plan.get("queries"), queries_list)
        year_min = _extract_plan_year_min(plan, default=year_min)

    # --- Sanitize queries: shorten overly long queries ---
    # LLMs often produce the full topic title as a query, which is too long for
    # arXiv and Semantic Scholar (they work best with 3-8 keyword queries).
    _stop = {
        "a", "an", "the", "of", "for", "in", "on", "and", "or", "with",
        "to", "by", "from", "its", "is", "are", "was", "be", "as", "at",
        "via", "using", "based", "study", "analysis", "empirical",
        "towards", "toward", "into", "exploring", "comparison", "tasks",
        "effectiveness", "investigation", "comprehensive", "novel",
        "challenge", "challenges", "gaps", "gap", "critical", "survey", "review",
    }

    def _extract_search_terms(text: str) -> list[str]:
        """Extract meaningful search terms from text, removing stop words."""
        return [
            w for w in re.split(r"[^a-zA-Z0-9]+", text)
            if w.lower() not in _stop and len(w) > 1
        ]

    _MAX_QUERY_LEN = 60  # characters — beyond this, shorten to keywords
    _SEARCH_SUFFIXES = ["benchmark", "survey", "seminal", "state of the art"]

    def _shorten_query(q: str, max_kw: int = 6) -> str:
        """Shorten a query to *max_kw* keywords, preserving any trailing suffix."""
        q_stripped = q.strip()
        # Check if query ends with a known search suffix
        suffix = ""
        q_core = q_stripped
        for sfx in _SEARCH_SUFFIXES:
            if q_stripped.lower().endswith(sfx):
                suffix = sfx
                q_core = q_stripped[: -len(sfx)].strip()
                break
        # Extract keywords from the core part
        kws = _extract_search_terms(q_core)
        shortened = " ".join(kws[:max_kw])
        if suffix:
            shortened = f"{shortened} {suffix}"
        return shortened

    if queries_list:
        sanitized: list[str] = []
        for q in queries_list:
            if len(q) > _MAX_QUERY_LEN:
                shortened = _shorten_query(q)
                if shortened.strip():
                    sanitized.append(shortened)
            else:
                sanitized.append(q)
        queries_list = sanitized

    def _build_default_search_queries(topic_text: str) -> list[str]:
        """Generate concept-style search queries from the topic instead of copying the title."""
        _words = _extract_search_terms(topic_text)
        if not _words:
            return [topic_text[:60]]
        kw_primary = " ".join(_words[:6])
        kw_short = " ".join(_words[:4])
        kw_alt = " ".join(_words[1:5]) if len(_words) > 4 else kw_short
        return [
            kw_primary,
            f"{kw_short} benchmark",
            f"{kw_short} survey",
            kw_alt,
            f"{kw_short} recent advances",
        ]

    fell_back_to_defaults = False
    if not queries_list:
        queries_list = _build_default_search_queries(topic)
        fell_back_to_defaults = True

    # Ensure minimum query diversity — if dedup leaves too few, add variants
    _all_kw = _extract_search_terms(topic)
    _seen_q: set[str] = set()
    unique_queries: list[str] = []
    for q in queries_list:
        q_lower = q.strip().lower()
        if q_lower and q_lower not in _seen_q:
            _seen_q.add(q_lower)
            unique_queries.append(q.strip())
    # If we have fewer than 5 unique queries, generate supplemental keyword variants
    if len(unique_queries) < 5 and len(_all_kw) >= 3:
        supplements = [
            " ".join(_all_kw[:4]) + " survey",
            " ".join(_all_kw[:4]) + " benchmark",
            " ".join(_all_kw[1:5]),  # shifted window for diversity
            " ".join(_all_kw[:3]) + " comparison",
            " ".join(_all_kw[:3]) + " deep learning",
            " ".join(_all_kw[2:6]),  # another shifted window
        ]
        for s in supplements:
            s_lower = s.strip().lower()
            if s_lower not in _seen_q:
                _seen_q.add(s_lower)
                unique_queries.append(s.strip())
            if len(unique_queries) >= 8:
                break
    queries_list = unique_queries
    silent_query_fallback = fell_back_to_defaults and model_plan_parsed
    if silent_query_fallback:
        logger.warning(
            "Stage 3: model plan parsed but no queries harvested; "
            "queries.json fell back to topic-derived defaults"
        )
    # Pick the most specific reason in order of severity: full plan failed >
    # plan parsed but no queries > all good.
    if not model_plan_parsed:
        resolved_fallback_reason: str | None = (
            f"model_plan_parse_failed: {plan_parse_error}"
            if plan_parse_error and plan_parse_error != "llm_unavailable"
            else plan_parse_error  # "llm_unavailable" or None
        )
    elif silent_query_fallback:
        resolved_fallback_reason = "model_plan_used_unknown_schema"
    else:
        resolved_fallback_reason = None
    queries_meta = {
        "queries": queries_list,
        "year_min": year_min,
        "model_queries_extracted": model_plan_parsed and not fell_back_to_defaults,
        "plan_fallback_used": not model_plan_parsed,
        "fallback_reason": resolved_fallback_reason,
    }
    (stage_dir / "queries.json").write_text(
        json.dumps(queries_meta, indent=2),
        encoding="utf-8",
    )
    return StageResult(
        stage=Stage.SEARCH_STRATEGY,
        status=StageStatus.DONE,
        artifacts=("search_plan.yaml", "sources.json", "queries.json"),
        evidence_refs=(
            "stage-03/search_plan.yaml",
            "stage-03/sources.json",
            "stage-03/queries.json",
        ),
    )


def _resolve_collect_year_min(
    plan_text: str | None, queries_year_min: int
) -> tuple[int, str | None]:
    """Reconcile ``year_min`` from ``search_plan.yaml`` vs ``queries.json``.

    The plan is the human-editable artifact: when its ``filters.min_year``
    disagrees with ``queries.json``'s ``year_min``, the plan wins so manual
    post-edits propagate. Malformed plan YAML falls through to the queries
    value with a diagnostic.

    Returns ``(resolved_year_min, warning_or_none)``. The caller decides
    whether to log/surface the warning.
    """
    if not plan_text:
        return queries_year_min, None
    try:
        plan_data = yaml.safe_load(plan_text)
    except yaml.YAMLError as exc:
        return queries_year_min, (
            f"search_plan.yaml unparseable ({exc.__class__.__name__}); "
            f"falling back to queries.json year_min={queries_year_min}"
        )
    plan_year_min = _extract_plan_year_min(plan_data, default=queries_year_min)
    if plan_year_min != queries_year_min:
        return plan_year_min, (
            f"search_plan.yaml filters.min_year={plan_year_min} overrides "
            f"queries.json year_min={queries_year_min}. The plan is the "
            f"canonical artifact for filters; queries.json was likely stale "
            f"(e.g. manual edit not propagated)."
        )
    return queries_year_min, None


def _merge_previous_version_candidates(
    run_dir: Path,
    candidates: list[dict[str, Any]],
    *,
    year_min: int,
    bibtex_entries: list[str] | None = None,
) -> int:
    """Merge still-valid candidates from this stage's own previous version.

    ``auto_version_completed_stage`` (executor/runner) snapshots a stage's
    prior completed output to ``stage-04_v{k}/`` before this stage
    re-executes (manual ``--from-stage``, a rerun after a pipeline fix,
    etc.). Those candidates already cost real API calls; one that still
    satisfies the *current* ``year_min`` filter is still valid evidence, and
    re-fetching it from the network would be pure waste. Reused candidates
    are tagged ``reused_from_previous_version: True`` so downstream stages
    and a human reviewer can tell freshly-fetched evidence from
    carried-forward evidence. A candidate excluded by the current filter
    (e.g. a tightened year_min) is deliberately NOT reused — only a
    *widened* or unchanged filter should let old candidates back in.
    Returns the number of candidates reused.
    """
    prev_dir = latest_own_version_dir(run_dir, int(Stage.LITERATURE_COLLECT))
    if prev_dir is None:
        return 0
    prev_file = prev_dir / "candidates.jsonl"
    if not prev_file.is_file():
        return 0
    try:
        prev_candidates = _parse_jsonl_rows(prev_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return 0

    existing_keys = {str(c.get("title", "")).strip().lower() for c in candidates}
    existing_keys |= {
        str(c.get("doi", "")).strip().lower() for c in candidates if c.get("doi")
    }

    prev_bib_by_key: dict[str, str] = {}
    if bibtex_entries is not None:
        prev_bib_file = prev_dir / "references.bib"
        if prev_bib_file.is_file():
            prev_bib_by_key = _split_bibtex_entries(
                prev_bib_file.read_text(encoding="utf-8")
            )

    reused = 0
    for c in prev_candidates:
        if not isinstance(c, dict):
            continue
        title_key = str(c.get("title", "")).strip().lower()
        doi_key = str(c.get("doi", "")).strip().lower()
        if not title_key or title_key in existing_keys or (
            doi_key and doi_key in existing_keys
        ):
            continue
        year = c.get("year")
        if year_min and (not isinstance(year, int) or year < year_min):
            continue
        reused_c = dict(c)
        reused_c["reused_from_previous_version"] = True
        candidates.append(reused_c)
        existing_keys.add(title_key)
        if doi_key:
            existing_keys.add(doi_key)
        reused += 1
        if bibtex_entries is not None:
            ck = c.get("cite_key", "")
            if ck and ck in prev_bib_by_key:
                bibtex_entries.append(prev_bib_by_key[ck])
    return reused


def _apply_post_collect_filters(
    papers: list[Any], lf: Any,
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    """Apply config-driven post-collect filters (require_abstract,
    max_citation_count) to a list of `Paper` objects, returning
    (candidate_dicts, bibtex_entries, stats).

    Extracted from Stage 4's original inline block so Stage 5's widen pass
    (see `_execute_literature_screen`) can run a second real-API search
    through the identical filtering logic without duplicating it.
    """
    candidates: list[dict[str, Any]] = []
    bibtex_entries: list[str] = []
    dropped_no_abstract = 0
    dropped_citation_cap = 0
    src_counts: dict[str, int] = {}
    for p in papers:
        if lf.require_abstract and not (p.abstract or "").strip():
            dropped_no_abstract += 1
            continue
        if (
            lf.max_citation_count is not None
            and p.citation_count > lf.max_citation_count
        ):
            dropped_citation_cap += 1
            continue
        src_counts[p.source] = src_counts.get(p.source, 0) + 1
        d = p.to_dict()
        d["collected_at"] = _utcnow_iso()
        candidates.append(d)
        bibtex_entries.append(p.to_bibtex())
    stats = {
        "kept": len(candidates),
        "dropped_no_abstract": dropped_no_abstract,
        "dropped_citation_cap": dropped_citation_cap,
        "src_counts": src_counts,
    }
    return candidates, bibtex_entries, stats


def _fetch_full_text_into_cards(
    cards: list[dict[str, Any]],
    source_by_cite_key: dict[str, dict[str, Any]],
    *,
    artifacts_dir: Path,
    run_id: str,
    budget_sec: int,
    max_workers: int = 4,
) -> None:
    """Fetch each card's source into the shared cache and record
    ``card["source_path"]`` (relative to *artifacts_dir* when possible).

    Fetches run in a small thread pool under one wall-clock budget, are
    de-duplicated per (url, doi), and never break the stage: a failed or
    unfinished fetch just leaves that card without a ``source_path``.
    """
    import queue
    import threading

    jobs: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for card in cards:
        cite_key = str(card.get("cite_key", "")).strip()
        src = source_by_cite_key.get(cite_key)
        if not src or not src.get("url"):
            continue
        jobs.setdefault((str(src["url"]), str(src.get("doi") or "")), []).append(card)
    if not jobs:
        return

    cache = SourceCache(artifacts_dir)
    pending: queue.Queue[tuple[str, str]] = queue.Queue()
    for key in jobs:
        pending.put(key)
    results: dict[tuple[str, str], Any] = {}
    lock = threading.Lock()
    all_done = threading.Event()
    stop = threading.Event()

    def _worker() -> None:
        while not stop.is_set():
            try:
                key = pending.get_nowait()
            except queue.Empty:
                return
            try:
                outcome: Any = cache.get_or_fetch(
                    key[0], doi=key[1] or None, run_id=run_id
                )
            except Exception as exc:  # noqa: BLE001 — a fetch failure must not break the stage
                outcome = exc
            with lock:
                results[key] = outcome
                if len(results) == len(jobs):
                    all_done.set()

    # Daemon threads: a fetch still running when the budget expires must not
    # hold up the process, and ``stop`` keeps the workers from starting new
    # fetches once the stage has moved on.
    for _ in range(max(1, min(max_workers, len(jobs)))):
        threading.Thread(target=_worker, daemon=True).start()

    finished = all_done.wait(timeout=max(1, budget_sec))
    stop.set()
    with lock:
        snapshot = dict(results)
    if not finished:
        logger.warning(
            "KNOWLEDGE_EXTRACT: full-text fetch budget (%ds) expired with %d of "
            "%d source(s) unfinished; their cards have no source_path",
            budget_sec, len(jobs) - len(snapshot), len(jobs),
        )
    for key, outcome in snapshot.items():
        if isinstance(outcome, Exception):
            logger.warning(
                "KNOWLEDGE_EXTRACT: source fetch failed for %s: %s", key[0], outcome,
            )
            continue
        if outcome.success and outcome.fulltext_path:
            try:
                path = str(outcome.fulltext_path.relative_to(artifacts_dir))
            except ValueError:
                path = str(outcome.fulltext_path)
            for card in jobs[key]:
                card["source_path"] = path


_BIB_ENTRY_START_RE = re.compile(r"(?=^@\w+\{)", re.MULTILINE)


def _bibtex_field(entry_text: str, field: str) -> str:
    """Value of a ``{...}`` or ``"..."`` BibTeX field, keeping nested braces
    (``{{DNA}} repair``) intact. Only a field name at the start of a line
    counts, so the same words inside another field's text (an abstract, say)
    are not mistaken for it. Empty string if the field is absent."""
    m = re.search(
        rf"^[ \t]*{re.escape(field)}[ \t]*=[ \t]*([{{\"])",
        entry_text, re.IGNORECASE | re.MULTILINE,
    )
    if not m:
        return ""
    start = m.end()
    if m.group(1) == '"':
        end = entry_text.find('"', start)
        return entry_text[start:end].strip() if end != -1 else ""
    depth = 1
    for i in range(start, len(entry_text)):
        ch = entry_text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return entry_text[start:i].strip()
    return ""


def _split_bibtex_entries(bib_text: str) -> dict[str, str]:
    """Map ``cite_key -> raw entry text`` parsed from a rendered ``.bib`` file."""
    entries: dict[str, str] = {}
    for chunk in _BIB_ENTRY_START_RE.split(bib_text):
        chunk = chunk.strip()
        if not chunk.startswith("@"):
            continue
        m = re.match(r"@\w+\{([^,]+),", chunk)
        if m:
            entries[m.group(1).strip()] = chunk
    return entries


def _load_rweb_neighbor_sources(
    config: RCConfig, run_dir: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Pull candidate sources + extra search queries from papers that
    `grounds`/`enables` this one in research_web.rweb.

    These are real, curated, topically-relevant-by-construction sources —
    `A grounds B` means A's formal claims are B's theoretical basis; `A
    enables B` means A produces artifacts B requires — not a keyword guess.

    Returns (candidate_dicts, extra_query_strings). Both empty (never an
    exception) if `research_web.rweb_file`/`paper_id` are unset, the file
    is missing, the paper isn't found in it, or no neighbor has an
    `artifacts/` directory yet — same silent-skip convention as
    `_load_rweb_paper_context` in `stage_impls/_topic.py`.
    """
    rweb_file = getattr(config.research_web, "rweb_file", "") or ""
    paper_id = getattr(config.research_web, "paper_id", "") or ""
    if not rweb_file or not paper_id:
        return [], []

    rweb_path = Path(rweb_file)
    if not rweb_path.exists():
        return [], []

    try:
        from researchclaw.research_web import load as rweb_load

        web = rweb_load(str(rweb_path))
        if paper_id not in web.papers:
            logger.warning(
                "rweb neighbor seeding: %r is not a paper in %r; no neighbors "
                "seeded", paper_id, rweb_file,
            )
            return [], []
        # A group on the left of an edge stands for each paper inside it.
        neighbors = web.expand(
            web.predecessors(paper_id, "grounds")
            | web.predecessors(paper_id, "enables")
        ) - {paper_id}
    except Exception:  # noqa: BLE001
        # Seeding is optional, but a broken web (parse error, cyclic group)
        # silently disabling it would be invisible, so say so.
        logger.warning(
            "rweb neighbor seeding disabled: failed to load %r for %r",
            rweb_file, paper_id, exc_info=True,
        )
        return [], []

    if not neighbors:
        return [], []

    artifacts_dir = run_dir.parent
    candidates: list[dict[str, Any]] = []
    extra_queries: list[str] = []
    seen_queries: set[str] = set()

    for neighbor_id in sorted(neighbors):
        neighbor_dir = artifacts_dir / neighbor_id
        if not neighbor_dir.is_dir():
            continue

        # Prefer the already-vetted shortlist; fall back to references.bib
        # if the neighbor hasn't reached Stage 5 yet.
        shortlist_path = neighbor_dir / "stage-05" / "shortlist.jsonl"
        if shortlist_path.is_file():
            try:
                for row in _parse_jsonl_rows(
                    shortlist_path.read_text(encoding="utf-8")
                ):
                    if not isinstance(row, dict) or not row.get("title"):
                        continue
                    d = dict(row)
                    d["source"] = "rweb_neighbor"
                    d["source_paper"] = neighbor_id
                    d["collected_at"] = _utcnow_iso()
                    candidates.append(d)
            except (OSError, UnicodeDecodeError):
                pass
        else:
            bib_path = neighbor_dir / "stage-04" / "references.bib"
            if bib_path.is_file():
                try:
                    entries = _split_bibtex_entries(
                        bib_path.read_text(encoding="utf-8")
                    )
                    for cite_key, entry_text in entries.items():
                        title = _bibtex_field(entry_text, "title")
                        if not title:
                            continue
                        candidates.append({
                            "cite_key": cite_key,
                            "title": title,
                            "source": "rweb_neighbor",
                            "source_paper": neighbor_id,
                            "collected_at": _utcnow_iso(),
                        })
                except (OSError, UnicodeDecodeError):
                    pass

        # Pull the neighbor's own search queries to widen this paper's net.
        neighbor_queries_path = neighbor_dir / "stage-03" / "queries.json"
        if neighbor_queries_path.is_file():
            try:
                nq = json.loads(neighbor_queries_path.read_text(encoding="utf-8"))
                for q in nq.get("queries", []):
                    q_norm = str(q).strip()
                    if q_norm and q_norm.lower() not in seen_queries:
                        seen_queries.add(q_norm.lower())
                        extra_queries.append(q_norm)
            except (OSError, json.JSONDecodeError):
                pass

    return candidates, extra_queries


def _execute_literature_collect(
    stage_dir: Path,
    run_dir: Path,
    config: RCConfig,
    adapters: AdapterBundle,
    *,
    llm: LLMClient | None = None,
    prompts: PromptManager | None = None,
) -> StageResult:
    """Stage 4: Collect literature — prefer real APIs, fallback to LLM."""
    topic = config.research.topic

    # Read queries.json from Stage 3 (F1.5 output)
    queries_text = _read_prior_artifact(run_dir, "queries.json")
    queries_data = _safe_json_loads(queries_text or "{}", {})
    queries: list[str] = queries_data.get("queries", [topic])
    # An explicit null means "no year filter" (0), same as in the plan.
    year_min: int = queries_data.get("year_min", 2020) or 0

    # On a rerun (this stage's own previous version exists, e.g. a
    # re-collect after hand-adding queries for a specific gap), front-load queries that are new since that
    # previous version. search_papers_multi_query() processes queries in
    # strict list order, and Semantic Scholar's circuit breaker
    # (literature/semantic_scholar.py) can trip and stay OPEN for the rest
    # of a run once several 429s land — a query appended at the end of a
    # long list (as a hand-edit naturally is) is the most likely to lose
    # S2 coverage entirely, exactly backwards from the queries a targeted
    # rerun cares most about. Reordering doesn't change which queries run,
    # only which get first crack at a healthy circuit.
    _prev_collect_dir = latest_own_version_dir(run_dir, int(Stage.LITERATURE_COLLECT))
    if _prev_collect_dir is not None:
        # What the previous run actually searched is recorded in its
        # search_meta.json (Stage 4 itself does not write queries.json).
        _prev_meta_path = _prev_collect_dir / "search_meta.json"
        _prev_meta = (
            _safe_json_loads(_prev_meta_path.read_text(encoding="utf-8"), {})
            if _prev_meta_path.is_file() else {}
        )
        _prev_queries = set(
            _prev_meta.get("queries_used", []) if isinstance(_prev_meta, dict) else []
        )
        if _prev_queries:
            _new_queries = [q for q in queries if q not in _prev_queries]
            _old_queries = [q for q in queries if q in _prev_queries]
            if _new_queries:
                logger.info(
                    "Stage 4: front-loading %d new quer%s ahead of %d "
                    "carried-over quer%s from the previous version",
                    len(_new_queries), "y" if len(_new_queries) == 1 else "ies",
                    len(_old_queries), "y" if len(_old_queries) == 1 else "ies",
                )
                queries = _new_queries + _old_queries

    # Reconcile year_min with search_plan.yaml. The plan is the
    # human-editable artifact: if someone post-edits filters.min_year there
    # (or the LLM produces a plan whose year_min differs from queries.json
    # for any reason), we should honor the plan rather than silently using
    # the stale queries.json value. See `_resolve_collect_year_min`.
    plan_text = _read_prior_artifact(run_dir, "search_plan.yaml")
    year_min, year_min_warning = _resolve_collect_year_min(plan_text, year_min)
    if year_min_warning:
        logger.warning("Stage 4: %s", year_min_warning)

    # Pull arxiv_categories from search_plan.yaml so the category
    # restriction the planner declared actually reaches the arXiv dispatch
    # (previously this list was silently ignored, letting unrelated
    # categories leak into non-ML runs).
    arxiv_categories: tuple[str, ...] = ()
    if plan_text:
        try:
            _parsed_plan = yaml.safe_load(plan_text) or {}
            _cats = (
                _parsed_plan.get("arxiv_categories") or ()
                if isinstance(_parsed_plan, dict) else ()
            )
            if isinstance(_cats, (list, tuple)):
                arxiv_categories = tuple(
                    str(c).strip() for c in _cats if str(c).strip()
                )
        except yaml.YAMLError:
            logger.warning(
                "Stage 4: search_plan.yaml unparseable for arxiv_categories; "
                "skipping arXiv category filter",
            )

    # --- Try real API search first ---
    candidates: list[dict[str, Any]] = []
    bibtex_entries: list[str] = []
    real_search_succeeded = False

    try:
        from researchclaw.literature.search import (
            search_papers_multi_query,
            papers_to_bibtex,
        )

        # Expand queries for broader coverage
        expanded_queries = _expand_search_queries(queries, config.research.topic)
        literature_config = config.literature_search
        logger.info(
            "[literature] Searching %d queries (expanded from %d) "
            "across %s",
            len(expanded_queries),
            len(queries),
            " -> ".join(literature_config.sources),
        )
        papers = search_papers_multi_query(
            expanded_queries,
            year_min=year_min,
            arxiv_categories=arxiv_categories,
            **_literature_search_kwargs(config),
        )
        if papers:
            real_search_succeeded = True
            filtered_candidates, filtered_bibtex, filter_stats = (
                _apply_post_collect_filters(papers, config.literature_filters)
            )
            candidates.extend(filtered_candidates)
            bibtex_entries.extend(filtered_bibtex)
            src_str = ", ".join(
                f"{s}: {n}" for s, n in filter_stats["src_counts"].items()
            )
            logger.info(
                "[literature] Found %d papers; kept %d after filters "
                "(no-abstract=%d, citation-cap=%d) — %s",
                len(papers), filter_stats["kept"],
                filter_stats["dropped_no_abstract"],
                filter_stats["dropped_citation_cap"], src_str,
            )
    except Exception:  # noqa: BLE001
        logger.warning(
            "[rate-limit] Literature search failed — falling back to LLM",
            exc_info=True,
        )

    # --- Inject foundational/seminal papers ---
    try:
        from researchclaw.data import load_seminal_papers
        seminal = load_seminal_papers(
            topic,
            seed_path=config.literature_filters.seed_file or None,
        )
        if seminal:
            _existing_titles = {c.get("title", "").lower() for c in candidates}
            _injected = 0
            for sp in seminal:
                if sp.get("title", "").lower() not in _existing_titles:
                    candidates.append({
                        "id": f"seminal-{sp.get('cite_key', '')}",
                        "title": sp.get("title", ""),
                        "source": "seminal_library",
                        "url": sp.get("url", ""),
                        "year": sp.get("year", 2020),
                        "abstract": f"Foundational paper on {', '.join(sp.get('keywords', [])[:3])}.",
                        "authors": [{"name": sp.get("authors", "")}],
                        "cite_key": sp.get("cite_key", ""),
                        "venue": sp.get("venue", ""),
                        "collected_at": _utcnow_iso(),
                    })
                    _injected += 1
            if _injected:
                logger.info("Stage 4: Injected %d seminal papers from seed library", _injected)
    except Exception:  # noqa: BLE001
        logger.debug("Seminal paper injection skipped", exc_info=True)

    # --- Inject candidate sources from rweb grounds/enables neighbors ---
    if config.literature_filters.enable_cross_paper_seeding:
        try:
            _neighbor_candidates, _ = _load_rweb_neighbor_sources(config, run_dir)
            if _neighbor_candidates:
                _existing_titles = {c.get("title", "").lower() for c in candidates}
                _injected_neighbors = 0
                for nc in _neighbor_candidates:
                    _title_lower = str(nc.get("title", "")).lower()
                    if _title_lower and _title_lower not in _existing_titles:
                        candidates.append(nc)
                        _existing_titles.add(_title_lower)
                        _injected_neighbors += 1
                if _injected_neighbors:
                    logger.info(
                        "Stage 4: Injected %d candidate(s) from rweb "
                        "grounds/enables neighbor papers",
                        _injected_neighbors,
                    )
        except Exception:  # noqa: BLE001
            logger.debug("rweb neighbor seeding skipped", exc_info=True)

    # --- Primary-source acquisition (only when the search window reaches
    # back before the public-domain cutoff, see literature/primary_sources) ---
    # OpenAlex/CrossRef/etc. only index secondary scholarship; for pre-1970
    # topics the primary texts themselves (public-domain works, archival
    # editions) live in Project Gutenberg and the Internet Archive. Reuse the
    # short queries Stage 3 extracted (a long raw topic is rejected by
    # Gutendex with HTTP 414), capped so a long query list doesn't multiply
    # this stage's external request count.
    _PRIMARY_SOURCE_QUERY_CAP = 10
    if year_min < PRIMARY_SOURCE_YEAR_THRESHOLD:
        try:
            _existing_titles = {c.get("title", "").lower() for c in candidates}
            _injected_primary = 0
            for _pq in queries[:_PRIMARY_SOURCE_QUERY_CAP]:
                for p in search_primary_sources(_pq, year_min=year_min, limit=3):
                    if p.title.lower() in _existing_titles:
                        continue
                    d = p.to_dict()
                    d["collected_at"] = _utcnow_iso()
                    d["source_kind"] = "primary"
                    candidates.append(d)
                    _existing_titles.add(p.title.lower())
                    _injected_primary += 1
            if _injected_primary:
                logger.info(
                    "Stage 4: Injected %d primary source(s) from Project "
                    "Gutenberg / Internet Archive",
                    _injected_primary,
                )
        except Exception:  # noqa: BLE001
            logger.debug("Primary-source acquisition skipped", exc_info=True)

    # --- Fallback: LLM-generated candidates ---
    if not candidates and llm is not None:
        plan_text = _read_prior_artifact(run_dir, "search_plan.yaml") or ""
        _pm = prompts or PromptManager()
        _overlay = _get_evolution_overlay(run_dir, "literature_collect")
        sp = _pm.for_stage("literature_collect", evolution_overlay=_overlay, topic=topic, plan_text=plan_text)
        resp = _chat_with_prompt(
            llm,
            sp.system,
            sp.user,
            json_mode=sp.json_mode,
            max_tokens=sp.max_tokens,
        )
        payload = _safe_json_loads(resp.content, {})
        if isinstance(payload, dict) and isinstance(payload.get("candidates"), list):
            candidates = [row for row in payload["candidates"] if isinstance(row, dict)]

    # --- Web search augmentation (Tavily/DDG + Google Scholar + Crawl4AI) ---
    web_context_parts: list[str] = []
    if config.web_search.enabled:
        try:
            from researchclaw.web.agent import WebSearchAgent

            tavily_key = config.web_search.tavily_api_key or os.environ.get(
                config.web_search.tavily_api_key_env, ""
            )
            web_agent = WebSearchAgent(
                tavily_api_key=tavily_key,
                enable_scholar=config.web_search.enable_scholar,
                enable_crawling=config.web_search.enable_crawling,
                enable_pdf=config.web_search.enable_pdf_extraction,
                max_web_results=config.web_search.max_web_results,
                max_scholar_results=config.web_search.max_scholar_results,
                max_crawl_urls=config.web_search.max_crawl_urls,
            )
            web_result = web_agent.search_and_extract(
                topic, search_queries=queries,
            )

            # Convert Google Scholar papers into candidates
            for sp in web_result.scholar_papers:
                _existing_titles = {
                    str(c.get("title", "")).lower().strip() for c in candidates
                }
                if sp.title.lower().strip() not in _existing_titles:
                    lit_paper = sp.to_literature_paper()
                    d = lit_paper.to_dict()
                    d["collected_at"] = _utcnow_iso()
                    candidates.append(d)
                    bibtex_entries.append(lit_paper.to_bibtex())

            # Save web search context for downstream stages
            web_context = web_result.to_context_string(max_length=20_000)
            if web_context.strip():
                (stage_dir / "web_context.md").write_text(
                    web_context, encoding="utf-8"
                )
                web_context_parts.append(web_context)

            # Save full web search metadata
            (stage_dir / "web_search_result.json").write_text(
                json.dumps(web_result.to_dict(), indent=2, default=str),
                encoding="utf-8",
            )

            logger.info(
                "[web-search] Added %d scholar papers, %d web results, %d crawled pages",
                len(web_result.scholar_papers),
                len(web_result.web_results),
                len(web_result.crawled_pages),
            )
        except Exception:  # noqa: BLE001
            logger.warning(
                "[web-search] Web search augmentation failed — continuing with academic APIs only",
                exc_info=True,
            )

    # --- Total failure: fail the stage, don't fabricate candidates ---
    # This used to fall back to fabricated "[Placeholder] Study N on {topic}"
    # entries with a fake example.org URL. Stage 5 (LITERATURE_SCREEN) has no
    # knowledge of the placeholder flag and would screen them exactly like
    # real papers, risking a knowledge card (Stage 6) and eventually a
    # citation for a paper that does not exist. By this point real search,
    # primary-source acquisition, the LLM-candidates fallback and web-search
    # augmentation have all been tried and produced nothing: that is a
    # genuine total failure to surface, not to paper over.
    if not candidates:
        logger.error(
            "Stage 4: All literature-acquisition paths failed (real search, "
            "primary-source acquisition, LLM-candidates fallback, web-search "
            "augmentation) — failing the stage instead of fabricating "
            "placeholder papers."
        )
        (stage_dir / "search_meta.json").write_text(
            json.dumps(
                {
                    "real_search": real_search_succeeded,
                    "queries_used": queries,
                    "year_min": year_min,
                    "total_candidates": 0,
                    "ts": _utcnow_iso(),
                    "note": "All acquisition paths failed; no candidates produced.",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return StageResult(
            stage=Stage.LITERATURE_COLLECT,
            status=StageStatus.FAILED,
            artifacts=("search_meta.json",),
            error=(
                "All literature-acquisition paths failed (real search, "
                "primary-source acquisition, LLM-candidates fallback, "
                "web-search augmentation) — zero candidates found."
            ),
            evidence_refs=("stage-04/search_meta.json",),
        )

    # --- Reuse candidates from this stage's own previous version, if any ---
    # If auto_version_completed_stage() snapshotted a prior completed run of
    # THIS stage (e.g. a manual --from-stage rerun), its candidates.jsonl is
    # sitting in stage-04_v{k}/. Those candidates already cost real API
    # calls to fetch; a candidate that still satisfies the *current*
    # year_min filter is still valid evidence and re-fetching it from
    # scratch would be pure waste. Only merge candidates that pass the
    # current filter — a source excluded by design (e.g. a tightened
    # year_min) must not sneak back in via the reuse path.
    reused_count = _merge_previous_version_candidates(
        run_dir, candidates, year_min=year_min, bibtex_entries=bibtex_entries
    )
    if reused_count:
        logger.info(
            "Stage 4: Reused %d candidate(s) from this stage's previous "
            "version (still valid under year_min=%s)",
            reused_count, year_min,
        )

    # Write candidates
    out = stage_dir / "candidates.jsonl"
    _write_jsonl(out, candidates)

    # BUG-50 fix: Generate BibTeX from candidates when real search failed
    # (LLM/placeholder fallback paths don't populate bibtex_entries)
    if not bibtex_entries and candidates:
        for c in candidates:
            if c.get("is_placeholder"):
                continue
            _ck = c.get("cite_key", "")
            if not _ck:
                # Derive cite_key from first author surname + year
                _authors = c.get("authors", [])
                _surname = "unknown"
                if isinstance(_authors, list) and _authors:
                    _a0 = _authors[0] if isinstance(_authors[0], str) else (_authors[0].get("name", "") if isinstance(_authors[0], dict) else "")
                    _surname = _a0.split()[-1].lower() if _a0.strip() else "unknown"
                _yr = c.get("year", 2024)
                _title_word = "".join(
                    w[0] for w in str(c.get("title", "study")).split()[:3]
                ).lower()
                _ck = f"{_surname}{_yr}{_title_word}"
            _title = c.get("title", "Untitled")
            _year = c.get("year", 2024)
            _author_str = ""
            _raw_authors = c.get("authors", [])
            if isinstance(_raw_authors, list):
                _names = []
                for _a in _raw_authors:
                    if isinstance(_a, str):
                        _names.append(_a)
                    elif isinstance(_a, dict):
                        _names.append(_a.get("name", ""))
                _author_str = " and ".join(n for n in _names if n)
            bibtex_entries.append(
                f"@article{{{_ck},\n"
                f"  title={{{_title}}},\n"
                f"  author={{{_author_str or 'Unknown'}}},\n"
                f"  year={{{_year}}},\n"
                f"  url={{{c.get('url', '')}}},\n"
                f"}}"
            )
        logger.info(
            "Stage 4: Generated %d BibTeX entries from candidates (fallback)",
            len(bibtex_entries),
        )

    # Write references.bib (F2.4)
    artifacts = ["candidates.jsonl"]
    if web_context_parts:
        artifacts.append("web_context.md")
    if (stage_dir / "web_search_result.json").exists():
        artifacts.append("web_search_result.json")
    if bibtex_entries:
        bib_content = "\n\n".join(bibtex_entries) + "\n"
        (stage_dir / "references.bib").write_text(bib_content, encoding="utf-8")
        artifacts.append("references.bib")
        logger.info(
            "Stage 4: Wrote %d BibTeX entries to references.bib", len(bibtex_entries)
        )

    # Write search metadata
    (stage_dir / "search_meta.json").write_text(
        json.dumps(
            {
                "real_search": real_search_succeeded,
                "queries_used": queries,
                "year_min": year_min,
                "total_candidates": len(candidates),
                "bibtex_entries": len(bibtex_entries),
                "ts": _utcnow_iso(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    artifacts.append("search_meta.json")

    return StageResult(
        stage=Stage.LITERATURE_COLLECT,
        status=StageStatus.DONE,
        artifacts=tuple(artifacts),
        evidence_refs=tuple(f"stage-04/{a}" for a in artifacts),
    )


_MAX_ABSTRACT_LEN = 800  # Truncate long abstracts to reduce token usage
_MAX_CANDIDATES_CHARS = 100_000  # Cap total candidates text sent to LLM


def _attempt_literature_widen(
    run_dir: Path,
    config: RCConfig,
    llm: LLMClient,
    pm: PromptManager,
    *,
    original_queries: list[str],
    year_min: int,
    existing_titles: set[str],
    target: int,
    current_count: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One bounded widen-and-re-search pass for a too-thin Stage 5 screen.

    Broadens the query set (rweb grounds/enables neighbor queries +
    `_expand_search_queries`-style broadened variants of the original
    queries) and relaxes `year_min` toward 0 (never tightens it),
    re-searches via the same real-API path Stage 4 uses, dedups against
    `existing_titles`, and runs one more focused LLM screen call over just
    the new candidates. Called at most once per Stage 5 execution — no
    internal loop, no recursion.

    Returns (newly_accepted_rows, widen_meta) — `widen_meta` is always
    returned, even when nothing was found, so `stage-05/widen_meta.json`
    documents what was tried.
    """
    from researchclaw.literature.search import search_papers_multi_query

    neighbor_candidates, neighbor_queries = (
        _load_rweb_neighbor_sources(config, run_dir)
        if config.literature_filters.enable_cross_paper_seeding
        else ([], [])
    )

    widened_year_min = 0 if year_min else year_min
    broadened = _expand_search_queries(original_queries, config.research.topic)
    seen_q = {q.lower() for q in original_queries}
    extra_queries: list[str] = []
    for q in [*neighbor_queries, *broadened]:
        q_norm = str(q).strip()
        if q_norm and q_norm.lower() not in seen_q:
            seen_q.add(q_norm.lower())
            extra_queries.append(q_norm)

    widen_meta: dict[str, Any] = {
        "triggered": bool(extra_queries),
        "pre_widen_shortlist_count": current_count,
        "target": target,
        "extra_queries": extra_queries,
        "widened_year_min": widened_year_min,
        "rweb_neighbor_candidates": len(neighbor_candidates),
        "new_candidates_fetched": 0,
        "new_candidates_accepted": 0,
    }
    if not extra_queries:
        widen_meta["reason"] = "no additional queries available (no rweb neighbors, no broadened variants)"
        return [], widen_meta

    try:
        papers = search_papers_multi_query(
            extra_queries,
            year_min=widened_year_min,
            **_literature_search_kwargs(config),
        )
    except Exception:  # noqa: BLE001
        logger.warning("Stage 5 widen: re-search failed", exc_info=True)
        widen_meta["reason"] = "re-search failed"
        return [], widen_meta

    new_candidates, _bib, _stats = _apply_post_collect_filters(
        papers, config.literature_filters
    )
    new_titles_seen = set(existing_titles)
    deduped_new: list[dict[str, Any]] = []
    for c in new_candidates:
        t = str(c.get("title", "")).lower().strip()
        if t and t not in new_titles_seen:
            new_titles_seen.add(t)
            deduped_new.append(c)
    for nc in neighbor_candidates:
        t = str(nc.get("title", "")).lower().strip()
        if t and t not in new_titles_seen:
            new_titles_seen.add(t)
            deduped_new.append(nc)

    widen_meta["new_candidates_fetched"] = len(deduped_new)
    if not deduped_new:
        widen_meta["reason"] = "no new candidates found after re-search + dedup"
        return [], widen_meta

    candidates_text = "\n".join(
        json.dumps(c, ensure_ascii=False) for c in deduped_new[:80]
    )
    _overlay = _get_evolution_overlay(run_dir, "literature_screen")
    sp = pm.for_stage(
        "literature_screen",
        evolution_overlay=_overlay,
        topic=config.research.topic,
        domains=", ".join(config.research.domains)
        if config.research.domains
        else "general",
        quality_threshold=config.research.quality_threshold,
        candidates_text=candidates_text,
    )
    resp = _chat_with_prompt(
        llm, sp.system, sp.user, json_mode=sp.json_mode, max_tokens=sp.max_tokens,
    )
    payload = _safe_json_loads(resp.content, {})
    raw = payload.get("shortlist") if isinstance(payload, dict) else None
    accepted = (
        [row for row in raw if isinstance(row, dict)]
        if isinstance(raw, list)
        else []
    )
    widen_meta["new_candidates_accepted"] = len(accepted)
    return accepted, widen_meta


def _execute_literature_screen(
    stage_dir: Path,
    run_dir: Path,
    config: RCConfig,
    adapters: AdapterBundle,
    *,
    llm: LLMClient | None = None,
    prompts: PromptManager | None = None,
) -> StageResult:
    candidates_text = _read_prior_artifact(run_dir, "candidates.jsonl") or ""

    # queries.json / year_min, needed only if a widen pass ends up required.
    _queries_data = _safe_json_loads(
        _read_prior_artifact(run_dir, "queries.json") or "{}", {}
    )
    _original_queries: list[str] = (
        _queries_data.get("queries", [])
        if isinstance(_queries_data, dict)
        else []
    )
    _year_min: int = (
        _queries_data.get("year_min", 0) if isinstance(_queries_data, dict) else 0
    ) or 0

    # On a Stage 5 rerun (e.g. a re-collect that widened the pool),
    # previously-accepted shortlist rows are carried forward unconditionally
    # rather than re-screened from a blank slate. A full-pool re-screen has no
    # memory of what it accepted last time and the LLM call is not
    # deterministic, so it is not guaranteed to end up a superset even when
    # the pool only grew; and every previously-accepted candidate would
    # otherwise still consume `_MAX_CANDIDATES_CHARS` budget a targeted rerun
    # would rather spend on its new candidates. Matched by cite_key, falling
    # back to normalised title for a keyless row.
    _prev_shortlist_by_key: dict[str, dict[str, Any]] = {}
    _prev_screen_dir = latest_own_version_dir(run_dir, int(Stage.LITERATURE_SCREEN))
    if _prev_screen_dir is not None:
        _prev_shortlist_path = _prev_screen_dir / "shortlist.jsonl"
        if _prev_shortlist_path.is_file():
            for _prow in _parse_jsonl_rows(_prev_shortlist_path.read_text(encoding="utf-8")):
                _pkey = (
                    str(_prow.get("cite_key", "")).strip()
                    or str(_prow.get("title", "")).lower().strip()
                )
                if _pkey:
                    _prev_shortlist_by_key[_pkey] = _prow
        if _prev_shortlist_by_key:
            logger.info(
                "Stage 5: %d previously-accepted shortlist row(s) will be "
                "carried forward; only candidates new since the previous "
                "version are screened",
                len(_prev_shortlist_by_key),
            )

    # --- P1-1: keyword relevance pre-filter ---
    # Before LLM screening, drop papers whose title+abstract share no keywords
    # with the research topic.  This catches cross-domain noise cheaply.
    topic_keywords = _extract_topic_keywords(
        config.research.topic, config.research.domains
    )
    filtered_rows: list[dict[str, Any]] = []
    dropped_count = 0
    _new_since_prev_count = 0
    for raw_line in candidates_text.strip().splitlines():
        row = _safe_json_loads(raw_line, {})
        if not isinstance(row, dict):
            continue
        _row_key = (
            str(row.get("cite_key", "")).strip()
            or str(row.get("title", "")).lower().strip()
        )
        if _row_key and _row_key in _prev_shortlist_by_key:
            continue  # already accepted last version; carried forward below
        _new_since_prev_count += 1
        title = str(row.get("title", "")).lower()
        abstract = str(row.get("abstract", "")).lower()
        text_blob = f"{title} {abstract}"
        overlap = sum(1 for kw in topic_keywords if kw in text_blob)
        # T2.2: Relaxed from ≥2 to ≥1 keyword hit — previous threshold was
        # too aggressive (94% rejection rate).  Single-keyword matches are
        # still screened by the LLM in the next step.
        if overlap >= 1:
            row["keyword_overlap"] = overlap
            filtered_rows.append(row)
        else:
            dropped_count += 1
    # If pre-filter dropped everything, fall back to original (safety valve)
    # -- but only when there were new candidates to fall back to. When every
    # candidate was already carried forward (_new_since_prev_count == 0) an
    # empty filtered_rows is correct: there is nothing new to screen.
    if not filtered_rows and _new_since_prev_count:
        filtered_rows = [
            r for r in _parse_jsonl_rows(candidates_text)
            if (
                str(r.get("cite_key", "")).strip()
                or str(r.get("title", "")).lower().strip()
            )
            not in _prev_shortlist_by_key
        ]
    # Sort by keyword overlap (descending) before the char cap below drops
    # anything — candidates arrive in raw search order (whichever query/
    # source happened to return them), not relevance order. Without this,
    # the _MAX_CANDIDATES_CHARS truncation can silently drop every relevant
    # paper while keeping only whatever off-topic results came first, and
    # the LLM correctly (but uselessly) rejects the truncated set it saw.
    filtered_rows.sort(key=lambda r: r.get("keyword_overlap", 0), reverse=True)
    # Truncate abstracts and strip authors to reduce token usage
    for row in filtered_rows:
        abstract = row.get("abstract", "")
        if isinstance(abstract, str) and len(abstract) > _MAX_ABSTRACT_LEN:
            row["abstract"] = abstract[:_MAX_ABSTRACT_LEN] + "..."
        # Strip authors list — not needed for screening and inflates tokens
        row.pop("authors", None)

    # Rebuild candidates_text from filtered rows
    candidates_text = "\n".join(
        json.dumps(r, ensure_ascii=False) for r in filtered_rows
    )
    # Cap total candidates text size to avoid blowing token budget
    if len(candidates_text) > _MAX_CANDIDATES_CHARS:
        # Truncate at newline boundary to avoid cutting mid-JSON-line
        candidates_text = candidates_text[:_MAX_CANDIDATES_CHARS].rsplit("\n", 1)[0]
        logger.info(
            "Candidates text truncated to %d chars for screening",
            len(candidates_text),
        )
    logger.info(
        "Domain pre-filter: kept %d, dropped %d (keywords: %s)",
        len(filtered_rows),
        dropped_count,
        topic_keywords[:8],
    )

    shortlist: list[dict[str, Any]] = []
    model_rejected_all = False
    parse_failed = False
    if llm is not None and _new_since_prev_count:
        _pm = prompts or PromptManager()
        _overlay = _get_evolution_overlay(run_dir, "literature_screen")
        sp = _pm.for_stage(
            "literature_screen",
            evolution_overlay=_overlay,
            topic=config.research.topic,
            domains=", ".join(config.research.domains)
            if config.research.domains
            else "general",
            quality_threshold=config.research.quality_threshold,
            candidates_text=candidates_text,
        )
        resp = _chat_with_prompt(
            llm,
            sp.system,
            sp.user,
            json_mode=sp.json_mode,
            max_tokens=sp.max_tokens,
        )
        payload = _safe_json_loads(resp.content, {})
        raw = payload.get("shortlist") if isinstance(payload, dict) else None
        if isinstance(raw, list):
            if len(raw) == 0:
                # Distinguish a valid strict-screen empty result from a
                # malformed list whose entries are not dicts.
                model_rejected_all = True
            else:
                shortlist = [row for row in raw if isinstance(row, dict)]
                if not shortlist:
                    parse_failed = True
        else:
            parse_failed = True
        # Debug: persist the raw model output + parse outcome so silent
        # template-fallbacks can be diagnosed (truncation? markdown fences?
        # malformed JSON?). The .txt file is the verbatim bytes; the .json
        # file is the structured outcome.
        try:
            (stage_dir / "screen_response.raw.txt").write_text(
                resp.content or "", encoding="utf-8"
            )
            (stage_dir / "screen_response.meta.json").write_text(
                json.dumps(
                    {
                        "response_length_chars": len(resp.content or ""),
                        "model": getattr(resp, "model", None),
                        "finish_reason": getattr(resp, "finish_reason", None),
                        "truncated": getattr(resp, "truncated", None),
                        "prompt_tokens": getattr(resp, "prompt_tokens", None),
                        "completion_tokens": getattr(resp, "completion_tokens", None),
                        "total_tokens": getattr(resp, "total_tokens", None),
                        "max_tokens_requested": sp.max_tokens,
                        "json_mode": sp.json_mode,
                        "candidates_text_chars": len(candidates_text),
                        "json_parse_ok": isinstance(payload, dict)
                        and bool(payload),
                        "shortlist_key_present": isinstance(payload, dict)
                        and "shortlist" in payload,
                        "shortlist_is_list": isinstance(raw, list),
                        "shortlist_length": len(raw) if isinstance(raw, list) else None,
                        "model_rejected_all": model_rejected_all,
                        "parse_failed": parse_failed,
                    },
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )
        except Exception:  # noqa: BLE001 — instrumentation must not break the stage
            logger.warning("Failed to persist screen LLM response", exc_info=True)
    # T2.2: Minimum shortlist size — backstop for sparse-pool runs, NOT a
    # target. The prompt asks the screener to aim for 30-60 papers; this
    # floor only kicks in if the model rejected aggressively or the
    # candidate pool was too thin. Supplemental rows are relevance-ranked
    # (see the backfill block below), so the quality dilution is bounded.
    # 25 so that even a backfilled shortlist meets stage 17's "cite 25-40
    # unique references" expectation.
    _MIN_SHORTLIST = 25
    if model_rejected_all and not _prev_shortlist_by_key:
        # Strict screen returned an empty shortlist — do not backfill with
        # rejected papers. Pause the pipeline so the user can decide whether
        # to refine the search or accept the rejection. When previously-
        # accepted rows exist (a rerun), the LLM rejecting every *new*
        # candidate is not a failure: nothing new qualified this time, so we
        # fall through and keep the carried-forward base instead of pausing a
        # pipeline that already has a healthy shortlist.
        (stage_dir / "screen_meta.json").write_text(
            json.dumps(
                {
                    "outcome": "model_rejected_all",
                    "candidates_screened": len(filtered_rows),
                    "shortlist_size": 0,
                    "note": (
                        "Strict screen returned empty shortlist. Pipeline paused; "
                        "consider rerunning SEARCH_STRATEGY with refined queries "
                        "before resuming."
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.warning(
            "Stage 5: model rejected all %d candidates — pausing pipeline",
            len(filtered_rows),
        )
        return StageResult(
            stage=Stage.LITERATURE_SCREEN,
            status=StageStatus.PAUSED,
            artifacts=("screen_meta.json",),
            error="Model returned empty shortlist after strict screening",
            evidence_refs=("stage-05/screen_meta.json",),
            decision="rejected_all",
        )

    # Merge carried-forward rows back in now, before the _MIN_SHORTLIST
    # backstop below: a healthy carried-forward base counts toward the floor,
    # so a rerun that found only a couple of new sources does not trigger an
    # unnecessary widen pass on top of them.
    if _prev_shortlist_by_key:
        _shortlist_keys = {
            str(s.get("cite_key", "")).strip() or str(s.get("title", "")).lower().strip()
            for s in shortlist
        }
        _carried_forward = 0
        for _pkey, _prow in _prev_shortlist_by_key.items():
            if _pkey not in _shortlist_keys:
                shortlist.append(_prow)
                _carried_forward += 1
        if _carried_forward:
            logger.info(
                "Stage 5: carried forward %d previously-accepted row(s) "
                "into this version's shortlist (%d newly accepted this run)",
                _carried_forward, len(shortlist) - _carried_forward,
            )

    widen_meta: dict[str, Any] | None = None
    if shortlist and len(shortlist) < _MIN_SHORTLIST and llm is not None:
        _pm_widen = prompts or PromptManager()
        _existing_titles_for_widen = {
            str(s.get("title", "")).lower().strip() for s in shortlist
        }
        _widen_accepted, widen_meta = _attempt_literature_widen(
            run_dir, config, llm, _pm_widen,
            original_queries=_original_queries,
            year_min=_year_min,
            existing_titles=_existing_titles_for_widen,
            target=_MIN_SHORTLIST,
            current_count=len(shortlist),
        )
        if _widen_accepted:
            for row in _widen_accepted:
                title_lower = str(row.get("title", "")).lower().strip()
                if title_lower and title_lower not in _existing_titles_for_widen:
                    row.setdefault("keep_reason", "Widen pass: re-search + re-screen")
                    shortlist.append(row)
                    _existing_titles_for_widen.add(title_lower)
            logger.info(
                "Stage 5: Widen pass added %d papers (%d -> %d, target %d)",
                len(_widen_accepted), widen_meta["pre_widen_shortlist_count"],
                len(shortlist), _MIN_SHORTLIST,
            )
        (stage_dir / "widen_meta.json").write_text(
            json.dumps(widen_meta, indent=2, default=str), encoding="utf-8",
        )

    shortlist_below_target = False
    if not shortlist:
        rows = (
            filtered_rows[:_MIN_SHORTLIST]
            if filtered_rows
            else _parse_jsonl_rows(candidates_text)[:_MIN_SHORTLIST]
        )
        for idx, item in enumerate(rows):
            item["relevance_score"] = round(0.75 - idx * 0.02, 3)
            item["quality_score"] = round(0.72 - idx * 0.015, 3)
            item["keep_reason"] = (
                "Template fallback (parse failure)"
                if parse_failed
                else "Template screened entry"
            )
            shortlist.append(item)
    elif len(shortlist) < _MIN_SHORTLIST:
        # T2.2/R1: LLM (plus the widen pass above) still returned too few —
        # backfill from filtered candidates, but only relevance-ranked ones
        # (keyword_overlap >= 2, stricter than the >= 1 bar that lets a row
        # into `filtered_rows` at all — a single shared generic word like
        # "study" or "analysis" is not enough to justify citing a paper),
        # and capped at `max_backfill_fraction` of the final shortlist so
        # padding can never dominate it. If the ranked pool can't fill even
        # the capped amount, accept a smaller-than-target shortlist rather
        # than lower the relevance bar further — flagged below.
        existing_titles = {
            str(s.get("title", "")).lower().strip() for s in shortlist
        }
        pre_backfill_count = len(shortlist)
        max_backfill = max(
            0,
            round(
                _MIN_SHORTLIST * config.literature_filters.max_backfill_fraction
            ),
        )
        backfill_budget = min(_MIN_SHORTLIST - pre_backfill_count, max_backfill)
        backfilled = 0
        for row in filtered_rows:
            if backfilled >= backfill_budget:
                break
            if row.get("keyword_overlap", 0) < 2:
                continue
            title_lower = str(row.get("title", "")).lower().strip()
            if title_lower and title_lower not in existing_titles:
                row.setdefault("relevance_score", 0.5)
                row.setdefault("quality_score", 0.5)
                row.setdefault(
                    "keep_reason",
                    "Supplemented (relevance-ranked, keyword_overlap>=2)",
                )
                shortlist.append(row)
                existing_titles.add(title_lower)
                backfilled += 1
        if len(shortlist) < _MIN_SHORTLIST:
            shortlist_below_target = True
        logger.info(
            "Stage 5: Backfilled %d relevance-ranked papers (%d -> %d, "
            "target %d, capped at %d)%s",
            backfilled, pre_backfill_count, len(shortlist), _MIN_SHORTLIST,
            max_backfill,
            " — BELOW TARGET, accepted smaller shortlist" if shortlist_below_target else "",
        )
    # preserve_seeds: merge all seed-file papers into the shortlist so the
    # screener cannot drop canonical foundational works.
    if config.literature_filters.preserve_seeds and config.literature_filters.seed_file:
        try:
            from researchclaw.data import load_all_seed_papers as _load_seeds
            _seed_papers = _load_seeds(config.literature_filters.seed_file)
            _existing = {str(s.get("title", "")).lower().strip() for s in shortlist}
            _preserved = 0
            for sp in _seed_papers:
                title = sp.get("title", "")
                if not title or title.lower().strip() in _existing:
                    continue
                _real_abstract = str(sp.get("abstract", "")).strip()
                shortlist.append({
                    "id": f"seed-{sp.get('cite_key', sp.get('key', ''))}",
                    "title": title,
                    "authors": sp.get("authors", ""),
                    "year": sp.get("year", ""),
                    "venue": sp.get("venue", sp.get("journal", sp.get("publisher", ""))),
                    "cite_key": sp.get("cite_key", sp.get("key", "")),
                    "abstract": _real_abstract or f"Seeded foundational paper. {sp.get('relevance', '')}".strip(),
                    # True only when the seed file supplies the paper's actual
                    # abstract; the synthesized "Seeded foundational paper..."
                    # text is curatorial commentary, not extractable content —
                    # stage 6 uses this to decide LLM extraction vs. a
                    # code-generated bibliographic card.
                    "abstract_is_real": bool(_real_abstract),
                    "relevance_note": sp.get("relevance", ""),
                    "relevance_score": 1.0,
                    "quality_score": 1.0,
                    "keep_reason": "preserve_seeds: retained from seed file regardless of screener",
                    "source": "seed_preserved",
                    # url/doi are carried through so a seeded primary source
                    # (e.g. an archive.org full-text link) stays fetchable
                    # downstream instead of reducing to a bare reference.
                    "url": sp.get("url", ""),
                    "doi": sp.get("doi", ""),
                })
                _existing.add(title.lower().strip())
                _preserved += 1
            if _preserved:
                logger.info("Stage 5: preserve_seeds merged %d seed papers into shortlist", _preserved)
        except Exception:  # noqa: BLE001
            logger.warning("preserve_seeds: failed to load seed file", exc_info=True)

    out = stage_dir / "shortlist.jsonl"
    _write_jsonl(out, shortlist)

    _backfilled_count = sum(
        1 for s in shortlist
        if str(s.get("keep_reason", "")).startswith("Supplemented")
    )
    (stage_dir / "screen_meta.json").write_text(
        json.dumps(
            {
                "outcome": "ok",
                "shortlist_size": len(shortlist),
                "target": _MIN_SHORTLIST,
                "backfilled_count": _backfilled_count,
                "backfilled_fraction": (
                    round(_backfilled_count / len(shortlist), 3) if shortlist else 0.0
                ),
                "shortlist_below_target": shortlist_below_target,
                "widen_pass_triggered": widen_meta is not None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    _artifacts = ["shortlist.jsonl", "screen_meta.json"]
    if widen_meta is not None:
        _artifacts.append("widen_meta.json")
    return StageResult(
        stage=Stage.LITERATURE_SCREEN,
        status=StageStatus.DONE,
        artifacts=tuple(_artifacts),
        evidence_refs=tuple(f"stage-05/{a}" for a in _artifacts),
    )


def _execute_knowledge_extract(
    stage_dir: Path,
    run_dir: Path,
    config: RCConfig,
    adapters: AdapterBundle,
    *,
    llm: LLMClient | None = None,
    prompts: PromptManager | None = None,
) -> StageResult:
    shortlist = _read_prior_artifact(run_dir, "shortlist.jsonl") or ""

    # IMP-21: Defensive gate — refuse to run on an empty/missing shortlist.
    # Stage 5 (LITERATURE_SCREEN) returns PAUSED with decision="rejected_all"
    # when its strict screen rejects all candidates, in which case no
    # shortlist.jsonl is written. Without this gate, Stage 6 spends an LLM
    # turn extracting knowledge cards from empty input, produces low-quality
    # fallback cards, and lets downstream stages cascade on garbage.
    #
    # We return PAUSED (mirroring Stage 5's pattern) rather than
    # BLOCKED_APPROVAL because the runner halts on PAUSED unconditionally
    # (runner.py: ``if result.status == StageStatus.PAUSED: break``), whereas
    # BLOCKED_APPROVAL only halts when ``stop_on_gate=True`` — and
    # ``--auto-approve`` explicitly sets ``stop_on_gate=False``, which is
    # the exact scenario this gate must prevent the cascade for.
    if not _parse_jsonl_rows(shortlist):
        logger.warning(
            "Stage 6: shortlist.jsonl is empty or missing — Stage 5 likely "
            "rejected all candidates. Refusing to extract from empty input."
        )
        (stage_dir / "knowledge_meta.json").write_text(
            json.dumps(
                {
                    "outcome": "upstream_empty_shortlist",
                    "shortlist_rows": 0,
                    "note": (
                        "Stage 6 (knowledge_extract) requires a non-empty "
                        "shortlist.jsonl from Stage 5 (literature_screen). "
                        "Resolve Stage 5 (refine search queries, manually "
                        "approve a shortlist, or restart from "
                        "search_strategy) before resuming."
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return StageResult(
            stage=Stage.KNOWLEDGE_EXTRACT,
            status=StageStatus.PAUSED,
            artifacts=("knowledge_meta.json",),
            error=(
                "Cannot extract knowledge cards: shortlist.jsonl is empty "
                "or missing. Resolve Stage 5 (literature_screen) first."
            ),
            evidence_refs=("stage-06/knowledge_meta.json",),
            decision="upstream_blocked",
        )

    # Look up each shortlisted row's url/doi by cite_key so cards can be
    # backed by cached full text (see web/source_cache.py) rather than only
    # the LLM-extracted abstract summary.
    _shortlist_rows = _parse_jsonl_rows(shortlist)
    _source_by_cite_key: dict[str, dict[str, str]] = {}
    _scores_by_cite_key: dict[str, dict[str, float]] = {}
    for _row in _shortlist_rows:
        _ck = str(_row.get("cite_key", "")).strip()
        if _ck:
            _source_by_cite_key[_ck] = {
                "url": str(_row.get("url", "")).strip(),
                "doi": str(_row.get("doi", "")).strip(),
            }
            # Kept in a sidecar rather than in the card .md files, which are
            # sent verbatim as LLM context downstream.
            try:
                _scores_by_cite_key[_ck] = {
                    "relevance_score": float(_row.get("relevance_score", 0.0) or 0.0),
                    "quality_score": float(_row.get("quality_score", 0.0) or 0.0),
                }
            except (TypeError, ValueError):
                _scores_by_cite_key[_ck] = {"relevance_score": 0.0, "quality_score": 0.0}

    # Web context from Stage 4, if available; appended to the LLM shortlist
    # below, only when there is something left to extract.
    web_context = _read_prior_artifact(run_dir, "web_context.md") or ""

    cards_dir = stage_dir / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)

    # Reuse cards from this stage's own previous version, if any.
    # auto_version_completed_stage() snapshots a prior completed run of
    # THIS stage to stage-06_v{k}/ before re-execution, so a manual rerun
    # otherwise starts cards_dir empty and re-extracts (LLM call) every
    # source from scratch, including ones that reappear unchanged in the new
    # shortlist. Card reuse is strictly additive: every prior card is copied
    # forward regardless of whether its cite_key is still in the current
    # shortlist. A source a shortlist rerun drops is very often a
    # screening/dedup artifact rather than a deliberate exclusion, and
    # losing its card permanently compounds an invisible mistake. Downstream
    # stages are free to ignore a card that no longer matches the current
    # shortlist: a cheap, visible filtering decision, unlike silent deletion.
    _prev_cards_dir = latest_own_version_dir(run_dir, int(Stage.KNOWLEDGE_EXTRACT))
    if _prev_cards_dir is not None:
        import shutil as _shutil
        _prev_cards_subdir = _prev_cards_dir / "cards"
        _reused_cards = 0
        for _prev_card in sorted(_prev_cards_subdir.glob("*.md")) if _prev_cards_subdir.is_dir() else []:
            _dest = cards_dir / _prev_card.name
            if _dest.exists():
                continue
            _shutil.copy2(_prev_card, _dest)
            _reused_cards += 1
        if _reused_cards:
            logger.info(
                "Stage 6: Carried forward %d card(s) from this stage's "
                "previous version (additive — kept even if no longer in "
                "the current shortlist)",
                _reused_cards,
            )
        # Scores travel with the cards across the same rerun chain: merge
        # the previous version's card_scores.json forward, current run's
        # value wins on conflict (a re-screened source may have gotten a
        # revised score).
        _prev_scores_path = _prev_cards_dir / "card_scores.json"
        if _prev_scores_path.is_file():
            try:
                _prev_scores = json.loads(_prev_scores_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                _prev_scores = {}
            for _ck, _sc in _prev_scores.items():
                _scores_by_cite_key.setdefault(_ck, _sc)

    # Non-computational domains get a card schema built around argument and
    # evidence rather than problem/method/data/metrics — see the matching
    # knowledge_extract override in prompts/history.py and prompts/theory.py.
    from researchclaw.pipeline._domain import resolve_evidence_method
    _evidence_method_ke = resolve_evidence_method(config, run_dir)
    if _evidence_method_ke == "derived":
        _card_fields = ("cite_key", "thesis", "derivation_approach", "key_premises",
                        "prior_framework", "counterarguments", "citation")
    elif _evidence_method_ke == "historic":
        _card_fields = ("cite_key", "thesis", "argument_structure", "key_passages",
                        "historiographical_context", "counterarguments", "citation")
    else:
        _card_fields = ("cite_key", "problem", "method", "data", "metrics", "findings",
                        "limitations", "citation")

    # Resume support: a card already on disk with every required field for
    # the current schema populated is left untouched — its cite_key is
    # excluded from the LLM prompt and the fallback loops below, so a
    # resumed run (e.g. after a mid-stage failure, or a deliberate re-run
    # following a schema/profile change) only pays for what's actually
    # missing or incomplete rather than regenerating every card from
    # scratch. Cards are never deleted here for merely falling out of the
    # current shortlist (kept additive — see the copy-forward above); only
    # genuinely malformed/keyless files are removed, which also cleans up
    # the pre-cite_key-filename naming convention (`card-N.md` / `N.md`,
    # which has no Cite_Key field and so is never in _source_by_cite_key).
    _existing_complete_keys: set[str] = set()
    for _card_path in sorted(cards_dir.glob("*.md")):
        _parsed_card = _parse_card_markdown(_card_path.read_text(encoding="utf-8"))
        _existing_key = _parsed_card.get("cite_key", "").strip()
        if not _existing_key:
            _card_path.unlink()
            continue
        if _existing_key not in _source_by_cite_key:
            # No longer in the current shortlist — kept on disk (additive),
            # but not eligible to be skipped-as-complete against a schema
            # driven by rows that no longer include it.
            continue
        if _card_is_complete(_parsed_card, _card_fields):
            _existing_complete_keys.add(_existing_key)

    _all_rows = _shortlist_rows
    _pending_rows = [
        row for row in _all_rows
        if str(row.get("cite_key", "")).strip() not in _existing_complete_keys
    ]
    shortlist = "\n".join(json.dumps(row, ensure_ascii=False) for row in _pending_rows)
    if web_context and _pending_rows:
        shortlist = shortlist + "\n\n--- Web Search Context ---\n" + web_context[:10_000]

    cards: list[dict[str, Any]] = []
    if llm is not None and _pending_rows:
        _pm = prompts or PromptManager()
        _overlay = _get_evolution_overlay(run_dir, "knowledge_extract")
        sp = _pm.for_stage("knowledge_extract", evolution_overlay=_overlay, shortlist=shortlist)
        resp = _chat_with_prompt(
            llm,
            sp.system,
            sp.user,
            json_mode=sp.json_mode,
            max_tokens=sp.max_tokens,
        )
        payload = _safe_json_loads(resp.content, {})
        if isinstance(payload, dict) and isinstance(payload.get("cards"), list):
            cards = [item for item in payload["cards"] if isinstance(item, dict)]
    if not cards and _pending_rows:
        rows = _pending_rows
        for idx, paper in enumerate(rows[:6]):
            title = str(paper.get("title", f"Paper {idx + 1}"))
            if _evidence_method_ke == "derived":
                card = {
                    "card_id": f"card-{idx + 1}",
                    "title": title,
                    "thesis": f"How this source bears on {config.research.topic}",
                    "derivation_approach": "Template derivation summary",
                    "key_premises": "Template key premise",
                    "prior_framework": "Template prior framework",
                    "counterarguments": "Template counterargument",
                    "citation": str(paper.get("url", "")),
                    "cite_key": str(paper.get("cite_key", "")),
                }
            elif _evidence_method_ke == "historic":
                card = {
                    "card_id": f"card-{idx + 1}",
                    "title": title,
                    "thesis": f"How this source bears on {config.research.topic}",
                    "argument_structure": "Template argument summary",
                    "key_passages": "Template key passage",
                    "historiographical_context": "Template context",
                    "counterarguments": "Template counterargument",
                    "citation": str(paper.get("url", "")),
                    "cite_key": str(paper.get("cite_key", "")),
                }
            else:
                card = {
                    "card_id": f"card-{idx + 1}",
                    "title": title,
                    "problem": f"How to improve {config.research.topic}",
                    "method": "Template method summary",
                    "data": "Template dataset",
                    "metrics": "Template metric",
                    "findings": "Template key finding",
                    "limitations": "Template limitation",
                    "citation": str(paper.get("url", "")),
                    "cite_key": str(paper.get("cite_key", "")),
                }
            cards.append(card)

    # Ensure every seed-preserved shortlist row gets a card even when the LLM
    # skips it — it reliably does, since the seed "abstract" is curatorial
    # commentary (why the paper matters), not the paper's actual abstract,
    # and the model correctly declines to fabricate content from it. Seeds
    # with a genuine `abstract_is_real` were already offered to the LLM like
    # any other row; only rows still missing a card after that get a
    # code-generated bibliographic card here.
    _covered_keys = _existing_complete_keys | {
        str(c.get("cite_key", "")).strip() for c in cards if c.get("cite_key")
    }
    for _row in _pending_rows:
        if _row.get("source") != "seed_preserved":
            continue
        _cite_key = str(_row.get("cite_key", "")).strip()
        if not _cite_key or _cite_key in _covered_keys:
            continue
        seed_card: dict[str, Any] = {
            k: "Not applicable: full text not retrieved for this seed entry"
            for k in _card_fields
        }
        _note = str(_row.get("relevance_note", "")).strip() or "See relevance note in seed file"
        seed_card[("thesis" if "thesis" in _card_fields else "findings")] = _note
        if "limitations" in _card_fields:
            seed_card["limitations"] = (
                "Card is bibliographic only; no abstract was available to extract from"
            )
        seed_card.update({
            "cite_key": _cite_key,
            "title": _row.get("title", ""),
            "citation": (
                f"{_row.get('authors', '')} ({_row.get('year', '')}). "
                f"{_row.get('title', '')}. {_row.get('venue', '')}"
            ).strip(),
        })
        cards.append(seed_card)
        _covered_keys.add(_cite_key)

    # Fetch and cache each source's full text (see web/source_cache.py) so
    # cards can point at real text on disk instead of only an LLM-extracted
    # abstract summary. The cache lives at <artifacts>/sources/ (a sibling of
    # the run dir), so a source already fetched by another run is reused.
    _fetch_mode = config.literature_filters.fetch_full_text
    if _fetch_mode == "always" or (
        _fetch_mode == "auto" and _evidence_method_ke == "historic"
    ):
        _fetch_full_text_into_cards(
            cards,
            _source_by_cite_key,
            artifacts_dir=run_dir.parent,
            # A research-web paper's stable id; otherwise the run directory name.
            run_id=config.research_web.paper_id or run_dir.name,
            budget_sec=config.literature_filters.fetch_full_text_budget_sec,
        )

    # Card filenames are derived from `cite_key` so they collate
    # alphabetically by author-year — matching how every other reference is
    # surfaced (shortlist.jsonl, references.bib, synthesis citations). The
    # LLM-emitted `card_id` is only a fallback when cite_key is missing;
    # bare ordinal `card-N` is the last resort.
    _used: set[str] = set()
    for idx, card in enumerate(cards):
        cite_key_raw = str(card.get("cite_key", "")).strip()
        if cite_key_raw:
            base = _safe_filename(cite_key_raw)
        else:
            fallback = str(card.get("card_id", "")).strip() or f"card-{idx + 1}"
            base = _safe_filename(fallback)
        # Disambiguate when multiple cards share a cite_key (e.g. two extracts
        # from the same paper, or the LLM accidentally produced a duplicate).
        name = base
        suffix = 2
        while name in _used:
            name = f"{base}_{suffix:02d}"
            suffix += 1
        _used.add(name)
        parts = [f"# {card.get('title', name)}", ""]
        for key in (*_card_fields, "source_path"):
            parts.append(f"## {key.title()}")
            parts.append(str(card.get(key, "")))
            parts.append("")
        (cards_dir / f"{name}.md").write_text("\n".join(parts), encoding="utf-8")

    (stage_dir / "card_scores.json").write_text(
        json.dumps(_scores_by_cite_key, indent=2, sort_keys=True), encoding="utf-8",
    )
    return StageResult(
        stage=Stage.KNOWLEDGE_EXTRACT,
        status=StageStatus.DONE,
        artifacts=("cards/", "card_scores.json"),
        evidence_refs=("stage-06/cards/", "stage-06/card_scores.json"),
    )
