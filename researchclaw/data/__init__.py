"""Static data assets for the ResearchClaw pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Framework documentation
# ---------------------------------------------------------------------------

_FRAMEWORK_DOCS_DIR = Path(__file__).parent / "framework_docs"

# Map of framework identifier -> (doc filename, keyword patterns for detection)
_FRAMEWORK_REGISTRY: dict[str, dict[str, Any]] = {
    "trl": {
        "file": "trl.md",
        "keywords": ["trl", "sft", "dpo", "grpo", "ppo trainer", "rlhf",
                      "sfttrainer", "dpotrainer", "grpotrainer"],
    },
    "peft": {
        "file": "peft.md",
        "keywords": ["peft", "lora", "qlora", "adapter", "low-rank",
                      "parameter-efficient", "dora"],
    },
    "transformers_training": {
        "file": "transformers_training.md",
        "keywords": ["transformers", "huggingface", "trainer", "trainingarguments",
                      "automodel", "fine-tun"],
    },
    "llamafactory": {
        "file": "llamafactory.md",
        "keywords": ["llamafactory", "llama-factory", "llama factory"],
    },
    "axolotl": {
        "file": "axolotl.md",
        "keywords": ["axolotl"],
    },
}


def detect_frameworks(topic: str, hypothesis: str = "", plan: str = "") -> list[str]:
    """Detect which ML training frameworks are relevant based on topic/hypothesis/plan.

    Returns a list of framework identifiers (e.g., ["trl", "peft"]).
    """
    combined = (topic + " " + hypothesis + " " + plan).lower()
    matched: list[str] = []
    for fw_id, info in _FRAMEWORK_REGISTRY.items():
        for kw in info["keywords"]:
            if kw in combined:
                matched.append(fw_id)
                break
    return matched


def load_framework_docs(framework_ids: list[str], max_chars: int = 8000) -> str:
    """Load and concatenate framework API documentation for the given IDs.

    Returns a single string with all relevant docs, truncated to max_chars
    to avoid overwhelming the prompt context.
    """
    parts: list[str] = []
    total = 0
    for fw_id in framework_ids:
        info = _FRAMEWORK_REGISTRY.get(fw_id)
        if not info:
            continue
        doc_path = _FRAMEWORK_DOCS_DIR / info["file"]
        if not doc_path.exists():
            logger.warning("Framework doc not found: %s", doc_path)
            continue
        content = doc_path.read_text(encoding="utf-8")
        if total + len(content) > max_chars:
            remaining = max_chars - total
            if remaining > 500:
                content = content[:remaining] + "\n... (truncated)\n"
            else:
                break
        parts.append(content)
        total += len(content)

    if not parts:
        return ""

    header = (
        "\n## Framework API Documentation (auto-detected)\n"
        "The following API references are relevant to your experiment. "
        "Use these exact APIs and patterns — do NOT guess the API.\n\n"
    )
    return header + "\n---\n\n".join(parts)

_SEMINAL_PAPERS_PATH = Path(__file__).parent / "seminal_papers.yaml"
_CACHE: list[dict[str, Any]] | None = None
# (resolved path, mtime_ns) -> parsed rows, so an edited seed file is re-read.
_FILE_CACHE: dict[tuple[str, int], list[dict[str, Any]]] = {}


def _cached_seed_rows(path: Path) -> list[dict[str, Any]]:
    """Parsed rows of a per-project seed file, cached until the file changes.

    Rows are copied so a caller that mutates a row cannot poison the cache.
    """
    try:
        key = (str(path.resolve()), path.stat().st_mtime_ns)
    except OSError:
        return []
    if key not in _FILE_CACHE:
        _FILE_CACHE[key] = _load_yaml_papers(path)
    return [dict(row) for row in _FILE_CACHE[key]]


def _load_yaml_papers(path: Path) -> list[dict[str, Any]]:
    """Load a seminal-papers YAML file. Returns [] on failure.

    Accepts top-level key ``papers:`` or ``seeds:`` (per-project seed
    files may use ``seeds:``; the global default uses ``papers:``).  Also
    normalises ``id`` → ``cite_key`` so downstream code has one field to
    check regardless of which seed format was used.
    """
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        logger.warning("Failed to load seminal-papers YAML: %s", path, exc_info=True)
        return []
    if not isinstance(data, dict):
        return []
    rows = data.get("papers") or data.get("seeds") or []
    if not isinstance(rows, list):
        return []
    # Normalise: promote id → cite_key when cite_key absent, skip section headers
    normalised = []
    for row in rows:
        if not isinstance(row, dict) or "title" not in row:
            continue  # section-header dicts (e.g. {"section": "..."})
        if "cite_key" not in row:
            if "id" in row:
                row = dict(row, cite_key=row["id"])
            elif "key" in row:
                row = dict(row, cite_key=row["key"])
        normalised.append(row)
    return normalised


def _load_all() -> list[dict[str, Any]]:
    """Load and cache the GLOBAL seminal papers list (ML-domain default)."""
    global _CACHE  # noqa: PLW0603
    if _CACHE is None:
        _CACHE = _load_yaml_papers(_SEMINAL_PAPERS_PATH)
    return _CACHE


def load_all_seed_papers(seed_path: str | Path) -> list[dict[str, Any]]:
    """Return every paper in *seed_path* without keyword filtering.

    Used by preserve_seeds to guarantee all seeded works reach the
    shortlist regardless of topic-keyword matching.
    """
    path = Path(str(seed_path)).expanduser()
    if not path.is_file():
        logger.warning("load_all_seed_papers: %s not found", seed_path)
        return []
    return _cached_seed_rows(path)


def load_seminal_papers(
    topic: str,
    *,
    seed_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return seminal papers whose keywords overlap with *topic*.

    Each returned dict has: title, authors, year, venue, cite_key, keywords.
    Matching is case-insensitive substring on the topic string.

    When ``seed_path`` is provided and the file exists, that YAML
    REPLACES the global default rather than stacking on top of it. This
    matters: the global default is ML-domain and substring-matches generic
    phrases like "generative model", which other fields use with a different
    meaning. Projects outside ML should hand-curate their own seed and pass
    it explicitly so the ML defaults do not leak in.

    When ``seed_path`` is None / empty, the global default is used. When it
    is set but the file is missing, NO papers are returned (and an error is
    logged): silently falling back to the ML default would reintroduce the
    cross-domain contamination the explicit seed file exists to prevent.
    """
    if seed_path:
        path = Path(str(seed_path)).expanduser()
        if path.is_file():
            all_papers = _cached_seed_rows(path)
            logger.debug(
                "load_seminal_papers: using per-config seed %s (%d papers)",
                path, len(all_papers),
            )
        else:
            logger.error(
                "load_seminal_papers: seed_file %s not found; returning no "
                "seminal papers rather than the global ML default",
                seed_path,
            )
            all_papers = []
    else:
        all_papers = _load_all()

    topic_lower = topic.lower()
    matched: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    for paper in all_papers:
        keywords = paper.get("keywords", [])
        if not isinstance(keywords, list):
            continue
        for kw in keywords:
            if isinstance(kw, str) and kw.lower() in topic_lower:
                ck = paper.get("cite_key", "")
                if ck not in seen_keys:
                    seen_keys.add(ck)
                    matched.append(paper)
                break

    logger.debug(
        "load_seminal_papers(%r): matched %d papers", topic, len(matched)
    )
    return matched
