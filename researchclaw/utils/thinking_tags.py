"""Strip reasoning artifacts from LLM output before they leak into papers.

Handles ALL known thinking/reasoning formats:
- ``<think>...</think>`` -- DeepSeek-R1, QwQ, Gemini 2.5 format
- ``[thinking] ...`` -- Claude Code / ACP output format (bracket-style)
- Insight blocks -- Claude Code explanatory mode decorators
- ``[plan] ...`` -- Claude Code plan mode markers
- ``[tool] ...`` -- ACP tool invocation output
- ``[client] ...``, ``[acpx] ...``, ``[done] ...`` -- acpx metadata

Without this stripping, these artifacts contaminate:
- Paper drafts (LaTeX / Markdown)
- Generated experiment code
- YAML/JSON responses (search plans, experiment plans)
- Citation references

Usage::

    from researchclaw.utils.thinking_tags import strip_thinking_tags

    clean = strip_thinking_tags(raw_llm_output)
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Preventive counterpart to detect_output_style_contamination() below: tell
# a headless completion call up front that it is one, instead of only
# catching the failure after the fact. See that function's docstring for the
# failure mode (an agentic backend's baked-in persona answering in its own
# conversational register regardless of the prompt's content).
# ---------------------------------------------------------------------------

NONINTERACTIVE_COMPLETION_NOTICE = (
    "This is a single, non-interactive text-completion call, not an "
    "interactive coding session: you have no tools available (no file "
    "read/write, no Bash, no MCP servers such as Claude Docs), there is no "
    "document, artifact, or file for you to create, open, or link to, and "
    "no further turn in which to continue the work. Respond with the "
    "requested content itself — the complete, raw text the prompt asked "
    "for, in the format asked for — as the entire text of your reply. "
    "Whatever you return is used verbatim as the finished artifact, so do "
    "not narrate that it is ready, ask what to do next, offer to "
    "write/save/revise it in a follow-up turn, or reference Claude Docs, "
    "claude.ai, or any artifact link."
)


def with_noninteractive_notice(
    system: str | None, *, json_mode: bool = False
) -> str | None:
    """Append :data:`NONINTERACTIVE_COMPLETION_NOTICE` to *system*.

    Skipped when *json_mode* is set — a JSON response can't drift into
    conversational prose the way free text can, so the notice would only
    add noise. Meant for agentic backends (ACP, ``claude_cli``), whose
    ``chat()`` calls this on its ``system`` argument so every call site gets
    the notice without per-prompt copy-pasting. Plain completion APIs have
    no such persona and do not need it.
    """
    if json_mode:
        return system
    if not system:
        return NONINTERACTIVE_COMPLETION_NOTICE
    return f"{system}\n\n{NONINTERACTIVE_COMPLETION_NOTICE}"


# ---------------------------------------------------------------------------
# Pattern 1: XML-style <think>...</think> (DeepSeek-R1, QwQ, Gemini)
# ---------------------------------------------------------------------------

_THINK_BLOCK_RE = re.compile(
    r"<think>.*?</think>",
    re.DOTALL | re.IGNORECASE,
)
_THINK_UNCLOSED_RE = re.compile(
    r"<think>.*",
    re.DOTALL | re.IGNORECASE,
)
_THINK_STRAY_CLOSE_RE = re.compile(
    r"</think>",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Pattern 2: [thinking] blocks (Claude Code / ACP)
# ---------------------------------------------------------------------------

_BRACKET_THINKING_RE = re.compile(
    r"\[thinking\].*?(?=\n\n(?!\[thinking\])|\n(?:#{1,3}\s)|\n```|\Z)",
    re.DOTALL | re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Pattern 3: Insight blocks (Claude Code explanatory style)
# ---------------------------------------------------------------------------

_INSIGHT_BLOCK_RE = re.compile(
    r"`[*\u2605]\s*Insight[^`]*`\s*\n.*?`[\u2500-]+`",
    re.DOTALL,
)
_INSIGHT_ASCII_RE = re.compile(
    r"`\*\s*Insight[-]+`\s*\n.*?`[-]+`",
    re.DOTALL,
)

# ---------------------------------------------------------------------------
# Pattern 4: [plan] blocks (Claude Code plan mode)
# ---------------------------------------------------------------------------

_PLAN_BLOCK_RE = re.compile(
    r"\[plan\].*?(?=\n\n|\Z)",
    re.DOTALL,
)

# ---------------------------------------------------------------------------
# Pattern 5: ACP/acpx metadata lines
# ---------------------------------------------------------------------------

_ACPX_LINE_RE = re.compile(
    r"^\[(client|acpx|tool|done)\](?!\().*$",
    re.MULTILINE | re.IGNORECASE,
)


def strip_thinking_tags(text: str) -> str:
    """Remove all reasoning artifacts from LLM output.

    Handles XML <think> tags, bracket [thinking] blocks, insight
    decorators, plan markers, and acpx metadata.

    Returns cleaned text suitable for paper drafts, code, or YAML/JSON.
    """
    if not text:
        return text

    result = text

    # Phase 1: XML <think>...</think> blocks
    if "think" in result.lower():
        result = _THINK_BLOCK_RE.sub("", result)
        result = _THINK_UNCLOSED_RE.sub("", result)
        result = _THINK_STRAY_CLOSE_RE.sub("", result)

    # Phase 2: [thinking] blocks (ACP/Claude Code)
    if "[thinking]" in result.lower():
        result = _BRACKET_THINKING_RE.sub("", result)
        result = re.sub(
            r"^\[thinking\].*$", "", result,
            flags=re.MULTILINE | re.IGNORECASE,
        )

    # Phase 3: Insight blocks
    result = _INSIGHT_BLOCK_RE.sub("", result)
    result = _INSIGHT_ASCII_RE.sub("", result)

    # Phase 4: [plan] blocks
    if "[plan]" in result.lower():
        result = _PLAN_BLOCK_RE.sub("", result)

    # Phase 5: acpx metadata lines
    result = _ACPX_LINE_RE.sub("", result)

    # Phase 6: Clean up artifacts.
    #
    # Only run when something was actually removed. Collapsing blank lines is
    # there to close the gaps stripping leaves behind — applied to text that
    # had no reasoning artifacts in the first place it is pure damage, e.g. it
    # rewrites the PEP 8 two-blank-line separator in generated Python to one.
    # Leaving clean input byte-for-byte untouched keeps this safe to call on
    # every response by default.
    if result == text:
        return result

    result = re.sub(r"^`[\u2500-]+`\s*$", "", result, flags=re.MULTILINE)
    result = re.sub(r"^`[-]{20,}`\s*$", "", result, flags=re.MULTILINE)

    # Collapse excessive blank lines
    result = re.sub(r"\n{3,}", "\n\n", result)

    return result.strip()


# ---------------------------------------------------------------------------
# Output-style contamination detection
# ---------------------------------------------------------------------------
#
# Distinct from the stripping above: these markers get woven *inline* into
# otherwise plausible prose, or stand in for the entire response, so there is
# no way to strip just the marker without leaving mangled or empty output
# behind. The only safe move is to detect it and reject the whole response
# (the agentic backends raise on a match rather than persist it).
#
# Two root causes produce these markers:
#   1. An agentic backend inherits Claude Code's *ambient* project/local
#      ``outputStyle`` (e.g. an interactive "Learning"/"Explanatory" style)
#      instead of running as a plain, unstyled pipeline call. Produces the
#      TODO(human) / Learn by Doing / Insight-callout markers.
#   2. The backend runs a real coding agent as a single-turn completion
#      engine; regardless of outputStyle, its baked-in persona can answer in
#      an end-of-turn conversational register ("The outline is complete --
#      read it over, edit inline, or comment and I'll revise.") instead of
#      emitting the document the prompt asked for. Variants: claiming it has
#      no file read/write tool, asking to be pointed at content already
#      inlined in the prompt, offering to write the result in a follow-up
#      turn, or linking to a fabricated claude.ai artifact.

_CONVERSATIONAL_WRAPUP_RE = re.compile(
    r"\b(?:is|are|be|look|looks|seem|seems)\s+(?:now\s+)?"
    r"(?:complete|done|ready|finished|filled|populated|drafted|written|outlined)\b"
    r".{0,150}?"
    r"\b(?:read (?:it|them|through)|take a look|edit(?:ed)? inline|"
    r"leave (?:a )?comments?|let me know|feel free|"
    r"happy to (?:revise|adjust|update|incorporate)|"
    r"i'?ll revise|i can revise)\b",
    re.IGNORECASE | re.DOTALL,
)

_TOOL_ACCESS_DISCLAIMER_RE = re.compile(
    r"\b(?:I don'?t have|I do not have)\b(?:\s+\w+){0,5}?\s+"
    r"(?:file[- ]?(?:read|write)?\s?tool|file access|tool access|"
    r"(?:read|write)\s?tool|file-?system tool|"
    r"the ability to (?:read|open|access|write|save)|"
    r"access to (?:the )?(?:raw|file|underlying))\b"
    r"|enable file access"
    r"|point me at (?:it|the)"
    r"|file-?system tools? available"
    r"|\bI'?ll need\b.{0,50}\b(?:a\s+)?(?:file(?:system)?|write)\s?tool\b"
    r"|\bI can'?t\b.{0,60}\bfrom this session\b"
    r"|\bonly\b.{0,50}\b(?:tools?|access)\b.{0,30}\b(?:wired up|available|exposed)\b"
    r"|\bonly\b.{0,30}\bexposed to me\b",
    re.IGNORECASE | re.DOTALL,
)

# The agent produces good content and then appends an offer to perform the
# "real" write/commit as a separate, permission-gated follow-up. There is no
# follow-up turn in a non-interactive call; the text already returned *is*
# the finished artifact.
_AWAITING_GO_AHEAD_RE = re.compile(
    r"\bI(?:'ll| will)\s+hold\b.{0,60}\b(?:go-?ahead|approval|confirmation)\b"
    r"|\bawaiting\s+(?:your\s+)?(?:go-?ahead|approval|confirmation)\b"
    r"|\bbefore writing any (?:artifact|file)\b"
    r"|\bbefore (?:writing|running) anything\b"
    r"|\bI can write (?:this|these|it)\b.{0,80}\binto\b.{0,60}\bstage-\d+"
    r"|\blet me know (?:if|when) you'?d like me to (?:write|save|commit)\b",
    re.IGNORECASE | re.DOTALL,
)

# A reference to Claude Code's own web surfaces (a claude.ai artifact link,
# "Claude Docs") standing in for the content the call was asked to produce.
# Only a link to an artifact page is matched: a bare mention of "claude.ai"
# or "Claude Docs" is legitimate in research about LLM tooling.
_FABRICATED_DOCS_LINK_RE = re.compile(
    r"https?://claude\.ai/(?:code/)?artifact/[\w-]+", re.IGNORECASE
)

# The interactive "Learning" style's request heading, e.g. "● **Learn by
# Doing**". Matching the bare phrase would reject genuine research text on
# experiential education.
_LEARN_BY_DOING_RE = re.compile(r"\*\*Learn by Doing\*\*")

_OUTPUT_STYLE_CONTAMINATION_MARKERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("TODO(human)", re.compile(r"TODO\(human\)", re.IGNORECASE)),
    ("Learn by Doing", _LEARN_BY_DOING_RE),
    ("Insight callout", _INSIGHT_BLOCK_RE),
    ("Insight callout", _INSIGHT_ASCII_RE),
    ("Conversational wrap-up", _CONVERSATIONAL_WRAPUP_RE),
    ("Tool-access disclaimer", _TOOL_ACCESS_DISCLAIMER_RE),
    ("Awaiting-permission wrap-up", _AWAITING_GO_AHEAD_RE),
    ("Fabricated Claude Docs reference", _FABRICATED_DOCS_LINK_RE),
)


def detect_output_style_contamination(text: str) -> str | None:
    """Return the name of the first interactive-output-style marker found
    in *text*, or None if the text looks clean.

    A pipeline LLM call is unattended and headless -- it should never
    produce a marker meant to prompt a human collaborator: a
    ``TODO(human)`` request, a "★ Insight" callout, or an end-of-turn
    invitation to review/edit/comment ("read it over", "let me know").
    Finding one means the call's *own* content is unsafe to treat as
    genuine research output, not just that it needs a cosmetic strip.
    """
    if not text:
        return None
    for name, pattern in _OUTPUT_STYLE_CONTAMINATION_MARKERS:
        if pattern.search(text):
            return name
    return None
