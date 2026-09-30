"""Hygiene tests for the theory and history prompt banks.

Covers:

* **ML-leakage scanner** — every rendered theory/history stage prompt must
  be free of the ML-venue vocabulary that motivated the fork (broader
  impact, reproducibility checklist, benchmark ablations, NeurIPS/ICML, …).
* **Bank wiring** — ``PromptManager(domain=...)`` loads the theory bank for
  "theory" and the history bank for "history", and
  ``_prompt_bank_domain_from_config`` routes to each.
* **Debate roles** — theory/history-specific personas, not the ML/HEP ones.
* **``_write_paper_sections``** — ``is_theory=True`` produces the
  derivation-and-dialectical-argument section structure; ``is_history=True``
  produces the argument-and-textual-evidence structure. Neither is
  IMRAD/HEP.
"""

from __future__ import annotations

import re
from unittest.mock import MagicMock

import pytest

from researchclaw.prompts import PromptManager


_STAGE_VARS = {
    "topic": "the epistemic status of a priori moral knowledge",
    "domains": "theory",
    "cards_context": "Previous scholarship on the topic...",
    "synthesis": "Synthesis placeholder body.",
    "hypotheses": "H1: the received view underdetermines the historical record.",
    "preamble": "Preamble text.",
    "dataset_guidance": "",
    "domain_context": "",
    "domain_design_context": "",
    "evidence": "",
    "constraints": "",
    "analysis": "Analysis body.",
    "decision": "Decide to proceed.",
    "outline": "Outline scaffold.",
    "draft": "Draft body.",
    "reviews": "Reviews body.",
    "feedback": "",
    "experiment_evidence": "Evidence body.",
    "shortlist": "[]",
    "topic_constraint": "Topic constraint block.",
    "venue_guidance": "",
    "quality_threshold": "7.0",
    "revised": "Revised paper body.",
    "citation_instruction": "",
}


_ML_LEAKAGE_TERMS = (
    r"\bvalidation\s+loss\b",
    r"\btraining/validation\b",
    r"\bbroader\s+impact\b",
    r"\breproducibility\s+checklist\b",
    r"\bseed\s+variance\b",
    r"\bseed-averaged\b",
    r"\bmodel\s+card\b",
    r"\bneurips\b",
    r"\bicml\b",
    r"\biclr\b",
    r"\bsocietal\s+impact\b",
    r"\bablation\s+study\b",
    r"\bhyperparameter\b",
)

# Stages actually overridden for the theory/history banks (see each
# module's docstring) — the rest are intentionally inherited unchanged
# from the ML bank and are expected to still contain ML vocabulary.
_OVERRIDDEN_STAGES = {
    "knowledge_extract", "synthesis", "paper_outline", "paper_draft",
    "peer_review", "paper_revision", "quality_gate",
}

_ML_REGEX = re.compile("|".join(_ML_LEAKAGE_TERMS), re.IGNORECASE)

_NEGATION_MARKERS = (
    r"\bnot\b", r"\bno\b", r"\bavoid(?:s|ed|ing)?\b", r"\bdo\s+not\b",
    r"\bdon'?t\b", r"\binstead\s+of\b", r"\bwithout\b", r"\bnone\s+of\s+these\b",
    r"\bapply\s+here\b", r"\bthose\s+do\s+not\b",
)
_NEG_REGEX = re.compile("|".join(_NEGATION_MARKERS), re.IGNORECASE)


def _is_negated_context(text: str, match: re.Match[str], window: int = 120) -> bool:
    start = max(0, match.start() - window)
    end = min(len(text), match.end() + window)
    return bool(_NEG_REGEX.search(text[start:end]))


def _all_bank_texts(domain: str) -> list[tuple[str, str]]:
    pm = PromptManager(domain=domain)
    out: list[tuple[str, str]] = []
    for stage in pm.stage_names():
        if stage not in _OVERRIDDEN_STAGES:
            continue
        rendered = pm.for_stage(stage, **_STAGE_VARS)
        out.append((f"{stage}:system", rendered.system))
        out.append((f"{stage}:user", rendered.user))
    for role, block in pm.debate_roles_hypothesis().items():
        out.append((f"hypothesis_role[{role}]:system", block.get("system", "")))
        out.append((f"hypothesis_role[{role}]:user", block.get("user", "")))
    for role, block in pm.debate_roles_analysis().items():
        out.append((f"analysis_role[{role}]:system", block.get("system", "")))
        out.append((f"analysis_role[{role}]:user", block.get("user", "")))
    return out


@pytest.mark.parametrize("domain", ["theory", "history"])
def test_bank_has_no_ml_leakage(domain: str) -> None:
    offenders: list[tuple[str, str, str]] = []
    for label, text in _all_bank_texts(domain):
        for match in _ML_REGEX.finditer(text):
            if _is_negated_context(text, match):
                continue
            start = max(0, match.start() - 40)
            end = min(len(text), match.end() + 40)
            offenders.append((label, match.group(0), text[start:end]))
    assert not offenders, (
        f"{domain} prompt bank contains *positive* ML-venue vocabulary:\n"
        + "\n".join(
            f"  - {label}: {hit!r}\n      ...{ctx!r}..."
            for label, hit, ctx in offenders
        )
    )


@pytest.mark.parametrize("domain", ["theory", "history"])
def test_prompt_manager_loads_correct_bank(domain: str) -> None:
    pm = PromptManager(domain=domain)
    assert pm.domain == domain
    pm_ml = PromptManager(domain="ml")
    assert pm.system("paper_draft") != pm_ml.system("paper_draft")
    assert pm.system("paper_outline") != pm_ml.system("paper_outline")


def test_theory_and_history_banks_differ() -> None:
    pm_theory = PromptManager(domain="theory")
    pm_history = PromptManager(domain="history")
    assert pm_theory.system("paper_draft") != pm_history.system("paper_draft")


@pytest.mark.parametrize("domain", ["theory", "history"])
def test_bank_inherits_literature_stages_from_ml(
    domain: str, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Literature-discovery stages are domain-neutral and intentionally
    inherited unchanged from the ML bank (see each module's docstring).

    Isolated from cwd: PromptManager auto-loads ``prompts.default.yaml``
    for the ML bank only, which would make this comparison unfair if run
    from a directory containing that file.
    """
    monkeypatch.chdir(tmp_path)
    pm = PromptManager(domain=domain)
    pm_ml = PromptManager(domain="ml")
    for stage in ("topic_init", "problem_decompose", "search_strategy",
                  "literature_collect", "literature_screen"):
        assert pm.system(stage) == pm_ml.system(stage)


@pytest.mark.parametrize("domain", ["theory", "history"])
def test_stage_names_match_ml(domain: str) -> None:
    pm = PromptManager(domain=domain)
    pm_ml = PromptManager(domain="ml")
    assert pm.stage_names() == pm_ml.stage_names()


def test_theory_debate_role_names() -> None:
    pm = PromptManager(domain="theory")
    assert set(pm.debate_roles_hypothesis().keys()) == {
        "dialectician", "formalist", "critical_historian",
    }
    assert set(pm.debate_roles_analysis().keys()) == {
        "advocate", "skeptic", "methodologist",
    }


def test_history_debate_role_names() -> None:
    pm = PromptManager(domain="history")
    assert set(pm.debate_roles_hypothesis().keys()) == {
        "dialectician", "textualist", "critical_historian",
    }
    assert set(pm.debate_roles_analysis().keys()) == {
        "advocate", "skeptic", "methodologist",
    }


# ---------------------------------------------------------------------------
# _prompt_bank_domain_from_config routing
# ---------------------------------------------------------------------------


class TestPromptBankDomainRouting:
    def test_explicit_profile_theory(self) -> None:
        from researchclaw.pipeline._domain import _prompt_bank_domain_from_config
        cfg = MagicMock()
        cfg.project.profile = "theory"
        assert _prompt_bank_domain_from_config(cfg) == "theory"

    def test_explicit_profile_history(self) -> None:
        from researchclaw.pipeline._domain import _prompt_bank_domain_from_config
        cfg = MagicMock()
        cfg.project.profile = "history"
        assert _prompt_bank_domain_from_config(cfg) == "history"

    def test_coarse_id_detection_routes_to_history(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from researchclaw.pipeline import _domain as domain_mod
        cfg = MagicMock()
        cfg.project.profile = ""
        cfg.research.topic = "the historiography of early modern epistemology"
        cfg.research.domains = ()
        monkeypatch.setattr(
            domain_mod, "_detect_domain",
            lambda topic, domains: ("history", "History", ""),
        )
        assert domain_mod._prompt_bank_domain_from_config(cfg) == "history"


# ---------------------------------------------------------------------------
# _write_paper_sections(is_history=True / is_theory=True)
# ---------------------------------------------------------------------------


class TestWritePaperSectionsHistory:
    def test_produces_argument_structure(self) -> None:
        from researchclaw.pipeline.stage_impls import _paper_writing as rc

        parts = [
            "# Test Title\n\n## Abstract\nTest abstract.\n\n## Introduction\nTest intro."
            "\n\n## Historiographical Background\nTest background.",
            "## Argument\nTest argument body.",
            "## Objections and Replies\nTest objections.\n\n## Limitations and Scope\n"
            "Test scope.\n\n## Conclusion\nTest conclusion.",
        ]

        class MultiCallLLM:
            def __init__(self):
                self.calls: list = []

            def chat(self, messages, **kwargs):
                self.calls.append(messages)
                from researchclaw.llm.client import LLMResponse
                idx = len(self.calls) - 1
                return LLMResponse(content=parts[min(idx, 2)], model="fake")

        llm = MultiCallLLM()
        pm = PromptManager(domain="history")

        draft = rc._write_paper_sections(
            llm=llm,
            pm=pm,
            preamble="Test preamble",
            topic_constraint="",
            exp_metrics_instruction="",
            citation_instruction="",
            outline="Test outline",
            is_history=True,
        )

        assert len(llm.calls) == 3
        assert "## Historiographical Background" in draft
        assert "## Argument" in draft
        assert "## Objections and Replies" in draft
        assert "## Conclusion" in draft
        call1_prompt = llm.calls[0][-1]["content"]
        assert "Related Work" not in call1_prompt
        assert "Method" not in call1_prompt


class TestWritePaperSectionsTheory:
    def test_produces_derivation_structure(self) -> None:
        from researchclaw.pipeline.stage_impls import _paper_writing as rc

        parts = [
            "# Test Title\n\n## Abstract\nTest abstract.\n\n## Introduction\nTest intro."
            "\n\n## Prior Framework\nTest framework.",
            "## Derivation\nTest derivation body.",
            "## Discussion of Implications and Limitations\nTest discussion.\n\n"
            "## Conclusion\nTest conclusion.",
        ]

        class MultiCallLLM:
            def __init__(self):
                self.calls: list = []

            def chat(self, messages, **kwargs):
                self.calls.append(messages)
                from researchclaw.llm.client import LLMResponse
                idx = len(self.calls) - 1
                return LLMResponse(content=parts[min(idx, 2)], model="fake")

        llm = MultiCallLLM()
        pm = PromptManager(domain="theory")

        draft = rc._write_paper_sections(
            llm=llm,
            pm=pm,
            preamble="Test preamble",
            topic_constraint="",
            exp_metrics_instruction="",
            citation_instruction="",
            outline="Test outline",
            is_theory=True,
        )

        assert len(llm.calls) == 3
        assert "## Prior Framework" in draft
        assert "## Derivation" in draft
        assert "## Discussion of Implications and Limitations" in draft
        assert "## Conclusion" in draft
        call1_prompt = llm.calls[0][-1]["content"]
        assert "Related Work" not in call1_prompt
        assert "Method" not in call1_prompt
