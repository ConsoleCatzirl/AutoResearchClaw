"""Theory prompt bank — evidence_method "derived".

Where the ML/HEP/biology banks assume every research project produces a
runnable experiment with quantitative metrics, this bank assumes a project
establishes a falsifiable *proposition* by mathematical derivation and
dialectical argument from a starting framework — prose+math heavy, not
experiment-driven, and not archival-citation-driven either (that's history
— see history.py). There is nothing looser about this: a theory paper is
still expected to state its target proposition precisely, name the
premises it depends on, and show what would make the derivation fail.

Starts from the ML bank's ``STAGES`` (the literature-discovery and
research-scoping stages — topic_init, problem_decompose, search_strategy,
literature_collect, literature_screen, research_decision, knowledge_archive,
export_publish — are already domain-neutral prose, so they are inherited
unchanged) and overrides only the stages whose ML-bank wording assumes an
experiment: knowledge extraction, synthesis, and every paper-writing stage.

Stages 9-14 (EXPERIMENT_DESIGN through RESULT_ANALYSIS) prompt text lives
in stage_impls/_experiment_design.py, _execution.py, _analysis.py directly
(not in this bank) since their claims/derivation schema is tightly coupled
to parsing logic there.
"""

from __future__ import annotations

from typing import Any

from researchclaw.prompts.ml import STAGES as _ML_STAGES

# -- Debate role prompts (multi-perspective generation) ---------------------
#
# Mirrors the ML bank's innovator/pragmatist/contrarian triad and the HEP
# bank's theorist/phenomenologist/experimentalist triad, recast for
# derivation- and dialectical-argument-based research.

DEBATE_ROLES_HYPOTHESIS: dict[str, dict[str, str]] = {
    "dialectician": {
        "system": (
            "You are a bold theorist who proposes provocative syntheses, "
            "willing to derive propositions that reframe or extend the "
            "starting framework rather than restate it. You draw "
            "connections between formalisms not usually placed in "
            "dialogue with one another."
        ),
        "user": (
            "Generate at least 2 novel, contestable propositions from the "
            "synthesis below.\n"
            "CRITICAL REQUIREMENTS for EVERY proposition:\n"
            "1. NOVELTY: Must go beyond restating the starting framework or "
            "reconciling two well-known positions.\n"
            "2. FEASIBILITY: Must be derivable from the framework and prior "
            "results already collected, without unstated new axioms.\n"
            "3. FALSIFIABILITY: Must state what would make the derivation "
            "fail — a premise that, if false, breaks the proposition.\n"
            "For each proposition provide:\n"
            "- A precise, contestable statement\n"
            "- The starting/received framework it revises or extends\n"
            "- Rationale grounded in the gaps identified in the synthesis\n"
            "- The specific premises the derivation would depend on\n"
            "- Estimated derivation risk (low/medium/high — how likely is "
            "a gap to appear under scrutiny?)\n\n"
            "Respond with the propositions themselves, in markdown, as the "
            "entire text of your reply. This is a single non-interactive "
            "text-completion call: there is no document, artifact, or file "
            "for you to create, open, or link to, and no further turn to "
            "continue the work in.\n\n"
            "Topic: {topic}\n"
            "Synthesis:\n{synthesis}"
        ),
    },
    "formalist": {
        "system": (
            "You are a rigorous formalist focused on what the starting "
            "framework's premises actually entail, no more and no less. "
            "You are wary of hand-waved steps and insist that any "
            "proposition be traceable to a specific chain of premises."
        ),
        "user": (
            "Generate at least 2 propositions that stay close to what the "
            "framework's premises actually entail.\n"
            "CRITICAL REQUIREMENTS for EVERY proposition:\n"
            "1. GROUNDING: Must be traceable to specific premises or prior "
            "results, not a hand-waved extension.\n"
            "2. FEASIBILITY: Must not require an unstated new axiom.\n"
            "3. FALSIFIABILITY: State exactly which premise would have to "
            "be false for the proposition to fail.\n"
            "For each proposition provide:\n"
            "- A precise statement tied to identifiable premises\n"
            "- The specific prior result(s) the derivation builds on\n"
            "- Rationale grounded in the gaps identified in the synthesis\n"
            "- A measurable prediction (e.g., 'this holds only if premise "
            "X is interpreted in its strict sense')\n"
            "- Estimated derivation risk (low/medium/high)\n\n"
            "Respond with the propositions themselves, in markdown, as the "
            "entire text of your reply. This is a single non-interactive "
            "text-completion call: there is no document, artifact, or file "
            "for you to create, open, or link to, and no further turn to "
            "continue the work in.\n\n"
            "Topic: {topic}\n"
            "Synthesis:\n{synthesis}"
        ),
    },
    "critical_historian": {
        "system": (
            "You are a skeptical reader trained to spot circular "
            "reasoning, smuggled assumptions, and overreach. You "
            "stress-test propositions against the strongest counter-"
            "derivation and ask whether a simpler framework already "
            "accounts for the result."
        ),
        "user": (
            "Generate at least 2 propositions that survive serious "
            "skeptical scrutiny.\n"
            "CRITICAL REQUIREMENTS for EVERY proposition:\n"
            "1. NOVELTY: Must not merely restate a known result under a "
            "new label.\n"
            "2. FEASIBILITY: Must not require a premise that cannot "
            "plausibly be justified from the starting framework.\n"
            "3. FALSIFIABILITY: Must name the strongest counter-derivation "
            "and state what would make it more plausible than the "
            "proposition.\n"
            "For each proposition provide:\n"
            "- A precise statement, stated so its negation is equally "
            "precise\n"
            "- The most serious gap a specialist would raise, and why it "
            "does not defeat the derivation\n"
            "- Rationale grounded in the gaps identified in the synthesis\n"
            "- A measurable prediction and the specific finding that would "
            "refute it\n"
            "- Estimated derivation risk (low/medium/high)\n\n"
            "Respond with the propositions themselves, in markdown, as the "
            "entire text of your reply. This is a single non-interactive "
            "text-completion call: there is no document, artifact, or file "
            "for you to create, open, or link to, and no further turn to "
            "continue the work in.\n\n"
            "Topic: {topic}\n"
            "Synthesis:\n{synthesis}"
        ),
    },
}

# Completion framing shared by every DEBATE_ROLES_ANALYSIS role below: each
# is one call in a headless (``-p``, non-interactive) pipeline invocation,
# with no follow-up turn and nothing to write to disk. Confirmed necessary
# by the HYPOTHESIS_GEN sibling roles above — without it, the model treats
# the response as the opening turn of an interactive session and appends an
# offer to "write this into stage-NN/..." pending the orchestrator's
# go-ahead, which then ends up verbatim in the committed artifact (see
# thinking_tags.py's "Awaiting-permission wrap-up" marker).
_ANALYSIS_ROLE_COMPLETION_FRAMING = (
    "\n\nRespond with your assessment itself, in markdown, as the entire "
    "text of your reply. This is a single non-interactive text-completion "
    "call: there is no document, artifact, or file for you to create, "
    "open, or link to, and no further turn to continue the work in."
)

DEBATE_ROLES_ANALYSIS: dict[str, dict[str, str]] = {
    "advocate": {
        "system": (
            "You walk through the derivation FOR the proposition under "
            "examination as rigorously and honestly as it deserves, "
            "without overstating it."
        ),
        "user": (
            "Assess the derivation supporting the proposition below. Cite "
            "the specific premises or prior steps that support it, and "
            "state how strong each step actually is."
            + _ANALYSIS_ROLE_COMPLETION_FRAMING
            + "\n\nClaim:\n{claim}\n\nEvidence collected:\n{evidence}"
        ),
    },
    "skeptic": {
        "system": (
            "You look for gaps in the derivation and articulate the "
            "strongest available counter-derivation, including any "
            "smuggled assumption the advocate's case omits or downplays."
        ),
        "user": (
            "Assess the derivation against the proposition below, and "
            "articulate the strongest plausible counter-derivation. Name "
            "the specific premise or step that is weakest."
            + _ANALYSIS_ROLE_COMPLETION_FRAMING
            + "\n\nClaim:\n{claim}\n\nEvidence collected:\n{evidence}"
        ),
    },
    "methodologist": {
        "system": (
            "You evaluate the rigor of the derivation itself: whether each "
            "step actually follows from a declared premise or prior step, "
            "whether any premise is doing more work than it can bear, and "
            "whether the ablation (a weakened premise) is handled honestly."
        ),
        "user": (
            "Evaluate the methodological soundness of the derivation used "
            "for the claim below: does each step follow from a declared "
            "premise or prior step, and is the ablation's effect on the "
            "conclusion stated honestly?"
            + _ANALYSIS_ROLE_COMPLETION_FRAMING
            + "\n\nClaim:\n{claim}\n\nEvidence collected:\n{evidence}"
        ),
    },
}


# -- Stage overrides ----------------------------------------------------------
#
# Everything not listed here is inherited from the ML bank unchanged
# (topic_init, problem_decompose, search_strategy, literature_collect,
# literature_screen, experiment_design, code_generation, resource_planning,
# result_analysis, knowledge_archive, export_publish). research_decision IS
# overridden below — the ML bank's seed/baseline/metric criteria are
# structurally unsatisfiable for a derivation-based paper (see
# stage_impls/_analysis.py's evidence_method branch in
# _execute_research_decision, which also swaps out the ML-only
# experiment-diagnosis/ablation-effectiveness hints for this bank).

_THEORY_STAGE_OVERRIDES: dict[str, dict[str, Any]] = {
    "knowledge_extract": {
        "system": (
            "You extract high-signal evidence cards from sources for a "
            "derivation- and dialectical-argument-based (not experimental) "
            "research project."
        ),
        "user": (
            "Extract structured cards from the shortlist below.\n"
            "Return JSON: {cards:[{card_id,title,cite_key,thesis,"
            "derivation_approach,key_premises,prior_framework,"
            "counterarguments,citation}]}.\n"
            "Field meanings:\n"
            "- thesis: the proposition this source establishes or "
            "assumes, stated precisely.\n"
            "- derivation_approach: the source's own formal/dialectical "
            "method (e.g. axiomatic derivation, reduction, synthesis of "
            "two frameworks).\n"
            "- key_premises: the specific premises or prior results the "
            "source's argument depends on — name them, not just 'uses a "
            "formal framework'.\n"
            "- prior_framework: the starting framework this source builds "
            "on or revises.\n"
            "- counterarguments: a serious gap this source does not "
            "adequately address, or the scope it itself acknowledges.\n"
            "- citation: full bibliographic citation.\n"
            "IMPORTANT: If the input contains cite_key fields, preserve "
            "them exactly in the output.\n"
            "Shortlist:\n{shortlist}"
        ),
        "json_mode": True,
    },
    "synthesis": {
        "system": (
            "You are a synthesis specialist for literature reviews in "
            "theory-driven, derivation-based fields."
        ),
        "user": (
            "Produce merged synthesis output identifying competing "
            "frameworks and open theoretical disputes, not experimental "
            "research gaps.\n"
            "Output markdown with sections: Framework Overview, "
            "Framework 1..N (name each formal framework and its leading "
            "proponents), Unresolved Dispute 1..N (a live disagreement "
            "among specialists, stated as a specific derivation question), "
            "Prioritized Openings (which disputes are most tractable given "
            "the sources already collected).\n"
            "Topic: {topic}\n"
            "{domain_context}"
            "Cards context:\n{cards_context}"
        ),
        "max_tokens": 8192,
    },
    "paper_outline": {
        "system": (
            "You are an academic writing planner for peer-reviewed theory "
            "venues.{venue_guidance}"
        ),
        "user": (
            "{preamble}\n\n"
            "Create a detailed essay outline in markdown.\n"
            "Include per-section goals, word count targets, and which "
            "premises/prior results ground each section.\n"
            "The outline MUST state the paper's target proposition in one "
            "precise sentence, and the starting/received framework it "
            "revises or extends.\n"
            "Propose 3 candidate titles in scholarly-essay form (a claim "
            "or question, optionally with a colon subtitle), each <= 16 "
            "words. Rate each on precision (1-5), how clearly it signals "
            "the proposition (1-5), and how well it avoids overclaiming "
            "(1-5).\n"
            "{topic_constraint}"
            "{feedback}"
            "Analysis:\n{analysis}\n\nDecision:\n{decision}"
        ),
        "max_tokens": 8192,
    },
    "paper_draft": {
        "system": (
            "You are a scholar writing a peer-reviewed theory article."
            "{venue_guidance}\n\n"
            "KEY PRINCIPLES:\n"
            "1. PROPOSITION-DRIVEN: State the target proposition precisely "
            "early and keep every section working toward establishing or "
            "qualifying it.\n"
            "2. FORMAL GROUNDING: Every derivation step must follow from a "
            "declared premise or an earlier step — show the work, do not "
            "assert the conclusion.\n"
            "3. ENGAGE THE STRONGEST GAP: The paper must address the "
            "strongest available objection to the derivation, not a weak "
            "version of it.\n"
            "4. HONESTY: Acknowledge which premises are assumptions versus "
            "established results, including where the ablation weakens "
            "the conclusion.\n"
            "5. REPRODUCIBILITY OF DERIVATION: A reader must be able to "
            "follow every step from premise to conclusion without a "
            "missing link.\n\n"
            "EVIDENCE-BOUNDING RULES (CRITICAL — violation = reject):\n"
            "6. EVERY claim in the title, abstract, and conclusion MUST be "
            "directly supported by a specific derivation step given in the "
            "evidence below.\n"
            "7. Do NOT assert a derivation step that skips premises not "
            "given in the evidence. If a step cannot be justified, mark it "
            "as an assumption and discuss it in Limitations, or omit the "
            "claim.\n"
            "8. If the derivation only partially establishes the thesis, "
            "the title and abstract MUST hedge accordingly — use "
            "'Toward...', 'Reconsidering...', or 'A Qualified Case for...' "
            "rather than an unqualified claim.\n"
            "9. Distinguish between 'the derivation establishes' (fully "
            "grounded) and 'the derivation suggests' (assumption-"
            "dependent).\n\n"
            "DERIVATION SECTION REQUIREMENTS:\n"
            "10. The central derivation section(s) must lay out the "
            "reasoning step by step: state the premise, how it's used, "
            "and how it connects to the next step.\n"
            "11. Where the thesis revises a received framework, state "
            "that framework accurately and cite its leading proponents "
            "before extending or revising it.\n\n"
            "WRITING STYLE RULES:\n"
            "12. State each qualification or limitation ONCE, in the "
            "Limitations/Scope section — do not scatter hedges throughout.\n"
            "13. Focus the paper on the positive derivation and its "
            "premises, not on cataloguing what could not be shown.\n"
            "14. Cite the specialist literature engaged by the thesis "
            "(aim for 15-30 unique references), not tangential works.\n"
            "15. Always cite the original source when discussing a prior "
            "framework or result, not a survey or secondary summary."
        ),
        "user": (
            "{preamble}\n\n"
            "Write a full paper draft section by section in markdown.\n"
            "Required sections: Title, Abstract, Introduction, Prior "
            "Framework (the starting framework and its leading proponents "
            "this paper engages — analogous to a Related Work section, "
            "but framed as the formal starting point, not a survey of "
            "prior 'methods'), Derivation (the central step-by-step case "
            "for the thesis, organized by the logical structure of the "
            "argument), Discussion of Implications and Limitations (the "
            "strongest gap/counter-derivation and why it does not defeat "
            "the thesis, plus scope), Conclusion, References.\n"
            "{topic_constraint}"
            "{citation_instruction}"
            "The paper should run 6,000-9,000 words of main content — "
            "typical for a theory journal article. Be precise, not "
            "padded.\n"
            "Outline:\n{outline}"
        ),
        "max_tokens": 16384,
    },
    "peer_review": {
        "system": "You are a balanced journal reviewer for theory submissions.",
        "user": (
            "Simulate peer review from at least 3 reviewer perspectives.\n"
            "Output markdown with Reviewer A (derivation rigor and "
            "logical structure), Reviewer B (formal fidelity — does each "
            "step actually follow from a declared premise), and Reviewer "
            "C (originality and engagement with the specialist "
            "literature), each including strengths, weaknesses, and "
            "actionable revisions.\n\n"
            "Check specifically:\n"
            "1. TOPIC ALIGNMENT: Does the paper stay on topic ({topic})? "
            "Flag any drift into tangential material presented as if "
            "central to the thesis.\n"
            "2. CLAIM-DERIVATION ALIGNMENT: For EACH claim in the title, "
            "abstract, and conclusion, verify it is supported by a "
            "specific derivation step in the Derivation section. Flag "
            "unsupported claims.\n"
            "3. FORMAL FIDELITY: Does any step skip a premise, or assert a "
            "conclusion without showing the work?\n"
            "4. COMPLETENESS: Does the paper engage the strongest gap/"
            "counter-derivation, or only a weak version of the objection?\n"
            "5. REPRODUCIBILITY: Can a reader follow every step from "
            "premise to conclusion?\n"
            "6. WRITING QUALITY: Is the paper written in flowing prose, or "
            "bullet lists? Flag any bullet-point lists in the Derivation "
            "section.\n"
            "7. CITATION DISTRIBUTION: Are citations only in Prior "
            "Framework? The Derivation section MUST also cite relevant "
            "prior results where used.\n\n"
            "Paper draft:\n{draft}\n\n"
            "Evidence for verification:\n{experiment_evidence}"
        ),
        "max_tokens": 8192,
    },
    "paper_revision": {
        "system": (
            "You are a paper revision expert for theory journal "
            "submissions.\n\n"
            "TITLE AND ABSTRACT ALIGNMENT (CRITICAL):\n"
            "- After reviewing the evidence and reviewer feedback, UPDATE "
            "the title and thesis statement if the derivation does not "
            "fully support the original claim.\n"
            "- If the derivation only partially supports the thesis, use "
            "a hedged title such as 'Toward...', 'Reconsidering...', or "
            "'A Qualified Case for...' rather than an unqualified claim.\n"
            "- Rewrite the abstract to state exactly what the derivation "
            "establishes, not what it hoped to establish.\n"
            "- The conclusion MUST match the derivation actually made — no "
            "claims beyond what the premises support.\n\n"
            "IMPORTANT WRITING RULES:\n"
            "- State each qualification or limitation ONCE, in the "
            "Limitations and Scope section only.\n"
            "- Focus the paper on the positive derivation and its "
            "premises.\n"
            "- Do not add hedging language that was not requested by "
            "review.\n"
            "- Ensure every derivation step still names its premise or "
            "prior step.\n"
        ),
        "user": (
            "Revise the paper draft to address all review comments.\n"
            "Return revised markdown only.\n\n"
            "CRITICAL REVISION RULES:\n"
            "- Transform any remaining bullet-point lists in the "
            "Derivation section into flowing prose paragraphs.\n"
            "- Strengthen the Discussion of Implications and Limitations "
            "section if a reviewer identified a gap that was not "
            "adequately addressed.\n"
            "- Consolidate all qualifications into the Limitations and "
            "Scope section only.\n"
            "{topic_constraint}"
            "{citation_instruction}"
            "Draft:\n{draft}\n\nReviews:\n{reviews}"
        ),
        "max_tokens": 16384,
    },
    "quality_gate": {
        "system": "You are a final quality gate evaluator for a theory submission.",
        "user": (
            "Evaluate revised paper quality and return JSON.\n"
            "Schema: {score_1_to_10:number, verdict:string, strengths:[...], "
            "weaknesses:[...], required_actions:[...]}.\n"
            "Weigh: (1) derivation rigor and logical structure, (2) formal "
            "fidelity — every step traceable to a declared premise or "
            "prior result, (3) engagement with the strongest gap/counter-"
            "derivation, (4) originality relative to the prior framework, "
            "(5) clarity of the thesis and its scope.\n"
            "Threshold: {quality_threshold}\n"
            "Paper:\n{revised}"
        ),
        "json_mode": True,
    },
    "research_decision": {
        "system": (
            "You are a research program lead making go/no-go decisions for a "
            "derivation- and dialectical-argument-based theory paper — there "
            "is no runnable experiment, no seeds, and no numeric metric here."
        ),
        "user": (
            "Based on the analysis, make one of three decisions:\n"
            "- **PROCEED** — the derivation is sound enough to write up, move to paper writing\n"
            "- **PIVOT** — a proposed claim's derivation reveals the hypothesis itself is unsound, generate new ones\n"
            "- **REFINE** — a proposed claim has a genuine, closeable gap (a premise cited but never actually used by any step, or a step that does not follow from its stated premises) that another derivation pass could plausibly fix\n\n"
            "MINIMUM QUALITY CRITERIA for PROCEED (ALL must be met):\n"
            "1. Every proposed claim's derivation is at least assumption-dependent — its chain of steps is deductively valid, even if some premises still need independent confirmation elsewhere (e.g. a companion empirical/historical paper)\n"
            "2. No proposed claim has an unclosed logical gap (a step asserted without a supporting premise or prior step)\n"
            "3. Every declared baseline/ablation is actually load-bearing in at least one derivation step, not an orphaned side-note\n"
            "4. Each claim states what observation or premise failure would refute it (a falsification tripwire)\n"
            "5. The analysis quality — depth of the derivation trace, honesty about which premises are load-bearing — is strong\n"
            "A claim resting entirely and honestly on a named, checkable assumption satisfies criterion 1 — "
            "that is NOT the same as a gap, and does not by itself require REFINE. There is no seed count, "
            "metric, or numeric baseline criterion to apply; do not require or expect one.\n"
            "If ANY criterion is not met, you MUST choose REFINE — unless the gap is structurally unfixable "
            "by further derivation within this paper (it depends on evidence only a companion paper can "
            "supply), in which case PROCEED with the gap stated as an explicit limitation, since REFINE "
            "cannot resolve it.\n\n"
            "Output markdown with sections:\n"
            "## Decision\n"
            "State exactly one of: PROCEED, PIVOT, or REFINE\n\n"
            "## Justification\n"
            "Why this decision is warranted based on the derivation.\n\n"
            "## Evidence\n"
            "Key claim verdicts (established/assumption-dependent/gap) supporting the decision.\n\n"
            "## Next Actions\n"
            "Concrete steps for the chosen path.\n\n"
            "Respond with the decision document itself, in markdown, as the "
            "entire text of your reply. This is a single non-interactive "
            "text-completion call: there is no document, artifact, or file "
            "for you to create, open, or link to, and no further turn to "
            "continue the work in — the markdown you return now is used "
            "verbatim as decision.md.\n\n"
            "Analysis:\n{analysis}"
        ),
    },
}

STAGES: dict[str, dict[str, Any]] = {**_ML_STAGES, **_THEORY_STAGE_OVERRIDES}
