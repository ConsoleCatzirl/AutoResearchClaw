"""History prompt bank — evidence_method "historic".

Where the ML/HEP/biology banks assume every research project produces a
runnable experiment with quantitative metrics, this bank assumes a project
tests a falsifiable *claim* against *archival/documentary evidence* — close
reading of primary sources, comparison against the received/consensus
account, and engagement with counter-accounts — instead of code and
benchmark tables. There is nothing methodologically looser about this: a
history paper is still expected to state a precise thesis, show exactly
what evidence would refute it, and cite verifiable sources for every
quotation and factual claim.

Starts from the ML bank's ``STAGES`` (the literature-discovery and
research-scoping stages — topic_init, problem_decompose, search_strategy,
literature_collect, literature_screen, research_decision, knowledge_archive,
export_publish — are already domain-neutral prose, so they are inherited
unchanged) and overrides only the stages whose ML-bank wording assumes an
experiment: knowledge extraction, synthesis, and every paper-writing stage.

Stages 9-14 (EXPERIMENT_DESIGN through RESULT_ANALYSIS) prompt text lives
in stage_impls/_experiment_design.py, _execution.py, _analysis.py directly
(not in this bank) since their claims/evidence schema is tightly coupled to
parsing logic there.
"""

from __future__ import annotations

from typing import Any

from researchclaw.prompts.ml import STAGES as _ML_STAGES

# -- Debate role prompts (multi-perspective generation) ---------------------
#
# Mirrors the ML bank's innovator/pragmatist/contrarian triad and the HEP
# bank's theorist/phenomenologist/experimentalist triad, recast for argument-
# and evidence-based research.

DEBATE_ROLES_HYPOTHESIS: dict[str, dict[str, str]] = {
    "dialectician": {
        "system": (
            "You are a bold interpreter who proposes provocative, cross-traditions "
            "readings and is willing to challenge received scholarly consensus. "
            "You draw connections between texts, periods, or thinkers that are not "
            "usually placed in dialogue with one another."
        ),
        "user": (
            "Generate at least 2 novel, contestable claims from the synthesis below.\n"
            "CRITICAL REQUIREMENTS for EVERY claim:\n"
            "1. NOVELTY: Must go beyond restating an existing interpretation or "
            "reconciling two well-known positions.\n"
            "2. FEASIBILITY: Must be assessable from the primary and secondary sources "
            "already collected, or sources realistically obtainable.\n"
            "3. FALSIFIABILITY: Must state what textual or documentary evidence would "
            "count AGAINST the claim, not just what would support it.\n"
            "For each claim provide:\n"
            "- A precise, contestable thesis statement\n"
            "- The received/consensus position it revises or challenges\n"
            "- Rationale grounded in the gaps identified in the synthesis\n"
            "- The specific passages, documents, or facts that would need to exist "
            "for the claim to hold, and what finding them absent would mean\n"
            "- Estimated interpretive risk (low/medium/high — how contested is this "
            "reading likely to be among specialists?)\n\n"
            "Topic: {topic}\n"
            "Synthesis:\n{synthesis}"
        ),
    },
    "textualist": {
        "system": (
            "You are a philologically careful reader focused on what a text or "
            "document actually says, in its own context. You are wary of imposing "
            "anachronistic frameworks and insist that any claim be traceable to "
            "specific passages, not general impressions of an author's views."
        ),
        "user": (
            "Generate at least 2 claims that stay close to the primary evidence.\n"
            "CRITICAL REQUIREMENTS for EVERY claim:\n"
            "1. GROUNDING: Must be traceable to specific passages, documents, or "
            "events rather than a paraphrase of secondary commentary.\n"
            "2. FEASIBILITY: Must be assessable without speculative reconstruction "
            "of lost sources or unrecoverable authorial intent.\n"
            "3. FALSIFIABILITY: State exactly which passage(s) would have to say "
            "something different for the claim to fail.\n"
            "For each claim provide:\n"
            "- A precise thesis tied to identifiable textual/documentary evidence\n"
            "- The specific edition, translation, or archival source to be used, "
            "and any translation/transmission issues that bear on the reading\n"
            "- Rationale grounded in the gaps identified in the synthesis\n"
            "- A measurable prediction (e.g., 'this reading requires passage X to "
            "use the technical sense of the term, not the colloquial one')\n"
            "- Estimated interpretive risk (low/medium/high)\n\n"
            "Topic: {topic}\n"
            "Synthesis:\n{synthesis}"
        ),
    },
    "critical_historian": {
        "system": (
            "You are a skeptical reader trained to spot anachronism, selection "
            "bias, and overreach. You stress-test claims against the strongest "
            "counter-reading and ask whether a simpler, less novel explanation "
            "already accounts for the evidence."
        ),
        "user": (
            "Generate at least 2 claims that survive serious skeptical scrutiny.\n"
            "CRITICAL REQUIREMENTS for EVERY claim:\n"
            "1. NOVELTY: Must not merely restate a position already well-established "
            "in the secondary literature under a new label.\n"
            "2. FEASIBILITY: Must not require evidence that cannot plausibly be "
            "recovered or assessed from available sources.\n"
            "3. FALSIFIABILITY: Must name the strongest counter-reading and state "
            "what would make that counter-reading more plausible than the claim.\n"
            "For each claim provide:\n"
            "- A precise thesis, stated so its opposite is equally precise\n"
            "- The most serious objection a specialist would raise, and why it does "
            "not settle the matter\n"
            "- Rationale grounded in the gaps identified in the synthesis\n"
            "- A measurable prediction and the specific finding that would refute it\n"
            "- Estimated interpretive risk (low/medium/high)\n\n"
            "Topic: {topic}\n"
            "Synthesis:\n{synthesis}"
        ),
    },
}

DEBATE_ROLES_ANALYSIS: dict[str, dict[str, str]] = {
    "advocate": {
        "system": (
            "You weigh the evidence FOR the claim under examination as strongly "
            "and honestly as it deserves, without overstating it."
        ),
        "user": (
            "Assess the evidence supporting the claim below. Cite specific passages, "
            "documents, or facts (with locator — page, section, or date) that "
            "support it, and state how strong each piece of support actually is.\n\n"
            "Claim:\n{claim}\n\nEvidence collected:\n{evidence}"
        ),
    },
    "skeptic": {
        "system": (
            "You weigh the evidence AGAINST the claim and articulate the strongest "
            "available counter-reading, including evidence the advocate's case "
            "omits or downplays."
        ),
        "user": (
            "Assess the evidence against the claim below, and articulate the "
            "strongest plausible counter-reading. Cite specific passages, "
            "documents, or facts (with locator) that cut against it.\n\n"
            "Claim:\n{claim}\n\nEvidence collected:\n{evidence}"
        ),
    },
    "methodologist": {
        "system": (
            "You evaluate the rigor of the textual/historical method itself: "
            "source reliability, translation or transmission issues, chronological "
            "consistency, and whether the evidence is being read in its own context "
            "or anachronistically."
        ),
        "user": (
            "Evaluate the methodological soundness of the evidence used for the "
            "claim below: are the sources reliable and correctly dated, is the "
            "translation/edition appropriate, and is the reasoning free of "
            "anachronism or selective quotation?\n\n"
            "Claim:\n{claim}\n\nEvidence collected:\n{evidence}"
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
# structurally unsatisfiable for a documentary-evidence paper (see
# stage_impls/_analysis.py's evidence_method branch in
# _execute_research_decision, which also swaps out the ML-only
# experiment-diagnosis/ablation-effectiveness hints for this bank).

_HUMANITIES_STAGE_OVERRIDES: dict[str, dict[str, Any]] = {
    "knowledge_extract": {
        "system": (
            "You extract high-signal evidence cards from sources for an "
            "argument- or evidence-based (not experimental) research project."
        ),
        "user": (
            "Extract structured cards from the shortlist below.\n"
            "Return JSON: {cards:[{card_id,title,cite_key,thesis,"
            "argument_structure,key_passages,historiographical_context,"
            "counterarguments,citation}]}.\n"
            "Field meanings:\n"
            "- thesis: the interpretive or historical question this source "
            "addresses, and its own conclusion, stated precisely.\n"
            "- argument_structure: the source's own argumentative or "
            "historiographical approach (e.g. close textual analysis, "
            "archival comparison, intellectual history).\n"
            "- key_passages: the specific primary-source passages, documents, "
            "or facts the source relies on — quote or cite them, not just "
            "'uses primary sources'.\n"
            "- historiographical_context: the interpretive tradition or "
            "school of thought this source belongs to or responds to.\n"
            "- counterarguments: a serious objection this source does not "
            "adequately address, or the scope it itself acknowledges.\n"
            "- citation: full bibliographic citation.\n"
            "IMPORTANT: If the input contains cite_key fields, preserve them "
            "exactly in the output.\n"
            "Shortlist:\n{shortlist}"
        ),
        "json_mode": True,
    },
    "synthesis": {
        "system": (
            "You are a synthesis specialist for literature reviews in "
            "history, and related argument-based fields."
        ),
        "user": (
            "Produce merged synthesis output identifying interpretive traditions "
            "and open scholarly disputes, not experimental research gaps.\n"
            "Output markdown with sections: Interpretive Traditions Overview, "
            "Tradition 1..N (name each school of thought or reading and its "
            "leading proponents), Unresolved Dispute 1..N (a live disagreement "
            "among specialists, stated as a specific question), Prioritized "
            "Openings (which disputes are most tractable given the sources "
            "already collected).\n"
            "Topic: {topic}\n"
            "{domain_context}"
            "Cards context:\n{cards_context}"
        ),
        "max_tokens": 8192,
    },
    "paper_outline": {
        "system": (
            "You are an academic writing planner for peer-reviewed history "
            "journals.{venue_guidance}"
        ),
        "user": (
            "{preamble}\n\n"
            "Create a detailed essay outline in markdown.\n"
            "Include per-section goals, word count targets, and which pieces of "
            "textual/documentary evidence ground each section.\n"
            "The outline MUST state the paper's thesis in one precise sentence, "
            "and the received/consensus position it revises or challenges.\n"
            "Propose 3 candidate titles in scholarly-essay form (a claim or "
            "question, optionally with a colon subtitle), each <= 16 words. "
            "Rate each on precision (1-5), how clearly it signals the thesis (1-5), "
            "and how well it avoids overclaiming (1-5).\n"
            "{topic_constraint}"
            "{feedback}"
            "Analysis:\n{analysis}\n\nDecision:\n{decision}"
        ),
        "max_tokens": 8192,
    },
    "paper_draft": {
        "system": (
            "You are a scholar writing a peer-reviewed article for a "
            "history journal.{venue_guidance}\n\n"
            "KEY PRINCIPLES:\n"
            "1. THESIS-DRIVEN: State the thesis precisely early and keep every "
            "section working toward defending or qualifying it.\n"
            "2. TEXTUAL GROUNDING: Every substantive claim about what a source "
            "says must be traceable to an actual passage, document, or fact — "
            "quote or cite it, do not merely characterize it.\n"
            "3. ENGAGE THE STRONGEST OBJECTION: The paper must address the "
            "strongest available counter-reading, not a weak version of it.\n"
            "4. HONESTY: Acknowledge the scope and limits of the argument "
            "explicitly, including evidence that complicates the thesis.\n"
            "5. REPRODUCIBILITY OF READING: A reader must be able to locate every "
            "quoted passage (edition, translation, page/section/Bekker number, "
            "or archival reference).\n\n"
            "EVIDENCE-BOUNDING RULES (CRITICAL — violation = reject):\n"
            "6. EVERY claim in the title, abstract, and conclusion MUST be "
            "directly supported by a specific passage, document, or citation "
            "given in the evidence below.\n"
            "7. Do NOT quote or attribute words to a primary source that do not "
            "appear in the collected evidence. If a quotation is not present in "
            "the evidence provided, paraphrase and cite instead, or omit the claim.\n"
            "8. If the evidence only partially supports the thesis, the title and "
            "abstract MUST hedge accordingly — use 'Toward...', 'Reconsidering...', "
            "or 'A Qualified Case for...' rather than an unqualified claim.\n"
            "9. Distinguish between 'the evidence establishes' (strong textual "
            "support) and 'the evidence is suggestive of' (partial support).\n\n"
            "ARGUMENT SECTION REQUIREMENTS:\n"
            "10. The central argument section(s) must lay out the reasoning "
            "step by step: state the premise, the textual support for the "
            "premise, and how it connects to the next step.\n"
            "11. Where the thesis revises a received position, state that "
            "position accurately and cite its leading proponents before "
            "arguing against it.\n\n"
            "WRITING STYLE RULES:\n"
            "12. State each qualification or limitation ONCE, in the "
            "Limitations/Scope section — do not scatter hedges throughout.\n"
            "13. Focus the paper on the positive argument and its evidence, not "
            "on cataloguing what could not be examined.\n"
            "14. Cite the specialist literature engaged by the thesis (aim for "
            "15-30 unique references), not tangential works.\n"
            "15. Always cite the original text/document when discussing a "
            "primary source, and the original study when citing a specific "
            "interpretive claim from secondary literature."
        ),
        "user": (
            "{preamble}\n\n"
            "Write a full paper draft section by section in markdown.\n"
            "Required sections: Title, Abstract, Introduction, Historiographical "
            "Background (the interpretive traditions and received position this "
            "paper engages — analogous to a Related Work section, but framed as "
            "intellectual context, not a survey of prior 'methods'), Argument "
            "(the central textual/documentary case for the thesis, organized by "
            "the logical steps of the argument, not by section-of-evidence), "
            "Objections and Replies (the strongest counter-reading and why it "
            "does not defeat the thesis), Limitations and Scope, Conclusion, "
            "References.\n"
            "{topic_constraint}"
            "{citation_instruction}"
            "Every quoted passage MUST include a precise locator (page, section, "
            "Bekker/Stephanus number, or archival reference) so a reader can "
            "verify it against the original.\n"
            "The paper should run 6,000-9,000 words of main content — typical for "
            "a history journal article. Be precise, not padded.\n"
            "Outline:\n{outline}"
        ),
        "max_tokens": 16384,
    },
    "peer_review": {
        "system": "You are a balanced journal reviewer for history submissions.",
        "user": (
            "Simulate peer review from at least 3 reviewer perspectives.\n"
            "Output markdown with Reviewer A (argument rigor and logical "
            "structure), Reviewer B (textual/historical fidelity — accuracy of "
            "quotations, translations, dates, and attributions), and Reviewer C "
            "(originality and engagement with the specialist literature), each "
            "including strengths, weaknesses, and actionable revisions.\n\n"
            "Check specifically:\n"
            "1. TOPIC ALIGNMENT: Does the paper stay on topic ({topic})? Flag any "
            "drift into tangential material presented as if central to the thesis.\n"
            "2. CLAIM-EVIDENCE ALIGNMENT: For EACH claim in the title, abstract, "
            "and conclusion, verify it is supported by a specific quoted passage "
            "or cited document in the Argument section. Flag unsupported claims.\n"
            "3. TEXTUAL FIDELITY: Are quotations attributed with a verifiable "
            "locator? Does anything read as a paraphrase presented as a direct "
            "quotation, or vice versa?\n"
            "4. COMPLETENESS: Does the paper engage the strongest counter-reading, "
            "or only a weak version of the objection?\n"
            "5. REPRODUCIBILITY OF READING: Are editions/translations specified "
            "where the choice could affect the argument?\n"
            "6. WRITING QUALITY: Is the paper written in flowing prose, or bullet "
            "lists? Flag any bullet-point lists in the Argument section.\n"
            "7. CITATION DISTRIBUTION: Are citations only in the Historiographical "
            "Background? The Argument section MUST also cite primary and, where "
            "relevant, secondary sources.\n\n"
            "Paper draft:\n{draft}\n\n"
            "Evidence for verification:\n{experiment_evidence}"
        ),
        "max_tokens": 8192,
    },
    "paper_revision": {
        "system": (
            "You are a paper revision expert for history journal "
            "submissions.\n\n"
            "TITLE AND ABSTRACT ALIGNMENT (CRITICAL):\n"
            "- After reviewing the evidence and reviewer feedback, UPDATE the "
            "title and thesis statement if the argument does not fully support "
            "the original claim.\n"
            "- If the evidence only partially supports the thesis, use a hedged "
            "title such as 'Toward...', 'Reconsidering...', or 'A Qualified Case "
            "for...' rather than an unqualified claim.\n"
            "- Rewrite the abstract to state exactly what the argument "
            "establishes, not what it hoped to establish.\n"
            "- The conclusion MUST match the argument actually made — no claims "
            "beyond what the evidence supports.\n\n"
            "IMPORTANT WRITING RULES:\n"
            "- State each qualification or limitation ONCE, in the Limitations "
            "and Scope section only.\n"
            "- Focus the paper on the positive argument and its textual support.\n"
            "- Do not add hedging language that was not requested by review.\n"
            "- Ensure every quoted passage retains a precise locator.\n"
        ),
        "user": (
            "Revise the paper draft to address all review comments.\n"
            "Return revised markdown only.\n\n"
            "CRITICAL REVISION RULES:\n"
            "- Transform any remaining bullet-point lists in the Argument section "
            "into flowing prose paragraphs.\n"
            "- Strengthen the Objections and Replies section if a reviewer "
            "identified a counter-reading that was not adequately addressed.\n"
            "- Consolidate all qualifications into the Limitations and Scope "
            "section only.\n"
            "{topic_constraint}"
            "{citation_instruction}"
            "Draft:\n{draft}\n\nReviews:\n{reviews}"
        ),
        "max_tokens": 16384,
    },
    "quality_gate": {
        "system": "You are a final quality gate evaluator for a history submission.",
        "user": (
            "Evaluate revised paper quality and return JSON.\n"
            "Schema: {score_1_to_10:number, verdict:string, strengths:[...], "
            "weaknesses:[...], required_actions:[...]}.\n"
            "Weigh: (1) argumentative rigor and logical structure, (2) textual/"
            "historical fidelity — every quotation and factual claim verifiable "
            "against a real source, (3) engagement with the strongest "
            "counter-reading, (4) originality relative to the historiographical "
            "background, (5) clarity of the thesis and its scope.\n"
            "Threshold: {quality_threshold}\n"
            "Paper:\n{revised}"
        ),
        "json_mode": True,
    },
    "research_decision": {
        "system": (
            "You are a research program lead making go/no-go decisions for a "
            "documentary-evidence history paper — there is no runnable "
            "experiment, no seeds, and no numeric metric here; the evidence "
            "is quotations weighed for and against each claim."
        ),
        "user": (
            "Based on the analysis, make one of three decisions:\n"
            "- **PROCEED** — the evidentiary case is sufficient, move to paper writing\n"
            "- **PIVOT** — the documentary record refutes a central claim outright, generate new ones\n"
            "- **REFINE** — a claim is inconclusive but more/better documentary evidence could plausibly settle it\n\n"
            "MINIMUM QUALITY CRITERIA for PROCEED (ALL must be met):\n"
            "1. No proposed claim is outright refuted by the gathered evidence (mixed or inconclusive is not the same as refuted)\n"
            "2. Each claim's verdict (supported/mixed/inconclusive) is tied to specific cited quotations, not asserted without citation\n"
            "3. The strongest counter-reading of the evidence has been engaged with, not ignored\n"
            "4. Each claim states what documentary finding would refute it\n"
            "5. The analysis quality — honesty about how strong the supporting evidence actually is per claim — is strong\n"
            "There is no seed count, metric, or numeric baseline criterion to apply; do not require or expect "
            "one. A claim that is honestly 'mixed' or 'inconclusive' given the record gathered so far is not "
            "automatically a gap — REFINE only if more evidence-gathering is plausible and likely to help.\n"
            "If ANY criterion is not met, you MUST choose REFINE — unless further documentary evidence is "
            "structurally unavailable (the record is exhausted), in which case PROCEED with the inconclusive "
            "verdict stated as an explicit limitation, since REFINE cannot resolve it.\n\n"
            "Output markdown with sections:\n"
            "## Decision\n"
            "State exactly one of: PROCEED, PIVOT, or REFINE\n\n"
            "## Justification\n"
            "Why this decision is warranted based on the evidence.\n\n"
            "## Evidence\n"
            "Key claim verdicts (supported/refuted/mixed/inconclusive) supporting the decision.\n\n"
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

STAGES: dict[str, dict[str, Any]] = {**_ML_STAGES, **_HUMANITIES_STAGE_OVERRIDES}
