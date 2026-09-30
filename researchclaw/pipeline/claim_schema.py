"""Content-schema layer for the falsifiable-claim structures used by the
non-computational EXPERIMENT_DESIGN path (``claims``: proposed/baseline/
ablation, see ``stage_impls/_experiment_design.py``) and, prospectively,
the computational path's analogous ``baselines``/``proposed_methods``/
``ablations`` structure.

``StageContract`` (``contracts.py``) verifies a stage produced the right
*file*. Nothing there verifies the file's *contents* are internally
coherent — that's this module's job. Wired into stage 9
(``_execute_nonexperimental_design`` in ``_experiment_design.py``) via
``ClaimSet.assess`` (input-side: does the claim set itself cover
stage 8's hypotheses, are cross-references well-formed) and stage 12
(``_execute_nonexperimental_evidence_collection`` in ``_execution.py``)
via ``ClaimSet.assess_derivation`` (output-side: did the derivation
actually use what it claims to have tested against). Stage 14 doesn't
yet run its own check on top of the verdicts it computes.

Motivating incident: EXPERIMENT_DESIGN's prompt asked for "exactly one
proposed claim," so when stage 8 (HYPOTHESIS_GEN) produced 5 independent
hypotheses for a paper, 4 of them were silently reclassified as ablations
of the 1st — changing their semantic status (independently-testable claim
-> mere stress-test premise on someone else's claim) with nothing
downstream able to detect it. ``ClaimSet.check_coverage`` below is a
mechanical check for exactly that failure shape.

A `baseline`/`ablation` claim declares which `proposed` claim(s) it is
about via a `targets` list of `proposed`-claim ids — a direct forward
reference set at the point the claim is authored, the same pattern stage
12's own ``derivation_items[].depends_on`` already uses
(``"premise:<claim_id>"``), rather than an indirect shared label both
sides would have to agree on after the fact.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

ClaimType = Literal["proposed", "baseline", "ablation"]
_VALID_TYPES = ("proposed", "baseline", "ablation")

Severity = Literal["error", "warning"]

# Severity policy thresholds (see ClaimSet.assess): below these ratios, a
# defect is common enough to be a normal LLM slip (warn and proceed);
# above them, it's system-wide incoherence rather than an isolated one.
# Deliberately conservative (lose the STRICT MAJORITY, not just "some") so
# a genuinely isolated ablation with a typo'd target, or one hypothesis
# reasonably folded into another, never halts a pipeline over noise.
UNDERCOVERAGE_FAIL_RATIO = 0.5
DANGLING_TARGET_FAIL_RATIO = 0.5
VACUOUS_PREMISE_FAIL_RATIO = 0.5

SeverityAction = Literal["proceed", "fallback", "fail"]


def _count_hypotheses(hypotheses_md: str) -> int:
    return len(re.findall(r"^##\s+H\d+\b", hypotheses_md, re.MULTILINE))


def _real_premise_usage(derivation_items: list[dict[str, Any]], proposed_ids: set[str]) -> set[str]:
    """Ids of `baseline`/`ablation` claims that actually feed the
    derivation of some `proposed` claim, found by tracing the dependency
    graph backward from each proposed claim's own chain — not by scanning
    every step's `depends_on` in isolation, which can't tell "this premise
    is a real link in the chain" apart from "this step's only job is to
    cite this premise and declare it irrelevant."

    Concretely: seed the walk from every step whose `claim_ids` is a
    non-empty subset of `proposed_ids` alone (no baseline/ablation id
    mixed in) — that's the step actually asserting something about a
    `proposed` claim, as opposed to a step ABOUT a specific ablation
    (`claim_ids` mixing in `ablation_X`) whose existence requires citing
    `premise:ablation_X` regardless of whether ablation_X was ever
    load-bearing. Then follow `depends_on` backward through step ids,
    collecting every `premise:<id>` reached along the way. A premise
    reachable this way — even indirectly, e.g. a `baseline` claim
    consumed several steps upstream of the final conclusion — is real
    usage. A premise cited only by its own dedicated ablation-test step,
    which nothing else in the chain depends on, never becomes reachable
    and is correctly reported as vacuous.
    """
    items_by_id: dict[str, dict[str, Any]] = {}
    frontier: list[str] = []
    for item in derivation_items:
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("id") or "")
        if not item_id:
            continue
        items_by_id[item_id] = item
        item_claim_ids = {str(c) for c in (item.get("claim_ids") or [])}
        if item_claim_ids and item_claim_ids <= proposed_ids:
            frontier.append(item_id)

    used: set[str] = set()
    seen: set[str] = set()
    stack = list(frontier)
    while stack:
        item_id = stack.pop()
        if item_id in seen:
            continue
        seen.add(item_id)
        item = items_by_id.get(item_id)
        if not item:
            continue
        for dep in item.get("depends_on") or []:
            dep = str(dep)
            if dep.startswith("premise:"):
                used.add(dep[len("premise:"):])
            elif dep in items_by_id:
                stack.append(dep)
    return used


def vacuous_premise_ids(claim_set: "ClaimSet", derivation_items: list[dict[str, Any]]) -> set[str]:
    """Ids of ``claim_set``'s `baseline`/`ablation` claims that no
    derivation step actually depends on (see ``_real_premise_usage``) —
    the same set ``check_derivation``/``assess_derivation`` report as
    vacuous, exposed directly so a repair loop (stage 13's
    ``_repair_vacuous_derivation``) can target exactly these ids on its
    next attempt instead of re-parsing warning text.
    """
    proposed_ids = {c.id for c in claim_set.proposed()}
    used = _real_premise_usage(derivation_items, proposed_ids)
    return {c.id for c in claim_set.claims if c.type != "proposed" and c.id not in used}


@dataclass(frozen=True)
class SeverityDecision:
    """What a stage should do with a freshly-parsed ClaimSet.

    - "proceed": write it out as-is (any issues are advisory — log them,
      don't act on them). The default outcome; most LLM output lands here.
    - "fallback": nothing salvageable (no claims survived validation, or
      no `proposed` claim did) — treat exactly like unparseable LLM
      output and substitute the deterministic fallback claims. There is
      no partial content worth preserving, so discarding it costs
      nothing, and it keeps the stage at StageStatus.DONE rather than
      halting a pipeline over output that was never going to be usable.
    - "fail": partial content survived, but enough of it is missing or
      structurally incoherent that a downstream stage would have NO
      signal anything is wrong (most hypotheses silently vanished, or
      most cross-references are dangling) — the exact shape of the
      incident that motivated this module. Falling back here would
      destroy the partial content that DID come through correctly;
      proceeding would silently build later stages on a known-bad
      foundation. Return StageStatus.FAILED instead, which halts the
      pipeline (see runner.py's handling of FAILED) so a human decides
      whether to retry, edit, or accept the loss explicitly.
    """
    action: SeverityAction
    reason: str | None
    issues: list[ClaimValidationIssue]


@dataclass(frozen=True)
class ClaimValidationIssue:
    severity: Severity
    claim_id: str | None
    message: str

    def __str__(self) -> str:
        where = f"[{self.claim_id}] " if self.claim_id else ""
        return f"{self.severity}: {where}{self.message}"


@dataclass
class Claim:
    id: str
    type: ClaimType
    text: str
    targets: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)

    @classmethod
    def from_raw(cls, raw: dict[str, Any], *, index: int) -> tuple[Claim | None, list[ClaimValidationIssue]]:
        """Coerce one raw LLM-produced dict into a Claim. Never raises —
        unrecoverable claims (no text) come back as (None, issues) so a
        malformed entry degrades to "dropped, logged" rather than crashing
        the whole stage, consistent with this pipeline's existing
        graceful-degradation posture (deterministic fallbacks, retry
        budgets in StageContract) rather than a hard-fail default.
        """
        issues: list[ClaimValidationIssue] = []
        claim_id = str(raw.get("id") or f"C{index + 1}")

        raw_type = raw.get("type", "proposed")
        if raw_type not in _VALID_TYPES:
            issues.append(ClaimValidationIssue(
                "warning", claim_id, f"unknown type {raw_type!r}, defaulting to 'proposed'",
            ))
            raw_type = "proposed"

        text = str(raw.get("text") or "").strip()
        if not text:
            issues.append(ClaimValidationIssue("error", claim_id, "empty text — claim dropped"))
            return None, issues

        targets = raw.get("targets") or []
        if not isinstance(targets, list):
            issues.append(ClaimValidationIssue("warning", claim_id, "targets was not a list, ignoring"))
            targets = []
        if raw_type == "proposed" and targets:
            issues.append(ClaimValidationIssue(
                "warning", claim_id, "a `proposed` claim declared `targets` — ignoring (nothing points from a claim to itself)",
            ))
            targets = []

        evidence_ids = raw.get("evidence_ids") or []
        if not isinstance(evidence_ids, list):
            issues.append(ClaimValidationIssue("warning", claim_id, "evidence_ids was not a list, ignoring"))
            evidence_ids = []

        return cls(
            id=claim_id, type=raw_type, text=text,
            targets=[str(t) for t in targets],
            evidence_ids=[str(e) for e in evidence_ids],
        ), issues


@dataclass
class ClaimSet:
    claims: list[Claim]
    issues: list[ClaimValidationIssue] = field(default_factory=list)

    @classmethod
    def from_raw_list(cls, raw_claims: list[dict[str, Any]]) -> ClaimSet:
        claims: list[Claim] = []
        issues: list[ClaimValidationIssue] = []
        seen_ids: set[str] = set()
        for i, raw in enumerate(raw_claims):
            if not isinstance(raw, dict):
                issues.append(ClaimValidationIssue("warning", None, f"claim at index {i} was not an object, skipped"))
                continue
            claim, claim_issues = Claim.from_raw(raw, index=i)
            issues.extend(claim_issues)
            if claim is None:
                continue
            if claim.id in seen_ids:
                issues.append(ClaimValidationIssue("warning", claim.id, "duplicate claim id"))
            seen_ids.add(claim.id)
            claims.append(claim)
        return cls(claims=claims, issues=issues)

    def proposed(self) -> list[Claim]:
        return [c for c in self.claims if c.type == "proposed"]

    def by_target(self) -> dict[str, list[Claim]]:
        """Map each `proposed` claim's id to the `baseline`/`ablation`
        claims whose `targets` name it. A claim with multiple targets
        appears under each one.
        """
        out: dict[str, list[Claim]] = {c.id: [] for c in self.proposed()}
        for c in self.claims:
            if c.type == "proposed":
                continue
            for target_id in c.targets:
                out.setdefault(target_id, []).append(c)
        return out

    def check_coverage(self, hypotheses_md: str) -> list[ClaimValidationIssue]:
        """Cross-check stage 8's hypotheses.md against this claim set.

        Three checks, all heuristic (regex/count-based, not semantic —
        deliberately cheap and mechanical rather than another LLM call
        whose own output would itself need checking):

        1. Undercoverage: fewer `proposed` claims than `## H<n>` headers
           in hypotheses.md. This is the exact shape of the motivating
           incident — N hypotheses in, fewer proposed claims out.
        2. Dangling target: a `baseline`/`ablation` claim's `targets`
           names an id that isn't any `proposed` claim in this set — the
           same failure shape stage 12's `depends_on` dangling-premise
           check already guards against, one level earlier.
        3. Untested proposed claim: a `proposed` claim with no `baseline`
           (required) or no `ablation` (recommended) targeting it.
        """
        issues = list(self.issues)
        n_hypotheses = _count_hypotheses(hypotheses_md)
        proposed = self.proposed()
        n_proposed = len(proposed)

        if n_hypotheses and n_proposed < n_hypotheses:
            issues.append(ClaimValidationIssue(
                "warning", None,
                f"{n_hypotheses} independent hypotheses in hypotheses.md but only "
                f"{n_proposed} `proposed` claim(s) in exp_plan.yaml — "
                f"{n_hypotheses - n_proposed} hypothesis(es) may have been flattened "
                "into ablations instead of getting their own claim.",
            ))

        proposed_ids = {c.id for c in proposed}
        for c in self.claims:
            if c.type == "proposed":
                continue
            for target_id in c.targets:
                if target_id not in proposed_ids:
                    issues.append(ClaimValidationIssue(
                        "error", c.id,
                        f"targets {target_id!r}, which is not a `proposed` claim in this plan",
                    ))

        by_target = self.by_target()
        for c in proposed:
            targeting = by_target.get(c.id, [])
            if not any(t.type == "baseline" for t in targeting):
                issues.append(ClaimValidationIssue("warning", c.id, "no `baseline` claim targets this proposed claim"))
            if not any(t.type == "ablation" for t in targeting):
                issues.append(ClaimValidationIssue("warning", c.id, "no `ablation` claim targets this proposed claim"))
        return issues

    def assess(self, hypotheses_md: str) -> SeverityDecision:
        """Apply the warn-mostly / fail-on-severe-loss policy (see
        SeverityDecision) and return what the calling stage should do.

        Deliberately draws the "fail" line at INFORMATION LOSS a
        downstream stage has no other way to notice, not at "the model
        didn't follow instructions perfectly." A `proposed` claim missing
        its `baseline` is left at "proceed" (a warning from
        check_coverage) because stage 14 already degrades that specific
        claim to a `gap_identified` verdict — a visible signal exists
        without any help from this method. Losing most of stage 8's
        hypotheses, or wiring most cross-references to ids that don't
        exist, has no such downstream safety net — nothing else would
        ever notice, which is what makes it "fail" rather than "warn".
        """
        issues = self.check_coverage(hypotheses_md)

        if not self.claims:
            return SeverityDecision("fallback", "no claims survived validation", issues)

        proposed = self.proposed()
        if not proposed:
            return SeverityDecision("fallback", "no `proposed` claim survived validation", issues)

        n_hypotheses = _count_hypotheses(hypotheses_md)
        if n_hypotheses and (len(proposed) / n_hypotheses) < UNDERCOVERAGE_FAIL_RATIO:
            return SeverityDecision(
                "fail",
                f"only {len(proposed)}/{n_hypotheses} independent hypotheses got their "
                "own `proposed` claim — most of stage 8's hypotheses are unaccounted for",
                issues,
            )

        targeting_claims = [c for c in self.claims if c.type != "proposed"]
        proposed_ids = {c.id for c in proposed}
        dangling = [c for c in targeting_claims if c.targets and not set(c.targets) & proposed_ids]
        if targeting_claims and (len(dangling) / len(targeting_claims)) > DANGLING_TARGET_FAIL_RATIO:
            return SeverityDecision(
                "fail",
                f"{len(dangling)}/{len(targeting_claims)} baseline/ablation claims target "
                "a `proposed` claim id that doesn't exist in this plan",
                issues,
            )

        return SeverityDecision("proceed", None, issues)

    def check_derivation(self, derivation_items: list[dict[str, Any]]) -> list[ClaimValidationIssue]:
        """Cross-check stage 12's ``derivation_items`` against this claim
        set — a second pass, downstream of ``check_coverage``, since a
        plan can pass every input-side check and still get a hollow
        derivation.

        Two checks:

        1. Dangling claim_ids: a derivation step's `claim_ids` names an id
           that isn't any claim in this plan. The structural analogue of
           `depends_on`'s existing dangling-premise guard in
           ``_collect_derivation_items``, one field over — that guard
           checks `depends_on`, never `claim_ids`.
        2. Vacuous premise: a `baseline`/`ablation` claim that no
           derivation step ever depends on via `premise:<its id>`. This
           is the "ablation passed because it was never wired in" shape
           from a real incident: two of a paper's four ablations were declared, targeted a real proposed claim,
           and were reported as "the derivation survives without this
           premise" — true only because the derivation never depended on
           it to begin with, not because it was tested and found
           non-load-bearing. A claim can't tell those two cases apart by
           reading the derivation's stated conclusion alone; it can only
           tell by checking, for every declared premise, whether any step
           actually names it.
        """
        issues = list(self.issues)
        claim_ids = {c.id for c in self.claims}

        for item in derivation_items:
            if not isinstance(item, dict):
                continue
            item_id = str(item.get("id", "?"))
            for cid in item.get("claim_ids") or []:
                if str(cid) not in claim_ids:
                    issues.append(ClaimValidationIssue(
                        "warning", item_id, f"claim_ids references {cid!r}, which is not a claim in this plan",
                    ))

        used_premises = _real_premise_usage(derivation_items, {c.id for c in self.proposed()})

        for c in self.claims:
            if c.type == "proposed":
                continue
            if c.id not in used_premises:
                issues.append(ClaimValidationIssue(
                    "warning", c.id,
                    f"declared as a `{c.type}` targeting {c.targets!r}, but no derivation "
                    "step depends on it — any 'survives without this premise' conclusion "
                    "for its target is vacuous, since the derivation never used it",
                ))
        return issues

    def assess_derivation(self, derivation_items: list[dict[str, Any]]) -> SeverityDecision:
        """Warn-mostly / fail-on-severe policy for stage 12's output,
        mirroring ``assess`` for stage 9's input. Never returns
        "fallback" — there's no deterministic substitute for a derivation
        the way there is for claims (see `_default_nonexperimental_claims`),
        so a severe case here can only be "proceed" (rare, isolated
        vacuous premises — self-limiting the same way a missing baseline
        is: it costs that one premise's evidentiary weight, not the
        claim's own established/gap_identified verdict) or "fail" (a real,
        established chain exists for some `proposed` claim, but most of
        the declared premises around it were never used, so nothing
        downstream can trust which conclusions were actually tested
        against anything).

        Deliberately does NOT escalate to "fail" when derivation_items is
        empty, or no `proposed` claim has any real derivation step at all
        (e.g. `llm=None`, or every step got dropped by
        `_collect_derivation_items`'s own dangling/forward-reference
        guard). That's a DIFFERENT failure shape — total absence, not
        false confidence — and it already has a downstream signal: stage
        14 marks every such claim `gap_identified` because it has no
        steps at all. Failing stage 12 on top of that would be
        redundant, not protective; this method exists to catch the
        opposite case, where a chain looks complete and passing but
        quietly never used the evidence it claims to have tested against.
        """
        issues = self.check_derivation(derivation_items)

        proposed_ids = {c.id for c in self.proposed()}
        has_real_chain = any(
            isinstance(item, dict)
            and {str(c) for c in (item.get("claim_ids") or [])} & proposed_ids
            and {str(c) for c in (item.get("claim_ids") or [])} <= proposed_ids
            for item in derivation_items
        )

        targeting_claims = [c for c in self.claims if c.type != "proposed"]
        used_premises = _real_premise_usage(derivation_items, proposed_ids)
        vacuous = [c for c in targeting_claims if c.id not in used_premises]
        if has_real_chain and targeting_claims and (len(vacuous) / len(targeting_claims)) > VACUOUS_PREMISE_FAIL_RATIO:
            return SeverityDecision(
                "fail",
                f"{len(vacuous)}/{len(targeting_claims)} baseline/ablation claims were "
                "never used by any derivation step — most of this plan's declared "
                "evidence was never actually tested against anything",
                issues,
            )

        return SeverityDecision("proceed", None, issues)
