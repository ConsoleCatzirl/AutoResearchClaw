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
stage 8's hypotheses, are cross-references well-formed).

Motivating incident: EXPERIMENT_DESIGN's prompt asked for "exactly one
proposed claim," so when stage 8 (HYPOTHESIS_GEN) produced 5 independent
hypotheses for a paper, 4 of them were silently reclassified as ablations
of the 1st — changing their semantic status (independently-testable claim
-> mere stress-test premise on someone else's claim) with nothing
downstream able to detect it. ``ClaimSet.check_coverage`` below is a
mechanical check for exactly that failure shape.

A `baseline`/`ablation` claim declares which `proposed` claim(s) it is
about via a `targets` list of `proposed`-claim ids — a direct forward
reference set at the point the claim is authored, rather than an
indirect shared label both sides would have to agree on after the fact.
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

SeverityAction = Literal["proceed", "fallback", "fail"]


def _count_hypotheses(hypotheses_md: str) -> int:
    return len(re.findall(r"^##\s+H\d+\b", hypotheses_md, re.MULTILINE))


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
           names an id that isn't any `proposed` claim in this set.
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
