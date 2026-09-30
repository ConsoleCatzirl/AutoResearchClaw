"""ClaimSet severity policy (``assess``) for claims-based exp_plans."""

from __future__ import annotations

from researchclaw.pipeline.claim_schema import ClaimSet

HYPOTHESES = "# Hypotheses\n\n## H1\nFirst.\n\n## H2\nSecond.\n\n## H3\nThird.\n"


def _claims(*rows: dict) -> ClaimSet:
    return ClaimSet.from_raw_list(list(rows))


def _proposed(cid: str) -> dict:
    return {"id": cid, "type": "proposed", "text": f"claim {cid}"}


def _targeting(cid: str, kind: str, target: str) -> dict:
    return {"id": cid, "type": kind, "text": f"{kind} {cid}", "targets": [target]}


def test_empty_claim_set_falls_back() -> None:
    decision = ClaimSet(claims=[]).assess(HYPOTHESES)
    assert decision.action == "fallback"


def test_no_proposed_claim_falls_back() -> None:
    cs = _claims(_targeting("B1", "baseline", "C1"))
    assert cs.assess(HYPOTHESES).action == "fallback"


def test_most_hypotheses_lost_fails() -> None:
    cs = _claims(_proposed("C1"))
    decision = cs.assess(HYPOTHESES)
    assert decision.action == "fail"
    assert "1/3" in (decision.reason or "")


def test_full_coverage_proceeds() -> None:
    cs = _claims(_proposed("C1"), _proposed("C2"), _proposed("C3"))
    decision = cs.assess(HYPOTHESES)
    assert decision.action == "proceed"
    # Missing baselines/ablations are advisory, not fatal.
    assert any("baseline" in str(i) for i in decision.issues)


def test_mostly_dangling_targets_fail() -> None:
    cs = _claims(
        _proposed("C1"),
        _targeting("B1", "baseline", "nope"),
        _targeting("A1", "ablation", "nope"),
    )
    decision = cs.assess("# Hypotheses\n\n## H1\nOnly one.\n")
    assert decision.action == "fail"
    assert "target" in (decision.reason or "")


def test_no_hypothesis_headers_skips_coverage_check() -> None:
    cs = _claims(_proposed("C1"))
    assert cs.assess("free-form hypotheses").action == "proceed"
