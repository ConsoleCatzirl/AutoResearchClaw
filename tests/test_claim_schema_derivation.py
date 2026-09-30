"""Tests for researchclaw/pipeline/claim_schema.py's vacuous_premise_ids().

Covers a failure shape seen in live stage-12 runs: a derivation step that mixes a proposed claim with a
baseline/ablation id and references "premise:<id>" in its own depends_on,
but which nothing in the claim's real conclusion chain ever depends on —
an orphaned side-note, not a genuine fork in the reasoning graph.
"""

from __future__ import annotations

from researchclaw.pipeline.claim_schema import ClaimSet, vacuous_premise_ids


def _claims() -> list[dict]:
    return [
        {"id": "H1", "type": "proposed", "text": "The thesis."},
        {"id": "B1", "type": "baseline", "text": "The baseline.", "targets": ["H1"]},
        {"id": "A1", "type": "ablation", "text": "The ablation.", "targets": ["H1"]},
    ]


def test_premise_used_directly_is_not_vacuous() -> None:
    claim_set = ClaimSet.from_raw_list(_claims())
    derivation_items = [
        {"id": "d1", "claim_ids": ["H1"], "depends_on": ["premise:B1"]},
        {"id": "d2", "claim_ids": ["H1"], "depends_on": ["premise:A1", "d1"]},
    ]
    assert vacuous_premise_ids(claim_set, derivation_items) == set()


def test_premise_never_referenced_is_vacuous() -> None:
    claim_set = ClaimSet.from_raw_list(_claims())
    derivation_items = [
        {"id": "d1", "claim_ids": ["H1"], "depends_on": ["premise:B1"]},
    ]
    assert vacuous_premise_ids(claim_set, derivation_items) == {"A1"}


def test_orphaned_side_note_is_still_vacuous() -> None:
    """The observed failure shape: a step whose claim_ids
    mixes H1+A1 and whose own depends_on names "premise:A1" — but which
    nothing in the real H1 conclusion chain (d1->d2->d3) ever depends on.
    Citing a premise from a dead-end note doesn't make it load-bearing.
    """
    claim_set = ClaimSet.from_raw_list(_claims())
    derivation_items = [
        {"id": "d1", "claim_ids": ["H1"], "depends_on": ["premise:B1"]},
        {"id": "d2", "claim_ids": ["H1"], "depends_on": ["d1"]},
        {"id": "d3", "claim_ids": ["H1"], "depends_on": ["d2"]},
        # Orphan: references premise:A1, but nothing depends on "orphan".
        {"id": "orphan", "claim_ids": ["H1", "A1"], "depends_on": ["premise:A1", "d1"]},
    ]
    assert vacuous_premise_ids(claim_set, derivation_items) == {"A1"}


def test_premise_reachable_transitively_through_mixed_step_is_not_vacuous() -> None:
    """A1 is used by a mixed H1+A1 step that a REAL conclusion step
    depends on — reachable transitively, so genuinely load-bearing."""
    claim_set = ClaimSet.from_raw_list(_claims())
    derivation_items = [
        {"id": "d1", "claim_ids": ["H1"], "depends_on": ["premise:B1"]},
        {"id": "mixed", "claim_ids": ["H1", "A1"], "depends_on": ["premise:A1", "d1"]},
        {"id": "d2", "claim_ids": ["H1"], "depends_on": ["mixed"]},
    ]
    assert vacuous_premise_ids(claim_set, derivation_items) == set()


def test_no_claims_no_vacuous() -> None:
    claim_set = ClaimSet.from_raw_list([])
    assert vacuous_premise_ids(claim_set, []) == set()
