"""Stage 7 card selection: current-shortlist cards always, score-gated pool cards fill the rest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from researchclaw.config import RCConfig


@pytest.fixture()
def rc_config(tmp_path: Path) -> RCConfig:
    return RCConfig.from_dict(
        {
            "project": {"name": "t", "mode": "docs-first"},
            "research": {"topic": "t", "domains": []},
            "runtime": {"timezone": "UTC"},
            "notifications": {"channel": "local"},
            "knowledge_base": {"backend": "markdown", "root": str(tmp_path / "kb")},
            "openclaw_bridge": {},
            "llm": {"provider": "openai-compatible", "base_url": "http://x/v1",
                    "api_key_env": "K", "api_key": "k"},
        },
        project_root=tmp_path, check_paths=False,
    )


class TestSynthesisPoolReincorporation:
    """Stage 6 is additive across reruns (a card is kept even after its
    source falls out of the shortlist; see _execute_knowledge_extract), so
    _select_synthesis_cards decides which of stage-06/cards/ actually feeds
    Stage 7 synthesis: every current-shortlist card, plus pool leftovers
    ranked by their persisted relevance_score and gated at
    literature_filters.pool_reincorporation_min_relevance."""

    def _write_shortlist(self, run_dir: Path, cite_keys: list[str]) -> None:
        s5 = run_dir / "stage-05"
        s5.mkdir(parents=True, exist_ok=True)
        rows = [{"cite_key": ck, "title": ck} for ck in cite_keys]
        (s5 / "shortlist.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8",
        )

    def _write_cards(
        self, cards_dir: Path, cite_keys: list[str], scores: dict[str, float] | None = None,
    ) -> None:
        cards_dir.mkdir(parents=True, exist_ok=True)
        for ck in cite_keys:
            (cards_dir / f"{ck}.md").write_text(f"# {ck}\ncontent", encoding="utf-8")
        if scores:
            (cards_dir.parent / "card_scores.json").write_text(
                json.dumps(
                    {ck: {"relevance_score": s, "quality_score": s} for ck, s in scores.items()}
                ),
                encoding="utf-8",
            )

    def test_current_shortlist_cards_always_selected_regardless_of_score(
        self, tmp_path: Path, rc_config: RCConfig,
    ) -> None:
        from researchclaw.pipeline.stage_impls._synthesis import _select_synthesis_cards

        run_dir = tmp_path / "run"
        self._write_shortlist(run_dir, ["alpha2020one"])
        cards_dir = run_dir / "stage-06" / "cards"
        self._write_cards(cards_dir, ["alpha2020one"], scores={"alpha2020one": 0.0})

        selected, shortlist_keys, resurfaced, gated_out = _select_synthesis_cards(
            run_dir, str(cards_dir), rc_config,
        )
        assert [p.stem for p in selected] == ["alpha2020one"]
        assert shortlist_keys == ["alpha2020one"]
        assert resurfaced == []
        assert gated_out == []

    def test_pool_card_above_threshold_is_resurfaced(
        self, tmp_path: Path, rc_config: RCConfig,
    ) -> None:
        from researchclaw.pipeline.stage_impls._synthesis import _select_synthesis_cards

        run_dir = tmp_path / "run"
        self._write_shortlist(run_dir, ["alpha2020one"])
        cards_dir = run_dir / "stage-06" / "cards"
        self._write_cards(
            cards_dir,
            ["alpha2020one", "gamma1999pool"],
            scores={"alpha2020one": 1.0, "gamma1999pool": 0.75},
        )

        selected, shortlist_keys, resurfaced, gated_out = _select_synthesis_cards(
            run_dir, str(cards_dir), rc_config,
        )
        assert {p.stem for p in selected} == {"alpha2020one", "gamma1999pool"}
        assert resurfaced == ["gamma1999pool"]
        assert gated_out == []

    def test_pool_card_below_threshold_is_gated_out(
        self, tmp_path: Path, rc_config: RCConfig,
    ) -> None:
        from researchclaw.pipeline.stage_impls._synthesis import _select_synthesis_cards

        run_dir = tmp_path / "run"
        self._write_shortlist(run_dir, ["alpha2020one"])
        cards_dir = run_dir / "stage-06" / "cards"
        self._write_cards(
            cards_dir,
            ["alpha2020one", "weak2010pool"],
            scores={"alpha2020one": 1.0, "weak2010pool": 0.2},
        )

        selected, shortlist_keys, resurfaced, gated_out = _select_synthesis_cards(
            run_dir, str(cards_dir), rc_config,
        )
        assert {p.stem for p in selected} == {"alpha2020one"}
        assert resurfaced == []
        assert gated_out == ["weak2010pool"]

    def test_pool_card_with_no_recorded_score_is_gated_out(
        self, tmp_path: Path, rc_config: RCConfig,
    ) -> None:
        """A pool card that predates this feature has no card_scores.json
        entry — treated as score 0, excluded rather than silently trusted."""
        from researchclaw.pipeline.stage_impls._synthesis import _select_synthesis_cards

        run_dir = tmp_path / "run"
        self._write_shortlist(run_dir, ["alpha2020one"])
        cards_dir = run_dir / "stage-06" / "cards"
        self._write_cards(cards_dir, ["alpha2020one", "unscored2010pool"])

        selected, shortlist_keys, resurfaced, gated_out = _select_synthesis_cards(
            run_dir, str(cards_dir), rc_config,
        )
        assert {p.stem for p in selected} == {"alpha2020one"}
        assert "unscored2010pool" in gated_out

    def test_card_name_is_matched_through_safe_filename(
        self, tmp_path: Path, rc_config: RCConfig,
    ) -> None:
        from researchclaw.pipeline._helpers import _safe_filename
        from researchclaw.pipeline.stage_impls._synthesis import _select_synthesis_cards

        odd_key = "smith:2020/one"
        run_dir = tmp_path / "run"
        self._write_shortlist(run_dir, [odd_key])
        cards_dir = run_dir / "stage-06" / "cards"
        self._write_cards(cards_dir, [_safe_filename(odd_key)])

        selected, shortlist_keys, resurfaced, _ = _select_synthesis_cards(
            run_dir, str(cards_dir), rc_config,
        )
        assert [p.stem for p in selected] == [_safe_filename(odd_key)]
        assert resurfaced == []

    def test_pool_fill_ranked_by_score_and_capped_at_budget(
        self, tmp_path: Path, rc_config: RCConfig,
    ) -> None:
        from researchclaw.pipeline.stage_impls._synthesis import (
            _SYNTHESIS_CARDS_BUDGET,
            _select_synthesis_cards,
        )

        run_dir = tmp_path / "run"
        # Fill the shortlist itself right up to the budget so only 2 pool
        # slots remain, and give the pool 3 eligible candidates — the
        # lowest-scored of the three must be left out.
        shortlist_keys = [f"cur{i}" for i in range(_SYNTHESIS_CARDS_BUDGET - 2)]
        self._write_shortlist(run_dir, shortlist_keys)
        cards_dir = run_dir / "stage-06" / "cards"
        pool_scores = {"pool_low": 0.55, "pool_mid": 0.7, "pool_high": 0.95}
        self._write_cards(
            cards_dir, shortlist_keys + list(pool_scores), scores=pool_scores,
        )

        selected, _, resurfaced, gated_out = _select_synthesis_cards(
            run_dir, str(cards_dir), rc_config,
        )
        assert len(selected) == _SYNTHESIS_CARDS_BUDGET
        assert set(resurfaced) == {"pool_high", "pool_mid"}
        assert gated_out == []  # pool_low wasn't below threshold, just outranked
        assert "pool_low" not in resurfaced


def test_pool_floor_is_configurable(tmp_path: Path) -> None:
    from researchclaw.config import LiteratureFiltersConfig

    cfg = RCConfig.from_dict(
        {
            "project": {"name": "t", "mode": "docs-first"},
            "research": {"topic": "t"},
            "runtime": {"timezone": "UTC"},
            "notifications": {"channel": "local"},
            "knowledge_base": {"backend": "markdown", "root": str(tmp_path / "kb")},
            "openclaw_bridge": {},
            "llm": {"provider": "openai-compatible", "base_url": "http://x/v1",
                    "api_key_env": "K", "api_key": "k"},
            "literature_filters": {"pool_reincorporation_min_relevance": 0.8},
        },
        project_root=tmp_path, check_paths=False,
    )
    assert cfg.literature_filters.pool_reincorporation_min_relevance == 0.8
    assert LiteratureFiltersConfig().pool_reincorporation_min_relevance == 0.5
