"""Stage 6 re-runs: resumable per card, and cards carried forward from the previous version."""

from __future__ import annotations

import json
from typing import Any

import pytest


class _FakeLLMResponse:
    def __init__(self, content: str) -> None:
        self.content = content
        self.model = "fake-model"
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.finish_reason = "stop"
        self.truncated = False
        self.raw: dict[str, Any] = {}


class _FakeLLMClient:
    def __init__(self, content: str) -> None:
        self._content = content
        self.config = type("Cfg", (), {"base_url": "http://fake", "api_key": "k"})()

    def chat(self, *_args: Any, **_kwargs: Any) -> _FakeLLMResponse:
        return _FakeLLMResponse(self._content)


def _make_minimal_config(tmp_path: Any) -> Any:
    from researchclaw.config import RCConfig
    data = {
        "project": {"name": "rc-test", "mode": "docs-first"},
        "research": {
            "topic": "test topic for stage 3",
            "domains": ["ml"],
            "daily_paper_count": 2,
            "quality_threshold": 8.2,
        },
        "runtime": {"timezone": "UTC"},
        "notifications": {"channel": "local"},
        "knowledge_base": {"backend": "markdown", "root": str(tmp_path / "kb")},
        "openclaw_bridge": {"use_memory": True, "use_message": True},
        "llm": {
            "provider": "openai-compatible",
            "base_url": "http://localhost:1234/v1",
            "api_key_env": "RC_TEST_KEY",
            "api_key": "inline-test-key",
            "primary_model": "fake-model",
            "fallback_models": [],
        },
        "security": {"hitl_required_stages": [5, 9, 20]},
        "experiment": {"mode": "sandbox"},
    }
    return RCConfig.from_dict(data, project_root=tmp_path, check_paths=False)


class _CountingFakeLLMClient:
    """Like _FakeLLMClient, but records how many times chat() was called and
    what the shortlist looked like each time — used to prove that a resumed
    knowledge_extract run doesn't re-ask the LLM about already-complete rows."""

    def __init__(self, content: str) -> None:
        self._content = content
        self.config = type("Cfg", (), {"base_url": "http://fake", "api_key": "k"})()
        self.call_count = 0
        self.last_user_prompt = ""

    def chat(self, messages: Any = None, *_args: Any, **kwargs: Any) -> Any:
        self.call_count += 1
        user = kwargs.get("user")
        if user is None and messages:
            for m in messages:
                if isinstance(m, dict) and m.get("role") == "user":
                    user = m.get("content", "")
        self.last_user_prompt = user or ""
        return _FakeLLMResponse(self._content)


class TestKnowledgeExtractResume:
    """Stage 6 is idempotent/resumable: an existing card with every required
    field already populated is left untouched and excluded from the LLM
    prompt, so a resumed run (after a failure, or a deliberate re-run) only
    pays for what's actually missing — this matters most for knowledge
    extraction because the whole shortlist is normally processed in one LLM
    call, so without this a resume redoes 100% of the work every time."""

    @pytest.fixture()
    def setup(self, tmp_path: Any) -> tuple[Any, ...]:
        from researchclaw.adapters import AdapterBundle
        cfg = _make_minimal_config(tmp_path)
        adapters = AdapterBundle()
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        s5 = run_dir / "stage-05"
        s5.mkdir()
        rows = [
            {"cite_key": "alpha2020one", "title": "Alpha Paper"},
            {"cite_key": "beta2021two", "title": "Beta Paper"},
        ]
        (s5 / "shortlist.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8",
        )
        stage_dir = run_dir / "stage-06"
        stage_dir.mkdir()
        return cfg, adapters, stage_dir, run_dir

    _COMPLETE_ALPHA_CARD = (
        "# Alpha Paper\n\n"
        "## Cite_Key\nalpha2020one\n\n"
        "## Problem\nSome problem\n\n"
        "## Method\nSome method\n\n"
        "## Data\nSome data\n\n"
        "## Metrics\nSome metric\n\n"
        "## Findings\nSome finding\n\n"
        "## Limitations\nSome limitation\n\n"
        "## Citation\nAlpha, A. (2020). Alpha Paper.\n"
    )

    def test_complete_existing_card_is_untouched_and_excluded_from_llm_prompt(
        self, setup: Any,
    ) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_knowledge_extract,
        )
        cfg, adapters, stage_dir, run_dir = setup
        cards_dir = stage_dir / "cards"
        cards_dir.mkdir()
        (cards_dir / "alpha2020one.md").write_text(
            self._COMPLETE_ALPHA_CARD, encoding="utf-8",
        )
        before_mtime = (cards_dir / "alpha2020one.md").stat().st_mtime_ns

        payload = {"cards": [{"cite_key": "beta2021two", "title": "Beta Paper"}]}
        llm = _CountingFakeLLMClient(content=json.dumps(payload))
        _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)

        # alpha's card is byte-for-byte untouched.
        assert (cards_dir / "alpha2020one.md").read_text(encoding="utf-8") == (
            self._COMPLETE_ALPHA_CARD
        )
        assert (cards_dir / "alpha2020one.md").stat().st_mtime_ns == before_mtime
        # beta's card was generated.
        assert (cards_dir / "beta2021two.md").exists()
        # alpha's cite_key must not appear in what was sent to the LLM.
        assert "alpha2020one" not in llm.last_user_prompt

    def test_no_llm_call_when_every_row_already_has_a_complete_card(
        self, setup: Any,
    ) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_knowledge_extract,
        )
        cfg, adapters, stage_dir, run_dir = setup
        cards_dir = stage_dir / "cards"
        cards_dir.mkdir()
        (cards_dir / "alpha2020one.md").write_text(
            self._COMPLETE_ALPHA_CARD, encoding="utf-8",
        )
        beta_card = self._COMPLETE_ALPHA_CARD.replace(
            "alpha2020one", "beta2021two"
        ).replace("Alpha Paper", "Beta Paper")
        (cards_dir / "beta2021two.md").write_text(beta_card, encoding="utf-8")

        llm = _CountingFakeLLMClient(content=json.dumps({"cards": []}))
        result = _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)

        assert llm.call_count == 0
        assert result.status.name == "DONE"
        written = {p.name for p in cards_dir.glob("*.md")}
        assert written == {"alpha2020one.md", "beta2021two.md"}

    def test_incomplete_existing_card_is_regenerated(self, setup: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_knowledge_extract,
        )
        cfg, adapters, stage_dir, run_dir = setup
        cards_dir = stage_dir / "cards"
        cards_dir.mkdir()
        # Missing "Metrics" content — incomplete per the computational schema.
        incomplete = self._COMPLETE_ALPHA_CARD.replace(
            "## Metrics\nSome metric\n\n", "## Metrics\n\n"
        )
        (cards_dir / "alpha2020one.md").write_text(incomplete, encoding="utf-8")

        payload = {
            "cards": [
                {"cite_key": "alpha2020one", "title": "Alpha Paper", "metrics": "regenerated"},
                {"cite_key": "beta2021two", "title": "Beta Paper"},
            ]
        }
        llm = _CountingFakeLLMClient(content=json.dumps(payload))
        _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)

        assert llm.call_count == 1
        assert "alpha2020one" in llm.last_user_prompt
        # Regenerated with the new content, not left as the incomplete stub.
        content = (cards_dir / "alpha2020one.md").read_text(encoding="utf-8")
        assert "regenerated" in content

    def test_card_no_longer_in_shortlist_is_kept_additively(self, setup: Any) -> None:
        """Card reuse is strictly additive: a card whose cite_key has fallen
        out of the current shortlist is kept on disk rather than deleted, so
        a shortlist rerun (screening/dedup change) can't silently destroy
        previously-extracted content. Downstream stages are free to ignore it."""
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_knowledge_extract,
        )
        cfg, adapters, stage_dir, run_dir = setup
        cards_dir = stage_dir / "cards"
        cards_dir.mkdir()
        kept = self._COMPLETE_ALPHA_CARD.replace("alpha2020one", "gamma1999old")
        (cards_dir / "gamma1999old.md").write_text(kept, encoding="utf-8")

        payload = {"cards": [
            {"cite_key": "alpha2020one", "title": "Alpha Paper"},
            {"cite_key": "beta2021two", "title": "Beta Paper"},
        ]}
        llm = _CountingFakeLLMClient(content=json.dumps(payload))
        _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)

        written = {p.name for p in cards_dir.glob("*.md")}
        assert "gamma1999old.md" in written


class TestKnowledgeExtractPreviousVersionReuse:
    """Stage 6 also reuses cards across a stage RE-RUN, not just within one
    execution: when auto_version_completed_stage() has snapshotted a prior
    completed run to stage-06_v1/ (e.g. after a manual --from-stage rerun),
    a card for a cite_key still present in the current shortlist is copied
    forward instead of being re-extracted via a fresh LLM call."""

    @pytest.fixture()
    def setup(self, tmp_path: Any) -> tuple[Any, ...]:
        from researchclaw.adapters import AdapterBundle
        cfg = _make_minimal_config(tmp_path)
        adapters = AdapterBundle()
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        s5 = run_dir / "stage-05"
        s5.mkdir()
        rows = [
            {"cite_key": "alpha2020one", "title": "Alpha Paper"},
            {"cite_key": "beta2021two", "title": "Beta Paper"},
        ]
        (s5 / "shortlist.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8",
        )
        stage_dir = run_dir / "stage-06"
        stage_dir.mkdir()
        return cfg, adapters, stage_dir, run_dir

    _COMPLETE_ALPHA_CARD = (
        "# Alpha Paper\n\n"
        "## Cite_Key\nalpha2020one\n\n"
        "## Problem\nSome problem\n\n"
        "## Method\nSome method\n\n"
        "## Data\nSome data\n\n"
        "## Metrics\nSome metric\n\n"
        "## Findings\nSome finding\n\n"
        "## Limitations\nSome limitation\n\n"
        "## Citation\nAlpha, A. (2020). Alpha Paper.\n"
    )

    def test_card_copied_forward_from_previous_version_skips_llm(
        self, setup: Any,
    ) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_knowledge_extract,
        )
        cfg, adapters, stage_dir, run_dir = setup
        prev_cards_dir = run_dir / "stage-06_v1" / "cards"
        prev_cards_dir.mkdir(parents=True)
        (prev_cards_dir / "alpha2020one.md").write_text(
            self._COMPLETE_ALPHA_CARD, encoding="utf-8",
        )

        payload = {"cards": [{"cite_key": "beta2021two", "title": "Beta Paper"}]}
        llm = _CountingFakeLLMClient(content=json.dumps(payload))
        _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)

        cards_dir = stage_dir / "cards"
        assert (cards_dir / "alpha2020one.md").read_text(encoding="utf-8") == (
            self._COMPLETE_ALPHA_CARD
        )
        assert "alpha2020one" not in llm.last_user_prompt
        assert (cards_dir / "beta2021two.md").exists()

    def test_card_for_source_dropped_from_shortlist_is_still_copied_forward(
        self, setup: Any,
    ) -> None:
        """Copy-forward across a stage rerun is strictly additive: a card
        whose source fell out of the new shortlist is still carried forward
        rather than left behind, so a shortlist rerun can't silently destroy
        previously-extracted content. Stage 7 synthesis is free to ignore a card
        that no longer matches the current shortlist."""
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_knowledge_extract,
        )
        cfg, adapters, stage_dir, run_dir = setup
        prev_cards_dir = run_dir / "stage-06_v1" / "cards"
        prev_cards_dir.mkdir(parents=True)
        gamma_card = self._COMPLETE_ALPHA_CARD.replace(
            "alpha2020one", "gamma1999dropped"
        )
        (prev_cards_dir / "gamma1999dropped.md").write_text(
            gamma_card, encoding="utf-8",
        )

        payload = {"cards": [
            {"cite_key": "alpha2020one", "title": "Alpha Paper"},
            {"cite_key": "beta2021two", "title": "Beta Paper"},
        ]}
        llm = _CountingFakeLLMClient(content=json.dumps(payload))
        _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)

        cards_dir = stage_dir / "cards"
        assert (cards_dir / "gamma1999dropped.md").exists()

    def test_no_previous_version_is_a_noop(self, setup: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_knowledge_extract,
        )
        cfg, adapters, stage_dir, run_dir = setup

        payload = {"cards": [
            {"cite_key": "alpha2020one", "title": "Alpha Paper"},
            {"cite_key": "beta2021two", "title": "Beta Paper"},
        ]}
        llm = _CountingFakeLLMClient(content=json.dumps(payload))
        result = _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)

        assert result.status.name == "DONE"

    def test_card_scores_json_written_from_current_shortlist(
        self, setup: Any,
    ) -> None:
        """relevance_score/quality_score from each shortlist row are
        persisted to stage-06/card_scores.json (kept out of the card files, which
        are sent verbatim as LLM context)."""
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_knowledge_extract,
        )
        cfg, adapters, stage_dir, run_dir = setup
        # Override the fixture's shortlist with scored rows.
        (run_dir / "stage-05" / "shortlist.jsonl").write_text(
            "\n".join(json.dumps(r) for r in [
                {"cite_key": "alpha2020one", "title": "Alpha", "relevance_score": 0.9, "quality_score": 0.8},
                {"cite_key": "beta2021two", "title": "Beta", "relevance_score": 0.6, "quality_score": 0.5},
            ]) + "\n",
            encoding="utf-8",
        )
        payload = {"cards": [
            {"cite_key": "alpha2020one", "title": "Alpha"},
            {"cite_key": "beta2021two", "title": "Beta"},
        ]}
        llm = _CountingFakeLLMClient(content=json.dumps(payload))
        _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)

        scores = json.loads((stage_dir / "card_scores.json").read_text(encoding="utf-8"))
        assert scores["alpha2020one"] == {"relevance_score": 0.9, "quality_score": 0.8}
        assert scores["beta2021two"] == {"relevance_score": 0.6, "quality_score": 0.5}

    def test_card_scores_json_merged_forward_from_previous_version(
        self, setup: Any,
    ) -> None:
        """A dropped source's score survives the same additive rerun chain
        as its card, via the previous version's card_scores.json."""
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_knowledge_extract,
        )
        cfg, adapters, stage_dir, run_dir = setup
        prev_dir = run_dir / "stage-06_v1"
        prev_cards_dir = prev_dir / "cards"
        prev_cards_dir.mkdir(parents=True)
        (prev_cards_dir / "gamma1999dropped.md").write_text(
            "# Gamma\n## Cite_Key\ngamma1999dropped\n", encoding="utf-8",
        )
        prev_dir.joinpath("card_scores.json").write_text(
            json.dumps({"gamma1999dropped": {"relevance_score": 0.7, "quality_score": 0.6}}),
            encoding="utf-8",
        )

        payload = {"cards": [
            {"cite_key": "alpha2020one", "title": "Alpha Paper"},
            {"cite_key": "beta2021two", "title": "Beta Paper"},
        ]}
        llm = _CountingFakeLLMClient(content=json.dumps(payload))
        _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)

        scores = json.loads((stage_dir / "card_scores.json").read_text(encoding="utf-8"))
        assert scores["gamma1999dropped"] == {"relevance_score": 0.7, "quality_score": 0.6}
        # And its card was carried forward too (additive copy-forward).
        assert (stage_dir / "cards" / "gamma1999dropped.md").exists()


class TestParseCardMarkdown:
    def test_round_trips_card_fields(self) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _card_is_complete,
            _parse_card_markdown,
        )

        text = "# T\n\n## Cite_Key\nk2020\n\n## Problem\nP\nmore\n\n## Method\n\n"
        parsed = _parse_card_markdown(text)
        assert parsed == {"cite_key": "k2020", "problem": "P\nmore", "method": ""}
        assert _card_is_complete(parsed, ("cite_key", "problem"))
        assert not _card_is_complete(parsed, ("cite_key", "method"))
