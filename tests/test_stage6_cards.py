"""Stage 6 (KNOWLEDGE_EXTRACT): cite_key card names, full-text source linking, seed cards."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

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


def _with_fetch_mode(cfg: Any, mode: str) -> Any:
    import dataclasses

    return dataclasses.replace(
        cfg,
        literature_filters=dataclasses.replace(
            cfg.literature_filters, fetch_full_text=mode
        ),
    )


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


class TestKnowledgeExtractCardNaming:
    """Stage 6 names cards after the `cite_key` field (not LLM-supplied
    `card_id` or numeric ordinals), clears stale cards from prior runs, and
    disambiguates duplicate cite_keys with a `_NN` suffix."""

    @pytest.fixture()
    def setup(self, tmp_path: Any) -> tuple[Any, ...]:
        from researchclaw.adapters import AdapterBundle
        cfg = _make_minimal_config(tmp_path)
        adapters = AdapterBundle()
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        # Stage 5 shortlist (required input)
        s5 = run_dir / "stage-05"
        s5.mkdir()
        (s5 / "shortlist.jsonl").write_text(
            json.dumps({"cite_key": "egbert2020fiction", "title": "Fiction"}) + "\n",
            encoding="utf-8",
        )
        stage_dir = run_dir / "stage-06"
        stage_dir.mkdir()
        return cfg, adapters, stage_dir, run_dir

    def test_cards_named_by_cite_key(self, setup: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_knowledge_extract,
        )
        cfg, adapters, stage_dir, _ = setup
        run_dir = stage_dir.parent
        # LLM returns two cards. Neither carries a `card_id` field — only
        # `cite_key`. The naming must come from cite_key alone.
        payload = {
            "cards": [
                {"cite_key": "biber2021extending", "title": "Extending text-linguistic studies"},
                {"cite_key": "camp2025linguistic", "title": "Linguistic Variation, Agency, and Style"},
            ]
        }
        llm = _FakeLLMClient(content=json.dumps(payload))
        _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)
        written = {p.name for p in (stage_dir / "cards").glob("*.md")}
        assert written == {"biber2021extending.md", "camp2025linguistic.md"}

    def test_cite_key_wins_over_card_id_when_both_present(self, setup: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_knowledge_extract,
        )
        cfg, adapters, stage_dir, _ = setup
        run_dir = stage_dir.parent
        payload = {
            "cards": [
                {
                    "cite_key": "egbert2024register",
                    "card_id": "1",
                    "title": "Register and dual nature",
                },
            ]
        }
        llm = _FakeLLMClient(content=json.dumps(payload))
        _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)
        written = {p.name for p in (stage_dir / "cards").glob("*.md")}
        assert written == {"egbert2024register.md"}
        # Filename comes from cite_key, NOT from the LLM-supplied card_id="1".
        assert "1.md" not in written

    def test_falls_back_to_card_id_when_cite_key_missing(self, setup: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_knowledge_extract,
        )
        cfg, adapters, stage_dir, _ = setup
        run_dir = stage_dir.parent
        # No cite_key — fall back to card_id (sanitized).
        payload = {
            "cards": [
                {"card_id": "talmy1988force_01", "title": "Force Dynamics"},
            ]
        }
        llm = _FakeLLMClient(content=json.dumps(payload))
        _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)
        written = {p.name for p in (stage_dir / "cards").glob("*.md")}
        assert written == {"talmy1988force_01.md"}

    def test_falls_back_to_ordinal_when_both_missing(self, setup: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_knowledge_extract,
        )
        cfg, adapters, stage_dir, _ = setup
        run_dir = stage_dir.parent
        payload = {
            "cards": [
                {"title": "Untitled paper one"},
                {"title": "Untitled paper two"},
            ]
        }
        llm = _FakeLLMClient(content=json.dumps(payload))
        _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)
        written = {p.name for p in (stage_dir / "cards").glob("*.md")}
        assert written == {"card-1.md", "card-2.md"}

    def test_duplicate_cite_keys_get_disambiguated(self, setup: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_knowledge_extract,
        )
        cfg, adapters, stage_dir, _ = setup
        run_dir = stage_dir.parent
        # Same cite_key on two cards — the second must not clobber the first.
        payload = {
            "cards": [
                {"cite_key": "biber2021extending", "title": "Part 1"},
                {"cite_key": "biber2021extending", "title": "Part 2"},
                {"cite_key": "biber2021extending", "title": "Part 3"},
            ]
        }
        llm = _FakeLLMClient(content=json.dumps(payload))
        _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)
        written = sorted(p.name for p in (stage_dir / "cards").glob("*.md"))
        assert written == [
            "biber2021extending.md",
            "biber2021extending_02.md",
            "biber2021extending_03.md",
        ]

    def test_stale_cards_from_prior_run_are_cleared(self, setup: Any) -> None:
        from researchclaw.pipeline.stage_impls._literature import (
            _execute_knowledge_extract,
        )
        cfg, adapters, stage_dir, _ = setup
        run_dir = stage_dir.parent
        # Simulate stale cards from a prior run.
        old = stage_dir / "cards"
        old.mkdir()
        (old / "1.md").write_text("stale template", encoding="utf-8")
        (old / "card-3.md").write_text("stale template", encoding="utf-8")
        (old / "talmy1988force_01.md").write_text("stale", encoding="utf-8")
        # New run writes one card.
        payload = {"cards": [{"cite_key": "biber2021extending", "title": "x"}]}
        llm = _FakeLLMClient(content=json.dumps(payload))
        _execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)
        written = {p.name for p in (stage_dir / "cards").glob("*.md")}
        assert written == {"biber2021extending.md"}, (
            f"Stale cards survived the new run: {written - {'biber2021extending.md'}}"
        )


class TestKnowledgeExtractSourceCache:
    """Stage 6 fetches+caches each shortlisted source's full text (via
    SourceCache) and records the on-disk path on the card, instead of
    relying only on the LLM-extracted abstract summary."""

    @pytest.fixture()
    def setup(self, tmp_path: Any) -> tuple[Any, ...]:
        from researchclaw.adapters import AdapterBundle
        cfg = _with_fetch_mode(_make_minimal_config(tmp_path), "always")
        adapters = AdapterBundle()
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        s5 = run_dir / "stage-05"
        s5.mkdir()
        (s5 / "shortlist.jsonl").write_text(
            json.dumps({
                "cite_key": "egbert2020fiction",
                "title": "Fiction",
                "url": "https://example.com/fiction.pdf",
                "doi": "10.1234/fiction",
            }) + "\n",
            encoding="utf-8",
        )
        stage_dir = run_dir / "stage-06"
        stage_dir.mkdir()
        return cfg, adapters, stage_dir, run_dir

    def test_source_path_recorded_on_successful_fetch(self, setup: Any) -> None:
        from researchclaw.pipeline.stage_impls import _literature
        from researchclaw.web.source_cache import CachedSource

        cfg, adapters, stage_dir, run_dir = setup
        payload = {"cards": [{"cite_key": "egbert2020fiction", "title": "Fiction"}]}
        llm = _FakeLLMClient(content=json.dumps(payload))

        fake_path = run_dir.parent / "sources" / "url_x" / "fulltext.txt"
        fake_path.parent.mkdir(parents=True)
        fake_path.write_text("full source text", encoding="utf-8")

        with patch.object(
            _literature.SourceCache,
            "get_or_fetch",
            return_value=CachedSource(
                key="url_x", url="https://example.com/fiction.pdf",
                success=True, fulltext_path=fake_path,
            ),
        ) as mock_fetch:
            _literature._execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)

        mock_fetch.assert_called_once()
        _, kwargs = mock_fetch.call_args
        assert kwargs.get("doi") == "10.1234/fiction"

        card_text = (stage_dir / "cards" / "egbert2020fiction.md").read_text(encoding="utf-8")
        assert "sources/url_x/fulltext.txt" in card_text

    def test_no_url_skips_fetch(self, tmp_path: Any) -> None:
        from researchclaw.adapters import AdapterBundle
        from researchclaw.pipeline.stage_impls import _literature

        cfg = _with_fetch_mode(_make_minimal_config(tmp_path), "always")
        adapters = AdapterBundle()
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        s5 = run_dir / "stage-05"
        s5.mkdir()
        (s5 / "shortlist.jsonl").write_text(
            json.dumps({"cite_key": "nourl2020paper", "title": "No URL"}) + "\n",
            encoding="utf-8",
        )
        stage_dir = run_dir / "stage-06"
        stage_dir.mkdir()
        payload = {"cards": [{"cite_key": "nourl2020paper", "title": "No URL"}]}
        llm = _FakeLLMClient(content=json.dumps(payload))

        with patch.object(_literature.SourceCache, "get_or_fetch") as mock_fetch:
            _literature._execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)

        mock_fetch.assert_not_called()

    def test_fetch_exception_does_not_break_stage(self, setup: Any) -> None:
        from researchclaw.pipeline.stage_impls import _literature

        cfg, adapters, stage_dir, run_dir = setup
        payload = {"cards": [{"cite_key": "egbert2020fiction", "title": "Fiction"}]}
        llm = _FakeLLMClient(content=json.dumps(payload))

        with patch.object(_literature.SourceCache, "get_or_fetch", side_effect=RuntimeError("boom")):
            result = _literature._execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)

        assert result.status.name == "DONE"
        written = {p.name for p in (stage_dir / "cards").glob("*.md")}
        assert written == {"egbert2020fiction.md"}

    def _run(self, setup: Any, mode: str, **patch_kwargs: Any) -> Any:
        from researchclaw.pipeline.stage_impls import _literature

        cfg, adapters, stage_dir, run_dir = setup
        cfg = _with_fetch_mode(cfg, mode)
        payload = {"cards": [{"cite_key": "egbert2020fiction", "title": "Fiction"}]}
        llm = _FakeLLMClient(content=json.dumps(payload))
        with patch.object(_literature.SourceCache, "get_or_fetch", **patch_kwargs) as mock_fetch:
            _literature._execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)
        return mock_fetch

    def test_auto_does_not_fetch_for_computational_papers(self, setup: Any) -> None:
        mock_fetch = self._run(setup, "auto")
        mock_fetch.assert_not_called()

    def test_never_does_not_fetch(self, setup: Any) -> None:
        mock_fetch = self._run(setup, "never")
        mock_fetch.assert_not_called()

    def test_auto_fetches_for_historic_papers(self, setup: Any) -> None:
        from unittest.mock import patch as _patch

        with _patch(
            "researchclaw.pipeline._domain.resolve_evidence_method",
            return_value="historic",
        ):
            mock_fetch = self._run(setup, "auto")
        mock_fetch.assert_called_once()

    def test_unfinished_fetch_is_abandoned_after_budget(self, setup: Any) -> None:
        import time

        from researchclaw.pipeline.stage_impls import _literature

        cfg, adapters, stage_dir, run_dir = setup
        cfg = _with_fetch_mode(cfg, "always")
        import dataclasses
        cfg = dataclasses.replace(
            cfg,
            literature_filters=dataclasses.replace(
                cfg.literature_filters, fetch_full_text_budget_sec=1
            ),
        )
        llm = _FakeLLMClient(content=json.dumps(
            {"cards": [{"cite_key": "egbert2020fiction", "title": "Fiction"}]}
        ))

        def _slow(*_a: Any, **_k: Any) -> Any:
            time.sleep(3)

        t0 = time.monotonic()
        with patch.object(_literature.SourceCache, "get_or_fetch", side_effect=_slow):
            result = _literature._execute_knowledge_extract(stage_dir, run_dir, cfg, adapters, llm=llm)
        assert time.monotonic() - t0 < 2.5  # did not wait for the slow fetch
        assert result.status.name == "DONE"
        assert (stage_dir / "cards" / "egbert2020fiction.md").is_file()


class TestSeedBibliographicCards:
    """A seed_preserved shortlist row the LLM skips still gets a card,
    built in code, instead of silently vanishing from the knowledge base."""

    def _run(self, tmp_path: Any, llm_cards: list[dict[str, Any]]) -> Any:
        from researchclaw.adapters import AdapterBundle
        from researchclaw.pipeline.stage_impls import _literature

        cfg = _make_minimal_config(tmp_path)
        run_dir = tmp_path / "run"
        s5 = run_dir / "stage-05"
        s5.mkdir(parents=True)
        (s5 / "shortlist.jsonl").write_text(
            json.dumps({
                "cite_key": "kant1781", "title": "Critique of Pure Reason",
                "authors": "Kant", "year": 1781, "venue": "Hartknoch",
                "source": "seed_preserved", "relevance_note": "grounds the thesis",
            }) + "\n",
            encoding="utf-8",
        )
        stage_dir = run_dir / "stage-06"
        stage_dir.mkdir()
        llm = _FakeLLMClient(json.dumps({"cards": llm_cards}))
        _literature._execute_knowledge_extract(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)
        return stage_dir

    def test_skipped_seed_gets_bibliographic_card(self, tmp_path: Any) -> None:
        stage_dir = self._run(tmp_path, [{"cite_key": "other2020", "title": "Other"}])
        text = (stage_dir / "cards" / "kant1781.md").read_text(encoding="utf-8")
        assert "Not applicable" in text
        assert "grounds the thesis" in text
        assert "Kant (1781). Critique of Pure Reason. Hartknoch" in text

    def test_llm_card_for_seed_is_not_duplicated(self, tmp_path: Any) -> None:
        stage_dir = self._run(
            tmp_path, [{"cite_key": "kant1781", "title": "Critique", "problem": "real extraction"}]
        )
        assert sorted(p.name for p in (stage_dir / "cards").glob("*.md")) == ["kant1781.md"]
        assert "real extraction" in (stage_dir / "cards" / "kant1781.md").read_text(encoding="utf-8")


class TestFetchFullTextIntoCards:
    def _run(self, tmp_path, fetch, *, budget_sec=5):
        from unittest.mock import patch

        from researchclaw.pipeline.stage_impls._literature import _fetch_full_text_into_cards
        from researchclaw.web.source_cache import SourceCache

        cards = [{"cite_key": "a"}, {"cite_key": "b"}, {"cite_key": "nourl"}]
        sources = {"a": {"url": "https://x/a"}, "b": {"url": "https://x/b"}, "nourl": {}}
        with patch.object(SourceCache, "get_or_fetch", fetch):
            _fetch_full_text_into_cards(
                cards, sources, artifacts_dir=tmp_path, run_id="r", budget_sec=budget_sec,
            )
        return {c["cite_key"]: c.get("source_path") for c in cards}

    @staticmethod
    def _ok(tmp_path, name):
        from researchclaw.web.source_cache import CachedSource

        path = tmp_path / "sources" / name / "fulltext.txt"
        return CachedSource(key=name, url="u", success=True, fulltext_path=path)

    def test_records_relative_source_path_and_survives_failures(self, tmp_path):
        def fetch(self_, url, **kw):
            if url.endswith("/b"):
                raise RuntimeError("boom")
            return self._ok(tmp_path, "a")

        paths = self._run(tmp_path, fetch)
        assert paths == {"a": "sources/a/fulltext.txt", "b": None, "nourl": None}

    def test_budget_expiry_returns_without_waiting_for_slow_fetches(self, tmp_path):
        import threading
        import time

        release = threading.Event()

        def fetch(self_, url, **kw):
            if url.endswith("/b"):
                release.wait(30)
            return self._ok(tmp_path, "a")

        t0 = time.monotonic()
        paths = self._run(tmp_path, fetch, budget_sec=1)
        release.set()
        assert time.monotonic() - t0 < 10
        assert paths["a"] == "sources/a/fulltext.txt" and paths["b"] is None
