"""Literature seeding from research-web neighbors (papers that grounds/enables this one)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from researchclaw.adapters import AdapterBundle
from researchclaw.config import LiteratureFiltersConfig, RCConfig
from researchclaw.pipeline.stage_impls._literature import (
    _attempt_literature_widen,
    _execute_literature_collect,
    _load_rweb_neighbor_sources,
    _bibtex_field,
    _split_bibtex_entries,
)

_RWEB = (
    'paper Upstream {\n    title: "Upstream Paper"\n    status: in-progress\n}\n'
    'paper Downstream {\n    title: "Downstream Paper"\n    status: in-progress\n}\n'
    'Upstream grounds Downstream [claim: "test"]\n'
)


def _config(tmp_path: Path, *, rweb: bool = True, seeding: bool = True) -> RCConfig:
    data: dict[str, Any] = {
        "project": {"name": "rc-test", "mode": "docs-first"},
        "research": {"topic": "downstream topic", "domains": [],
                     "daily_paper_count": 2, "quality_threshold": 8.2},
        "runtime": {"timezone": "UTC"},
        "notifications": {"channel": "local"},
        "knowledge_base": {"backend": "markdown", "root": str(tmp_path / "kb")},
        "openclaw_bridge": {"use_memory": True, "use_message": True},
        "llm": {"provider": "openai-compatible", "base_url": "http://localhost:1234/v1",
                "api_key_env": "RC_TEST_KEY", "api_key": "inline-test-key",
                "primary_model": "fake-model", "fallback_models": []},
        "security": {"hitl_required_stages": [5, 9, 20]},
        "experiment": {"mode": "sandbox"},
    }
    if rweb:
        rweb_path = tmp_path / "web.rweb"
        rweb_path.write_text(_RWEB, encoding="utf-8")
        data["research_web"] = {"rweb_file": str(rweb_path), "paper_id": "Downstream"}
    cfg = RCConfig.from_dict(data, project_root=tmp_path, check_paths=False)
    return dataclasses.replace(
        cfg,
        web_search=dataclasses.replace(cfg.web_search, enabled=False),
        literature_filters=LiteratureFiltersConfig(enable_cross_paper_seeding=seeding),
    )


def _upstream(tmp_path: Path) -> Path:
    d = tmp_path / "artifacts" / "Upstream"
    d.mkdir(parents=True)
    return d


def _downstream(tmp_path: Path) -> Path:
    d = tmp_path / "artifacts" / "Downstream"
    d.mkdir(parents=True)
    return d


class TestSplitBibtexEntries:
    def test_maps_cite_key_to_entry(self) -> None:
        bib = "@article{a2020,\n  title={A},\n}\n\n@book{b2021,\n  title={B},\n}\n"
        entries = _split_bibtex_entries(bib)
        assert set(entries) == {"a2020", "b2021"}
        assert "title={B}" in entries["b2021"]


class TestBibtexField:
    def test_keeps_nested_braces(self) -> None:
        entry = "@article{k,\n  title={{DNA} repair in {E. coli}},\n  year={2019},\n}"
        assert _bibtex_field(entry, "title") == "{DNA} repair in {E. coli}"

    def test_quoted_field(self) -> None:
        assert _bibtex_field('@article{k,\n  title = "Quoted Title",\n}', "title") == "Quoted Title"

    def test_field_name_inside_another_field_is_ignored(self) -> None:
        entry = "@article{k,\n  abstract={we set title = {fake} here},\n  title={Real},\n}"
        assert _bibtex_field(entry, "title") == "Real"

    def test_missing_field_is_empty(self) -> None:
        assert _bibtex_field("@article{k,\n  year={2019},\n}", "title") == ""


class TestLoadNeighborSources:
    def test_group_neighbor_expands_to_member_papers(self, tmp_path: Path) -> None:
        rweb = (
            'paper One {}\npaper Two {}\npaper Downstream {}\n'
            'group Foundations { One, Two }\n'
            'Foundations grounds Downstream\n'
        )
        cfg = _config(tmp_path)
        (tmp_path / "web.rweb").write_text(rweb, encoding="utf-8")
        for pid, title in (("One", "From One"), ("Two", "From Two")):
            d = tmp_path / "artifacts" / pid / "stage-05"
            d.mkdir(parents=True)
            (d / "shortlist.jsonl").write_text(
                json.dumps({"title": title, "cite_key": title[-3:].lower()}) + "\n",
                encoding="utf-8",
            )
        cands, _ = _load_rweb_neighbor_sources(cfg, _downstream(tmp_path))
        assert {(c["title"], c["source_paper"]) for c in cands} == {
            ("From One", "One"), ("From Two", "Two"),
        }

    def test_shortlist_rows_are_tagged_with_source_paper(self, tmp_path: Path) -> None:
        up = _upstream(tmp_path)
        (up / "stage-05").mkdir()
        (up / "stage-05" / "shortlist.jsonl").write_text(
            json.dumps({"title": "Neighbor Paper", "cite_key": "n2020"}) + "\n",
            encoding="utf-8",
        )
        cands, _ = _load_rweb_neighbor_sources(_config(tmp_path), _downstream(tmp_path))
        assert [(c["title"], c["source"], c["source_paper"]) for c in cands] == [
            ("Neighbor Paper", "rweb_neighbor", "Upstream")
        ]

    def test_falls_back_to_references_bib_before_stage5(self, tmp_path: Path) -> None:
        up = _upstream(tmp_path)
        (up / "stage-04").mkdir()
        (up / "stage-04" / "references.bib").write_text(
            "@article{k2019,\n  title={Bib Only Paper},\n  year={2019},\n}\n",
            encoding="utf-8",
        )
        cands, _ = _load_rweb_neighbor_sources(_config(tmp_path), _downstream(tmp_path))
        assert [c["title"] for c in cands] == ["Bib Only Paper"]
        assert cands[0]["cite_key"] == "k2019"

    def test_neighbor_queries_are_deduplicated(self, tmp_path: Path) -> None:
        up = _upstream(tmp_path)
        (up / "stage-03").mkdir()
        (up / "stage-03" / "queries.json").write_text(
            json.dumps({"queries": ["alpha", "Alpha", " beta "]}), encoding="utf-8"
        )
        _, queries = _load_rweb_neighbor_sources(_config(tmp_path), _downstream(tmp_path))
        assert queries == ["alpha", "beta"]

    def test_broken_rweb_warns_instead_of_failing_silently(
        self, tmp_path: Path, caplog
    ) -> None:
        cfg = _config(tmp_path)
        (tmp_path / "web.rweb").write_text("paper {{{", encoding="utf-8")
        with caplog.at_level("WARNING"):
            assert _load_rweb_neighbor_sources(cfg, _downstream(tmp_path)) == ([], [])
        assert "seeding disabled" in caplog.text

    def test_unknown_paper_id_warns(self, tmp_path: Path, caplog) -> None:
        cfg = _config(tmp_path)
        cfg = dataclasses.replace(
            cfg, research_web=dataclasses.replace(cfg.research_web, paper_id="Nope")
        )
        with caplog.at_level("WARNING"):
            assert _load_rweb_neighbor_sources(cfg, _downstream(tmp_path)) == ([], [])
        assert "not a paper" in caplog.text

    def test_noop_when_rweb_file_missing(self, tmp_path: Path) -> None:
        cfg = _config(tmp_path)
        cfg = dataclasses.replace(
            cfg,
            research_web=dataclasses.replace(
                cfg.research_web, rweb_file=str(tmp_path / "missing.rweb")
            ),
        )
        assert _load_rweb_neighbor_sources(cfg, _downstream(tmp_path)) == ([], [])

    def test_noop_when_research_web_unconfigured(self, tmp_path: Path) -> None:
        cfg = _config(tmp_path, rweb=False)
        assert _load_rweb_neighbor_sources(cfg, _downstream(tmp_path)) == ([], [])

    def test_noop_when_neighbor_has_not_run(self, tmp_path: Path) -> None:
        assert _load_rweb_neighbor_sources(
            _config(tmp_path), _downstream(tmp_path)
        ) == ([], [])


def _seeded_shortlist(tmp_path: Path) -> None:
    up = _upstream(tmp_path)
    (up / "stage-05").mkdir()
    (up / "stage-05" / "shortlist.jsonl").write_text(
        json.dumps({"title": "Neighbor Cited Paper", "cite_key": "neighbor2020"}) + "\n",
        encoding="utf-8",
    )


def _collect(tmp_path: Path, cfg: RCConfig) -> list[dict[str, Any]]:
    run_dir = _downstream(tmp_path)
    stage_dir = run_dir / "stage-04"
    stage_dir.mkdir()
    with patch(
        "researchclaw.literature.search.search_papers_multi_query", return_value=[]
    ), patch(
        "researchclaw.pipeline.stage_impls._literature.search_primary_sources",
        return_value=[],
    ):
        _execute_literature_collect(stage_dir, run_dir, cfg, AdapterBundle(), llm=None)
    # A total failure writes no candidates.jsonl (the stage fails instead).
    cand = stage_dir / "candidates.jsonl"
    text = cand.read_text(encoding="utf-8") if cand.exists() else ""
    return [json.loads(line) for line in text.splitlines() if line.strip()]


class TestStage4Seeding:
    def test_injects_neighbor_candidates(self, tmp_path: Path) -> None:
        _seeded_shortlist(tmp_path)
        rows = _collect(tmp_path, _config(tmp_path))
        neighbor = [r for r in rows if r.get("source") == "rweb_neighbor"]
        assert [r["title"] for r in neighbor] == ["Neighbor Cited Paper"]
        assert neighbor[0]["source_paper"] == "Upstream"

    def test_flag_off_disables_seeding(self, tmp_path: Path) -> None:
        _seeded_shortlist(tmp_path)
        rows = _collect(tmp_path, _config(tmp_path, seeding=False))
        assert not any(r.get("source") == "rweb_neighbor" for r in rows)


class TestWidenSeeding:
    def test_neighbor_queries_extend_the_widen_pass(self, tmp_path: Path) -> None:
        up = _upstream(tmp_path)
        (up / "stage-03").mkdir()
        (up / "stage-03" / "queries.json").write_text(
            json.dumps({"queries": ["neighbor query"]}), encoding="utf-8"
        )
        cfg = _config(tmp_path)
        run_dir = _downstream(tmp_path)

        class _NoLLM:
            def chat(self, *a: Any, **k: Any) -> Any:
                raise AssertionError("no new candidates, so no screen call expected")

        with patch(
            "researchclaw.literature.search.search_papers_multi_query", return_value=[]
        ) as search:
            accepted, meta = _attempt_literature_widen(
                run_dir, cfg, _NoLLM(), None,  # type: ignore[arg-type]
                original_queries=["orig"], year_min=0, existing_titles=set(),
                target=30, current_count=3,
            )
        assert accepted == []
        assert "neighbor query" in meta["extra_queries"]
        assert "neighbor query" in search.call_args.args[0]
