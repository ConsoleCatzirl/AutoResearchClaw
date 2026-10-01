"""research_web context in Stage 2 (PROBLEM_DECOMPOSE)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from researchclaw.adapters import AdapterBundle
from researchclaw.config import ResearchWebConfig
from researchclaw.pipeline.stage_impls._topic import (
    _execute_problem_decompose,
    _load_rweb_paper_context,
    _rweb_context_block,
)
from tests.test_rc_executor import FakeLLMClient, rc_config  # noqa: F401

_RWEB = """
paper A { title: "Paper A" kind: theory note: "root" }
paper B { title: "Paper B" kind: method }
A grounds B
"""


def _web(tmp_path: Path) -> Path:
    p = tmp_path / "web.rweb"
    p.write_text(_RWEB, encoding="utf-8")
    return p


def test_load_context_returns_paper_attrs(tmp_path: Path) -> None:
    attrs = _load_rweb_paper_context(str(_web(tmp_path)), "A")
    assert attrs["title"] == "Paper A"
    assert attrs["note"] == "root"


def test_load_context_empty_for_missing_file_or_paper(tmp_path: Path) -> None:
    assert _load_rweb_paper_context(str(tmp_path / "nope.rweb"), "A") == {}
    assert _load_rweb_paper_context(str(_web(tmp_path)), "Z") == {}


def test_load_context_empty_for_unparseable_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.rweb"
    bad.write_text("paper {", encoding="utf-8")
    assert _load_rweb_paper_context(str(bad), "A") == {}


def test_context_block_lists_all_attrs() -> None:
    block = _rweb_context_block("A", {"title": "Paper A", "kind": "theory", "x": ""})
    assert block.startswith("## Research Web Context — A")
    assert "- **title**: Paper A" in block and "- **kind**: theory" in block
    assert "**x**" not in block
    assert _rweb_context_block("A", {}) == ""


def _cfg(rc_config, tmp_path: Path, **kw):  # noqa: ANN001, ANN202
    return dataclasses.replace(
        rc_config,
        research_web=ResearchWebConfig(
            rweb_file=str(_web(tmp_path)), paper_id="A", **kw
        ),
    )


def test_problem_decompose_prompt_includes_rweb_block(
    tmp_path: Path, rc_config  # noqa: ANN001
) -> None:
    run_dir = tmp_path / "run"
    stage_dir = run_dir / "stage-02"
    stage_dir.mkdir(parents=True)
    llm = FakeLLMClient("tree")
    _execute_problem_decompose(
        stage_dir, run_dir, _cfg(rc_config, tmp_path), AdapterBundle(), llm=llm
    )
    sent = llm.calls[0][0]["content"]
    assert "Research Web Context — A" in sent and "Paper A" in sent


def test_problem_decompose_fallback_includes_rweb_block(
    tmp_path: Path, rc_config  # noqa: ANN001
) -> None:
    run_dir = tmp_path / "run"
    stage_dir = run_dir / "stage-02"
    stage_dir.mkdir(parents=True)
    _execute_problem_decompose(
        stage_dir, run_dir, _cfg(rc_config, tmp_path), AdapterBundle(), llm=None
    )
    body = (stage_dir / "problem_tree.md").read_text(encoding="utf-8")
    assert "Research Web Context — A" in body


def test_problem_decompose_without_rweb_is_unchanged(
    tmp_path: Path, rc_config  # noqa: ANN001
) -> None:
    run_dir = tmp_path / "run"
    stage_dir = run_dir / "stage-02"
    stage_dir.mkdir(parents=True)
    llm = FakeLLMClient("tree")
    _execute_problem_decompose(stage_dir, run_dir, rc_config, AdapterBundle(), llm=llm)
    assert "Research Web Context" not in llm.calls[0][0]["content"]
