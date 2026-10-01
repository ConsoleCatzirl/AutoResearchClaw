"""Per-config seed files for researchclaw.data."""

from __future__ import annotations

from pathlib import Path

from researchclaw.data import load_all_seed_papers, load_seminal_papers

_SEEDS = """
seeds:
  - section: "ignored header"
  - id: kant1781
    title: "Critique of Pure Reason"
    keywords: ["transcendental"]
  - key: frege1892
    title: "On Sense and Reference"
    keywords: ["reference"]
"""


def _seed_file(tmp_path: Path) -> Path:
    p = tmp_path / "seeds.yaml"
    p.write_text(_SEEDS, encoding="utf-8")
    return p


def test_load_all_seed_papers_skips_headers_and_normalises_keys(tmp_path: Path) -> None:
    rows = load_all_seed_papers(_seed_file(tmp_path))
    assert [r["cite_key"] for r in rows] == ["kant1781", "frege1892"]


def test_load_all_seed_papers_missing_file_returns_empty(tmp_path: Path) -> None:
    assert load_all_seed_papers(tmp_path / "nope.yaml") == []


def test_seed_path_replaces_global_default(tmp_path: Path) -> None:
    rows = load_seminal_papers(
        "a study of transcendental arguments", seed_path=_seed_file(tmp_path)
    )
    assert [r["cite_key"] for r in rows] == ["kant1781"]


def test_missing_seed_path_returns_nothing_not_the_global_default(tmp_path: Path) -> None:
    """A mistyped seed_file must not silently bring the ML defaults back."""
    assert load_seminal_papers("transformer attention")  # the default has matches
    assert load_seminal_papers("transformer attention", seed_path=tmp_path / "x.yaml") == []


def test_edited_seed_file_is_reloaded(tmp_path: Path) -> None:
    import os

    path = _seed_file(tmp_path)
    first = load_all_seed_papers(path)
    st = path.stat()
    path.write_text(
        "papers:\n  - {title: New Work, authors: X, year: 2000, cite_key: new2000, keywords: [zzz]}\n",
        encoding="utf-8",
    )
    # Guarantee a different mtime even on coarse-grained filesystems.
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    second = load_all_seed_papers(path)
    assert [r["cite_key"] for r in second] == ["new2000"]
    assert first != second


def test_mutating_returned_rows_does_not_poison_the_cache(tmp_path: Path) -> None:
    path = _seed_file(tmp_path)
    rows = load_all_seed_papers(path)
    rows[0]["cite_key"] = "mutated"
    assert load_all_seed_papers(path)[0]["cite_key"] != "mutated"
