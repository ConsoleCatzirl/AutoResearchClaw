"""Tests for the research_web DSL grammar, parser, and validator."""

import pytest

from researchclaw.research_web import (
    LexError,
    ParseError,
    ValidationError,
    load,
    loads,
    validate,
)
from researchclaw.research_web.lexer import TT, tokenize
from researchclaw.research_web.model import Edge, Group, Paper, ResearchWeb


# ── Lexer ────────────────────────────────────────────────────────────────────


def test_tokenize_keywords():
    toks = tokenize("paper group grounds enables instantiates validates bounds synthesizes")
    types = [t.type for t in toks if t.type != TT.EOF]
    assert types == [
        TT.PAPER, TT.GROUP,
        TT.GROUNDS, TT.ENABLES, TT.INSTANTIATES,
        TT.VALIDATES, TT.BOUNDS, TT.SYNTHESIZES,
    ]


def test_tokenize_id_not_keyword():
    toks = tokenize("MyPaper paper-one P1")
    types = [t.type for t in toks if t.type != TT.EOF]
    assert all(t == TT.ID for t in types)


def test_tokenize_string():
    toks = tokenize('"hello world"')
    assert toks[0].type == TT.STRING
    assert toks[0].value == '"hello world"'


def test_tokenize_number_int():
    toks = tokenize("42")
    assert toks[0].type == TT.NUMBER


def test_tokenize_number_float():
    toks = tokenize("3.14")
    assert toks[0].type == TT.NUMBER


def test_tokenize_comment_skipped():
    toks = tokenize("P1 # this is a comment\nP2")
    values = [t.value for t in toks if t.type != TT.EOF]
    assert values == ["P1", "P2"]


def test_tokenize_line_numbers():
    toks = tokenize("P1\nP2\nP3")
    lines = [t.line for t in toks if t.type == TT.ID]
    assert lines == [1, 2, 3]


def test_tokenize_unexpected_char():
    with pytest.raises(LexError):
        tokenize("@invalid")


def test_tokenize_hyphenated_id():
    toks = tokenize("paper-one")
    assert toks[0].type == TT.ID
    assert toks[0].value == "paper-one"


# ── Parser: paper declarations ────────────────────────────────────────────────


def test_parse_paper_minimal():
    web = loads("paper P1 {}")
    assert "P1" in web.papers
    assert web.papers["P1"].attrs == {}


def test_parse_paper_with_attrs():
    web = loads("""
    paper P1 {
        title: "Theory Paper"
        status: in-progress
        count: 5
    }
    """)
    p = web.papers["P1"]
    assert p.attrs["title"] == "Theory Paper"
    assert p.attrs["status"] == "in-progress"
    assert p.attrs["count"] == 5


def test_parse_paper_bool_attr():
    web = loads("paper X { independent: true locked: false }")
    assert web.papers["X"].attrs["independent"] is True
    assert web.papers["X"].attrs["locked"] is False


def test_parse_paper_keyword_as_attr_key():
    # 'bounds' is a keyword but valid as an attribute key in context
    web = loads('paper X { bounds: "approximation fails when..." }')
    assert "bounds" in web.papers["X"].attrs


def test_parse_multiple_papers():
    web = loads("paper A {} paper B {} paper C {}")
    assert set(web.papers) == {"A", "B", "C"}


# ── Parser: group declarations ────────────────────────────────────────────────


def test_parse_group_basic():
    web = loads("paper A {} paper B {} group g { A B }")
    assert "g" in web.groups
    assert web.groups["g"].members == ["A", "B"]


def test_parse_group_with_commas():
    web = loads("paper A {} paper B {} paper C {} group g { A, B, C }")
    assert web.groups["g"].members == ["A", "B", "C"]


def test_parse_group_trailing_comma():
    web = loads("paper A {} paper B {} group g { A, B, }")
    assert web.groups["g"].members == ["A", "B"]


def test_parse_group_single_member():
    web = loads("paper A {} group g { A }")
    assert web.groups["g"].members == ["A"]


# ── Parser: edge declarations ─────────────────────────────────────────────────


def test_parse_edge_simple():
    web = loads("paper A {} paper B {} A grounds B")
    assert len(web.edges) == 1
    e = web.edges[0]
    assert e.sources == frozenset({"A"})
    assert e.edge_type == "grounds"
    assert e.targets == frozenset({"B"})


def test_parse_all_edge_types():
    src = """
    paper A {}
    paper B {}
    A grounds B
    A enables B
    A instantiates B
    A validates B
    A bounds B
    """
    web = loads(src)
    types = {e.edge_type for e in web.edges}
    assert types == {"grounds", "enables", "instantiates", "validates", "bounds"}


def test_parse_edge_with_semicolon():
    web = loads("paper A {} paper B {} A grounds B;")
    assert len(web.edges) == 1


def test_parse_edge_with_qualifier():
    web = loads("""
    paper A {}
    paper B {}
    A validates B [claim: "five predictions", independent: true]
    """)
    e = web.edges[0]
    assert e.qual["claim"] == "five predictions"
    assert e.qual["independent"] is True


def test_parse_edge_multi_qualifier():
    web = loads("""
    paper A {}
    paper B {}
    A validates B [claim: "X", method: corpus, independent: true]
    """)
    assert web.edges[0].qual == {"claim": "X", "method": "corpus", "independent": True}


def test_parse_synthesizes_set_sources():
    web = loads("""
    paper A {}
    paper B {}
    paper C {}
    {A, B} synthesizes C
    """)
    e = web.edges[0]
    assert e.sources == frozenset({"A", "B"})
    assert e.edge_type == "synthesizes"
    assert e.targets == frozenset({"C"})


def test_parse_synthesizes_group_source():
    web = loads("""
    paper A {}
    paper B {}
    paper C {}
    group src { A B }
    src synthesizes C
    """)
    e = web.edges[0]
    assert e.sources == frozenset({"src"})
    assert e.edge_type == "synthesizes"


def test_parse_inline_set_target():
    web = loads("""
    paper A {}
    paper B {}
    paper C {}
    A grounds {B, C}
    """)
    e = web.edges[0]
    assert e.targets == frozenset({"B", "C"})


# ── Parser: error cases ───────────────────────────────────────────────────────


def test_parse_error_unterminated_paper():
    with pytest.raises(ParseError):
        loads("paper A {")


def test_parse_error_bad_edge_type():
    with pytest.raises(ParseError):
        loads("paper A {} paper B {} A touches B")


def test_parse_error_empty_node_set():
    with pytest.raises(ParseError):
        loads("paper A {} {} grounds A")


def test_parse_error_unexpected_char():
    with pytest.raises(LexError):
        loads("paper A { title: @ }")


# ── Validator ────────────────────────────────────────────────────────────────


def test_validate_clean_web():
    web = loads("""
    paper A {}
    paper B {}
    paper C {}
    A grounds B
    B enables C
    {A, B} synthesizes C
    """)
    assert validate(web) == []


def test_validate_unknown_node_in_edge():
    web = loads("paper A {} A grounds Ghost")
    errs = validate(web)
    assert any("Ghost" in str(e) for e in errs)


def test_validate_unknown_group_member():
    web = loads("paper A {} group g { A Ghost }")
    errs = validate(web)
    assert any("Ghost" in str(e) for e in errs)


def test_validate_synthesizes_single_source():
    web = loads("paper A {} paper B {} A synthesizes B")
    errs = validate(web)
    assert any("synthesizes" in str(e) for e in errs)


def test_validate_self_edge():
    web = loads("paper A {} A grounds A")
    errs = validate(web)
    assert any("Self-edge" in str(e) for e in errs)


def test_validate_cycle_in_prerequisites():
    web = loads("""
    paper A {}
    paper B {}
    A grounds B
    B grounds A
    """)
    errs = validate(web)
    assert any("Cycle" in str(e) for e in errs)


def test_validate_no_cycle_validates():
    # validates edges should NOT be flagged as prerequisite cycles
    web = loads("""
    paper A {}
    paper B {}
    A validates B
    B validates A
    """)
    assert validate(web) == []


# ── Query methods ─────────────────────────────────────────────────────────────


def test_edges_from():
    web = loads("paper A {} paper B {} paper C {} A grounds B; A enables C")
    efrom = web.edges_from("A")
    assert len(efrom) == 2


def test_edges_from_typed():
    web = loads("paper A {} paper B {} paper C {} A grounds B; A enables C")
    assert len(web.edges_from("A", "grounds")) == 1
    assert len(web.edges_from("A", "enables")) == 1


def test_edges_to():
    web = loads("paper A {} paper B {} paper C {} A grounds C; B enables C")
    assert len(web.edges_to("C")) == 2


def test_predecessors():
    web = loads("paper A {} paper B {} paper C {} A grounds C; B grounds C")
    assert web.predecessors("C", "grounds") == {"A", "B"}


def test_successors():
    web = loads("paper A {} paper B {} paper C {} A grounds B; A grounds C")
    assert web.successors("A", "grounds") == {"B", "C"}


def test_blocking_transitive():
    web = loads("""
    paper A {}
    paper B {}
    paper C {}
    A grounds B
    B enables C
    """)
    assert web.blocking("C") == {"A", "B"}


def test_resolve_group():
    web = loads("""
    paper A {}
    paper B {}
    paper C {}
    group g1 { A B }
    group g2 { g1 C }
    """)
    assert web.resolve_group("g2") == frozenset({"A", "B", "C"})


def test_to_dict_roundtrip():
    web = loads("""
    paper A { title: "Paper A" }
    paper B {}
    group g { A B }
    A grounds B [claim: "X"]
    """)
    d = web.to_dict()
    assert "A" in d["papers"]
    assert d["papers"]["A"]["attrs"]["title"] == "Paper A"
    assert "g" in d["groups"]
    assert len(d["edges"]) == 1
    assert d["edges"][0]["edge_type"] == "grounds"


# ── Integration: parse the shipped example research web ───────────────────────


def test_load_example_research_web():
    import pathlib

    rweb_path = (
        pathlib.Path(__file__).parent.parent
        / "docs" / "examples" / "research_web.example.rweb"
    )
    web = load(str(rweb_path))
    errors = validate(web)
    assert errors == [], "\n".join(str(e) for e in errors)
    assert set(web.papers) == {"Theory", "Method", "Findings"}
    assert web.resolve_group("Empirical") == frozenset({"Method", "Findings"})
    assert web.blocking("Findings") == {"Theory", "Method"}
    (validates,) = web.edges_of_type("validates")
    assert validates.qual == {"strength": "strong"}


# ── Groups: expansion, cycles, duplicates, identifiers ────────────────────────

import pytest  # noqa: E402

from researchclaw.research_web import GroupCycleError, ParseError  # noqa: E402


def test_edge_into_group_counts_for_its_members():
    web = loads("""
    paper A {} paper B {} paper C {}
    group g { B C }
    A grounds g
    """)
    assert web.predecessors("B", "grounds") == {"A"}
    assert web.predecessors("C", "grounds") == {"A"}
    assert web.successors("A", "grounds") == {"g"}


def test_edge_out_of_group_counts_for_its_members():
    web = loads("""
    paper A {} paper B {} paper C {}
    group g { A B }
    g enables C
    """)
    assert web.predecessors("C", "enables") == {"g"}
    assert web.successors("A", "enables") == {"C"}


def test_blocking_expands_groups_to_papers():
    web = loads("""
    paper A {} paper B {} paper C {} paper D {}
    group g { A B }
    g grounds C
    C enables D
    """)
    assert web.blocking("D") == {"A", "B", "C"}


def test_expand_keeps_unknown_ids():
    web = loads("paper A {} group g { A }")
    assert web.expand({"g", "Ghost"}) == {"A", "Ghost"}


def test_cycle_through_a_group_is_detected():
    web = loads("""
    paper A {} paper B {}
    group g { A }
    B enables g
    A enables B
    """)
    assert any("Cycle" in str(e) for e in validate(web))


def test_self_edge_through_a_group_is_detected():
    web = loads("""
    paper A {} paper B {}
    group g { A B }
    A grounds g
    """)
    assert any("Self-edge" in str(e) for e in validate(web))


def test_cyclic_groups_are_reported_not_recursed_forever():
    web = loads("""
    paper A {}
    group g1 { g2 }
    group g2 { g1 A }
    g1 grounds A
    """)
    errors = validate(web)
    assert any("contains itself" in str(e) for e in errors)
    with pytest.raises(GroupCycleError):
        web.resolve_group("g1")


def test_duplicate_paper_id_is_a_parse_error():
    with pytest.raises(ParseError, match="Duplicate node id 'A'"):
        loads("paper A { title: \"one\" } paper A { title: \"two\" }")


def test_group_reusing_a_paper_id_is_a_parse_error():
    with pytest.raises(ParseError, match="Duplicate node id 'A'"):
        loads("paper A {} group A { A }")


def test_identifier_may_start_with_a_digit():
    toks = tokenize("2nd-paper 42 3.14")
    assert [(t.type, t.value) for t in toks if t.type != TT.EOF] == [
        (TT.ID, "2nd-paper"), (TT.NUMBER, "42"), (TT.NUMBER, "3.14"),
    ]
    assert "2nd-paper" in loads("paper 2nd-paper {}").papers
