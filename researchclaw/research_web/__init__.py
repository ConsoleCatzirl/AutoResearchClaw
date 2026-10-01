"""
research_web — grammar, parser, and property-graph model for the
research paper dependency DSL (.rweb files).

Quick start:

    from researchclaw.research_web import load, validate

    web = load("research_web.rweb")
    errors = validate(web)
    if errors:
        for e in errors:
            print(f"ERROR: {e}")

    # what must be done before the Findings paper?
    print(web.blocking("Findings"))

    # all edges that validate a given paper
    print(web.edges_to("Theory", edge_type="validates"))
"""

from .lexer import LexError, tokenize
from .model import Edge, EdgeType, Group, GroupCycleError, Paper, ResearchWeb
from .parser import ParseError, Parser
from .validator import ValidationError, validate

__all__ = [
    # model
    "Paper",
    "Group",
    "GroupCycleError",
    "Edge",
    "EdgeType",
    "ResearchWeb",
    # lexer
    "tokenize",
    "LexError",
    # parser
    "Parser",
    "ParseError",
    # validator
    "validate",
    "ValidationError",
    # convenience
    "loads",
    "load",
]


def loads(text: str) -> ResearchWeb:
    """Parse a .rweb string and return a ResearchWeb."""
    tokens = tokenize(text)
    return Parser(tokens).parse()


def load(path: str) -> ResearchWeb:
    """Parse a .rweb file and return a ResearchWeb."""
    with open(path, encoding="utf-8") as fh:
        return loads(fh.read())
