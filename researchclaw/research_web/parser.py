from __future__ import annotations

from typing import Any

from .lexer import EDGE_KEYWORDS, STRUCTURAL, TT, Token
from .model import Edge, Group, Paper, ResearchWeb


class ParseError(Exception):
    def __init__(self, msg: str, token: Token) -> None:
        super().__init__(
            f"{msg} at {token.line}:{token.col} "
            f"(got {token.type.name} {token.value!r})"
        )
        self.token = token


class Parser:
    """
    Recursive-descent parser for the research-web DSL.

    Grammar (EBNF):

        web         ::= statement* EOF

        statement   ::= paper-decl
                      | group-decl
                      | edge-decl

        paper-decl  ::= 'paper' ID '{' attr* '}'
        group-decl  ::= 'group' ID '{' ID (',' ID)* ','? '}'

        edge-decl   ::= node-expr edge-type node-expr qual? ';'?
        node-expr   ::= ID | '{' ID (',' ID)* '}'
        edge-type   ::= 'grounds' | 'enables' | 'instantiates'
                      | 'validates' | 'bounds' | 'synthesizes'
        qual        ::= '[' attr (',' attr)* ']'

        attr        ::= token ':' value
        value       ::= STRING | NUMBER | 'true' | 'false' | token

        ID          ::= [A-Za-z0-9][A-Za-z0-9_-]*   (not a bare NUMBER)
        STRING      ::= '"' [^"\\n]* '"'
        NUMBER      ::= [0-9]+ ('.' [0-9]+)?
    """

    def __init__(self, tokens: list[Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    # ── Token navigation ─────────────────────────────────────────────

    def _peek(self) -> Token:
        return self._tokens[self._pos]

    def _advance(self) -> Token:
        tok = self._tokens[self._pos]
        if tok.type != TT.EOF:
            self._pos += 1
        return tok

    def _expect(self, tt: TT) -> Token:
        tok = self._peek()
        if tok.type != tt:
            raise ParseError(f"Expected {tt.name}", tok)
        return self._advance()

    def _match(self, tt: TT) -> bool:
        if self._peek().type == tt:
            self._advance()
            return True
        return False

    # ── Top level ────────────────────────────────────────────────────

    def parse(self) -> ResearchWeb:
        web = ResearchWeb()
        while self._peek().type != TT.EOF:
            self._parse_statement(web)
        return web

    def _parse_statement(self, web: ResearchWeb) -> None:
        tok = self._peek()
        if tok.type == TT.PAPER:
            self._add_unique(web.add_paper, self._parse_paper_decl())
        elif tok.type == TT.GROUP:
            self._add_unique(web.add_group, self._parse_group_decl())
        elif tok.type in {TT.RBRACE, TT.RBRACKET, TT.COMMA, TT.SEMICOLON, TT.COLON, TT.EOF}:
            raise ParseError("Expected statement (paper, group, or edge)", tok)
        else:
            # Edge declarations start with an ID or '{' node set
            web.add_edge(self._parse_edge_decl())

    def _add_unique(self, add: Any, decl: Any) -> None:
        """Register a declaration, reporting a repeated id as a parse error
        instead of silently replacing the earlier declaration."""
        try:
            add(decl)
        except ValueError as exc:
            raise ParseError(str(exc), self._tokens[self._pos - 1]) from exc

    # ── Declarations ─────────────────────────────────────────────────

    def _parse_paper_decl(self) -> Paper:
        self._expect(TT.PAPER)
        id_tok = self._expect(TT.ID)
        self._expect(TT.LBRACE)
        attrs: dict[str, Any] = {}
        while self._peek().type != TT.RBRACE:
            if self._peek().type == TT.EOF:
                raise ParseError("Unterminated paper declaration", self._peek())
            k, v = self._parse_attr()
            attrs[k] = v
        self._expect(TT.RBRACE)
        return Paper(id=id_tok.value, attrs=attrs)

    def _parse_group_decl(self) -> Group:
        self._expect(TT.GROUP)
        id_tok = self._expect(TT.ID)
        self._expect(TT.LBRACE)
        members: list[str] = []
        while self._peek().type != TT.RBRACE:
            if self._peek().type == TT.EOF:
                raise ParseError("Unterminated group declaration", self._peek())
            members.append(self._expect(TT.ID).value)
            self._match(TT.COMMA)  # optional trailing comma
        self._expect(TT.RBRACE)
        return Group(id=id_tok.value, members=members)

    # ── Edges ────────────────────────────────────────────────────────

    def _parse_edge_decl(self) -> Edge:
        sources = self._parse_node_expr()
        edge_tok = self._peek()
        if edge_tok.type not in EDGE_KEYWORDS:
            raise ParseError("Expected edge-type keyword", edge_tok)
        edge_type = self._advance().value
        targets = self._parse_node_expr()
        qual: dict[str, Any] = {}
        if self._peek().type == TT.LBRACKET:
            qual = self._parse_qual()
        self._match(TT.SEMICOLON)
        return Edge(
            sources=frozenset(sources),
            edge_type=edge_type,
            targets=frozenset(targets),
            qual=qual,
        )

    def _parse_node_expr(self) -> list[str]:
        if self._peek().type == TT.LBRACE:
            return self._parse_node_set()
        tok = self._peek()
        if tok.type in STRUCTURAL or tok.type in EDGE_KEYWORDS:
            raise ParseError("Expected node ID or '{'", tok)
        return [self._advance().value]

    def _parse_node_set(self) -> list[str]:
        self._expect(TT.LBRACE)
        ids: list[str] = []
        while self._peek().type != TT.RBRACE:
            if self._peek().type == TT.EOF:
                raise ParseError("Unterminated node set", self._peek())
            ids.append(self._expect(TT.ID).value)
            self._match(TT.COMMA)
        self._expect(TT.RBRACE)
        if not ids:
            raise ParseError("Empty node set", self._peek())
        return ids

    def _parse_qual(self) -> dict[str, Any]:
        self._expect(TT.LBRACKET)
        qual: dict[str, Any] = {}
        k, v = self._parse_attr()
        qual[k] = v
        while self._match(TT.COMMA):
            k, v = self._parse_attr()
            qual[k] = v
        self._expect(TT.RBRACKET)
        return qual

    # ── Attrs and values ─────────────────────────────────────────────

    def _parse_attr(self) -> tuple[str, Any]:
        tok = self._peek()
        if tok.type in STRUCTURAL:
            raise ParseError("Expected attribute key", tok)
        key = self._advance().value
        self._expect(TT.COLON)
        val = self._parse_value()
        return key, val

    def _parse_value(self) -> Any:
        tok = self._peek()
        if tok.type == TT.STRING:
            self._advance()
            return tok.value[1:-1]  # strip surrounding quotes
        if tok.type == TT.NUMBER:
            self._advance()
            return float(tok.value) if "." in tok.value else int(tok.value)
        if tok.type not in STRUCTURAL:
            self._advance()
            if tok.value == "true":
                return True
            if tok.value == "false":
                return False
            return tok.value
        raise ParseError("Expected value (string, number, or identifier)", tok)
