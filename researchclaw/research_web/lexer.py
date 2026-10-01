from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum, auto


class TT(Enum):
    # Declaration keywords
    PAPER = auto()
    GROUP = auto()
    # Edge-type keywords
    GROUNDS = auto()
    ENABLES = auto()
    INSTANTIATES = auto()
    VALIDATES = auto()
    BOUNDS = auto()
    SYNTHESIZES = auto()
    # Punctuation
    LBRACE = auto()
    RBRACE = auto()
    LBRACKET = auto()
    RBRACKET = auto()
    COMMA = auto()
    SEMICOLON = auto()
    COLON = auto()
    # Literals
    ID = auto()
    STRING = auto()
    NUMBER = auto()
    # Control
    EOF = auto()


KEYWORDS: dict[str, TT] = {
    "paper":       TT.PAPER,
    "group":       TT.GROUP,
    "grounds":     TT.GROUNDS,
    "enables":     TT.ENABLES,
    "instantiates": TT.INSTANTIATES,
    "validates":   TT.VALIDATES,
    "bounds":      TT.BOUNDS,
    "synthesizes": TT.SYNTHESIZES,
}

EDGE_KEYWORDS: frozenset[TT] = frozenset(
    {TT.GROUNDS, TT.ENABLES, TT.INSTANTIATES, TT.VALIDATES, TT.BOUNDS, TT.SYNTHESIZES}
)

# Structural punctuation that can never be a key or value
STRUCTURAL: frozenset[TT] = frozenset(
    {TT.LBRACE, TT.RBRACE, TT.LBRACKET, TT.RBRACKET, TT.COMMA, TT.SEMICOLON, TT.COLON, TT.EOF}
)


@dataclass(frozen=True)
class Token:
    type: TT
    value: str
    line: int
    col: int

    def __repr__(self) -> str:
        return f"Token({self.type.name}, {self.value!r}, {self.line}:{self.col})"


class LexError(Exception):
    def __init__(self, msg: str, line: int, col: int) -> None:
        super().__init__(f"{msg} at {line}:{col}")
        self.line = line
        self.col = col


# Rules are tried in order; None as the tag means discard the match.
_RULES: list[tuple[re.Pattern[str], str | None]] = [
    (re.compile(r"#[^\n]*"),             None),        # line comment
    (re.compile(r"\s+", re.MULTILINE),   None),        # whitespace
    (re.compile(r'"[^"\n]*"'),           "STRING"),
    # A number must not run straight into identifier characters, so "2nd-paper"
    # lexes as one ID rather than NUMBER "2" followed by ID "nd-paper".
    (re.compile(r"[0-9]+(?:\.[0-9]+)?(?![A-Za-z0-9_-])"), "NUMBER"),
    (re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*"), "ID"),
    (re.compile(r"\{"),                  "LBRACE"),
    (re.compile(r"\}"),                  "RBRACE"),
    (re.compile(r"\["),                  "LBRACKET"),
    (re.compile(r"\]"),                  "RBRACKET"),
    (re.compile(r","),                   "COMMA"),
    (re.compile(r";"),                   "SEMICOLON"),
    (re.compile(r":"),                   "COLON"),
]


def tokenize(text: str) -> list[Token]:
    tokens: list[Token] = []
    pos = 0
    line = 1
    line_start = 0

    while pos < len(text):
        matched = False
        for pattern, kind in _RULES:
            m = pattern.match(text, pos)
            if not m:
                continue
            raw = m.group(0)
            col = pos - line_start + 1
            if kind is not None:
                if kind == "ID":
                    tt = KEYWORDS.get(raw, TT.ID)
                else:
                    tt = TT[kind]
                tokens.append(Token(tt, raw, line, col))
            # track newlines for error reporting
            nl = raw.count("\n")
            if nl:
                line += nl
                line_start = pos + raw.rfind("\n") + 1
            pos = m.end()
            matched = True
            break
        if not matched:
            col = pos - line_start + 1
            raise LexError(f"Unexpected character {text[pos]!r}", line, col)

    tokens.append(Token(TT.EOF, "", line, pos - line_start + 1))
    return tokens
