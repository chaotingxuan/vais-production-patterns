"""RANK_BY_FORMULA recursive-descent parser, validator, payload builder, and rankSignals parser.

Encodes verified Google Cloud Agent Search (Discovery Engine v1) formula realities:
  1. `rankingExpressionBackend="RANK_BY_FORMULA"` must be set explicitly (omitting
     it defaults to `RANK_BY_EMBEDDING`, which fails unless `embeddingSpec` is sent).
  2. ALL 1-based ascending rank signals (`default_rank` / `base_rank`, `topicality_rank`,
     `pctr_rank`, `freshness_rank`) have `1 = best`. Adding them unnegated inverts ordering;
     always negate (`-1.0 * default_rank` or `rr(-1.0 * default_rank, k)`).
  3. Exact grammar: `+`, `*`, parentheses, negative numeric literals (`-1.0`),
     `log(x)`, `exp(x)`, `rr(expr, k)` (`k` must be a finite bare positive numeric literal),
     `fill_nan(a, b)`, `is_nan(x)`. Binary `-`, `/`, `**`, unary `+2.0`, and unary `-signal`
     are rejected.
  4. `is_nan(x)` returns 1.0 when NaN and 0.0 otherwise (warning: older proto docstrings
     describe the inverse).
  5. Custom signals `c.<field>` must match `^c\\.[a-zA-Z][a-zA-Z0-9_]*$` and read only
     top-level numeric retrievable fields; if zero candidates contain `c.<field>`,
     evaluation silently falls back to OOTB before `fill_nan` can execute.
  6. `SearchResult.rankSignals` populates automatically on default configs without
     requiring `relevanceScoreSpec.returnRelevanceScore` (which controls `modelScores`).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

SUPPORTED_FUNCTION_ARITY: dict[str, int] = {
    "log": 1,
    "exp": 1,
    "is_nan": 1,
    "rr": 2,
    "fill_nan": 2,
}

# Canonical snake_case built-in signals (camelCase/PascalCase variants are normalized via _to_snake_case).
KNOWN_BUILTIN_SIGNALS = frozenset(
    {
        "default_rank",
        "base_rank",
        "boosting_factor",
        "keyword_similarity_score",
        "bm25_score",
        "relevance_score",
        "semantic_similarity_score",
        "topicality_rank",
        "pctr_rank",
        "document_age",
        "freshness_rank",
    }
)

ASCENDING_RANK_SIGNALS = frozenset(
    {
        "default_rank",
        "base_rank",
        "topicality_rank",
        "pctr_rank",
        "freshness_rank",
    }
)

_CUSTOM_SIGNAL_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]*$")
_CAMEL_TO_SNAKE_1 = re.compile(r"(.)([A-Z][a-z]+)")
_CAMEL_TO_SNAKE_2 = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(
    r"""
    (?P<WS>\s+)
    | (?P<NUM>-?\d+(?:\.\d+)?)
    | (?P<IDENT>[a-zA-Z_][a-zA-Z0-9_.]*)
    | (?P<PLUS>\+)
    | (?P<STAR>\*)
    | (?P<LPAREN>\()
    | (?P<RPAREN>\))
    | (?P<COMMA>,)
    | (?P<BAD>.)
    """,
    re.VERBOSE,
)


def _to_snake_case(name: str) -> str:
    s1 = _CAMEL_TO_SNAKE_1.sub(r"\1_\2", name)
    return _CAMEL_TO_SNAKE_2.sub(r"\1_\2", s1).lower()


@dataclass(frozen=True)
class _Tok:
    kind: str
    text: str
    pos: int


@dataclass(frozen=True)
class _NumNode:
    value: float


@dataclass(frozen=True)
class _ParenNode:
    inner: Any


@dataclass(frozen=True)
class _SignalNode:
    name: str


@dataclass(frozen=True)
class _CallNode:
    name: str
    args: tuple[Any, ...]


@dataclass(frozen=True)
class _BinOpNode:
    op: str  # '+' or '*'
    left: Any
    right: Any


class _FormulaSyntaxError(ValueError):
    pass


def _tokenize(expr: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    for m in _TOKEN_RE.finditer(expr):
        kind = m.lastgroup
        assert kind is not None
        text = m.group(kind)
        if kind == "WS":
            continue
        if kind == "BAD":
            if text == "/":
                raise _FormulaSyntaxError(
                    "Division operator '/' is not supported in RANK_BY_FORMULA; use multiplication or rr()."
                )
            if text == "-":
                raise _FormulaSyntaxError(
                    "Unary '-signal' and binary subtraction 'a - b' are not supported in RANK_BY_FORMULA; "
                    "use negative numeric literals (e.g., '-1.0 * signal' or 'a + -1.0 * b')."
                )
            raise _FormulaSyntaxError(f"Unsupported character {text!r} at position {m.start()}.")
        if (
            kind == "NUM"
            and not text.startswith("-")
            and tokens
            and tokens[-1].kind == "IDENT"
            and tokens[-1].text.endswith(".")
            and tokens[-1].pos + len(tokens[-1].text) == m.start()
        ):
            prev = tokens.pop()
            tokens.append(_Tok("IDENT", prev.text + text, prev.pos))
            continue
        tokens.append(_Tok(kind, text, m.start()))
    tokens.append(_Tok("EOF", "", len(expr)))
    return tokens


class _Parser:
    """Strict recursive-descent parser for Discovery Engine v1 RANK_BY_FORMULA."""

    def __init__(self, tokens: list[_Tok]) -> None:
        self.tokens = tokens
        self.i = 0

    def _peek(self) -> _Tok:
        return self.tokens[self.i]

    def _consume(self, expected: str | None = None) -> _Tok:
        tok = self.tokens[self.i]
        if expected is not None and tok.kind != expected:
            raise _FormulaSyntaxError(
                f"Expected {expected} at position {tok.pos}, got {tok.kind} ({tok.text!r})."
            )
        self.i += 1
        return tok

    def parse(self) -> Any:
        node = self._parse_expr()
        if self._peek().kind != "EOF":
            tok = self._peek()
            if tok.kind == "NUM" and tok.text.startswith("-"):
                raise _FormulaSyntaxError(
                    f"Binary subtraction '{tok.text}' at position {tok.pos} is not supported; "
                    "write 'a + -1.0 * b'."
                )
            raise _FormulaSyntaxError(f"Unexpected token {tok.text!r} at position {tok.pos}.")
        return node

    def _parse_expr(self) -> Any:
        node = self._parse_term()
        while self._peek().kind == "PLUS":
            self._consume("PLUS")
            right = self._parse_term()
            node = _BinOpNode("+", node, right)
        return node

    def _parse_term(self) -> Any:
        node = self._parse_factor()
        while self._peek().kind == "STAR":
            self._consume("STAR")
            if self._peek().kind == "STAR":
                raise _FormulaSyntaxError("Exponentiation operator '**' is not supported in RANK_BY_FORMULA.")
            right = self._parse_factor()
            node = _BinOpNode("*", node, right)
        return node

    def _parse_factor(self) -> Any:
        tok = self._peek()
        if tok.kind == "PLUS":
            raise _FormulaSyntaxError(
                f"Unary '+' at position {tok.pos} is not supported in RANK_BY_FORMULA."
            )
        if tok.kind == "LPAREN":
            self._consume("LPAREN")
            inner = self._parse_expr()
            self._consume("RPAREN")
            return _ParenNode(inner)
        if tok.kind == "NUM":
            self._consume("NUM")
            return _NumNode(float(tok.text))
        if tok.kind == "IDENT":
            ident = self._consume("IDENT").text
            if self._peek().kind == "LPAREN":
                self._consume("LPAREN")
                args: list[Any] = []
                if self._peek().kind != "RPAREN":
                    args.append(self._parse_expr())
                    while self._peek().kind == "COMMA":
                        self._consume("COMMA")
                        args.append(self._parse_expr())
                self._consume("RPAREN")
                return _CallNode(ident, tuple(args))
            return _SignalNode(ident)
        raise _FormulaSyntaxError(f"Unexpected token {tok.text!r} at position {tok.pos}.")


@dataclass
class FormulaValidationResult:
    """Validation findings for a RANK_BY_FORMULA rankingExpression."""

    expression: str
    custom_signals: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def validate_ranking_expression(
    expression: str,
    *,
    expected_pool_size: int = 100,
) -> FormulaValidationResult:
    """Validate a public Discovery Engine v1 RANK_BY_FORMULA expression via AST parsing."""
    errors: list[str] = []
    warnings: list[str] = []
    custom_signals: list[str] = []

    expr = expression.strip()
    if not expr:
        errors.append("rankingExpression cannot be empty.")
        return FormulaValidationResult(expr, custom_signals, errors, warnings)

    try:
        ast = _Parser(_tokenize(expr)).parse()
    except _FormulaSyntaxError as exc:
        errors.append(str(exc))
        return FormulaValidationResult(expr, custom_signals, errors, warnings)

    def _product_sign(node: Any) -> int:
        if isinstance(node, _ParenNode):
            return _product_sign(node.inner)
        if isinstance(node, _NumNode):
            return -1 if node.value < 0 else 1
        if isinstance(node, _BinOpNode) and node.op == "*":
            return _product_sign(node.left) * _product_sign(node.right)
        return 1

    def _walk(node: Any, *, mult_sign: int = 1, in_fill_nan_first_arg: bool = False) -> None:
        if isinstance(node, _NumNode):
            return

        if isinstance(node, _ParenNode):
            _walk(node.inner, mult_sign=mult_sign, in_fill_nan_first_arg=in_fill_nan_first_arg)
            return

        if isinstance(node, _SignalNode):
            name = node.name
            if name.startswith("c."):
                raw_field = name[2:]
                if name not in custom_signals:
                    custom_signals.append(name)
                if "." in raw_field:
                    errors.append(
                        f"Custom signal '{name}' uses a nested path; RANK_BY_FORMULA only supports "
                        "top-level numeric retrievable fields."
                    )
                elif not _CUSTOM_SIGNAL_NAME_RE.match(raw_field):
                    errors.append(
                        f"Custom signal '{name}' violates identifier syntax c.[a-zA-Z][a-zA-Z0-9_]*."
                    )
                elif not in_fill_nan_first_arg:
                    warnings.append(
                        f"Custom signal '{name}' is not wrapped in fill_nan({name}, default); missing values "
                        "propagate NaN. Note also that if zero candidates contain the field at all, "
                        "Agent Search silently falls back to OOTB ranking before fill_nan runs."
                    )
                return

            canonical = _to_snake_case(name)
            if canonical not in KNOWN_BUILTIN_SIGNALS:
                errors.append(
                    f"Unknown built-in ranking signal '{name}'. Allowed built-ins: "
                    f"{sorted(KNOWN_BUILTIN_SIGNALS)} (or top-level custom signals 'c.<field>')."
                )
                return

            if canonical in ASCENDING_RANK_SIGNALS and mult_sign > 0:
                errors.append(
                    f"'{name}' is a 1-based ascending rank (1 = best). Using positive '{name}' "
                    f"inverts OOTB ordering; negate it as `-1.0 * {name}` or `rr(-1.0 * {name}, 2.0)`."
                )
            if canonical == "document_age" and mult_sign > 0:
                warnings.append(
                    f"'{name}' measures age (smaller = fresher); confirm whether you intended to negate it."
                )
            return

        if isinstance(node, _BinOpNode):
            if node.op == "+":
                _walk(node.left, mult_sign=mult_sign)
                _walk(node.right, mult_sign=mult_sign)
            else:
                left_s = _product_sign(node.left)
                right_s = _product_sign(node.right)
                _walk(node.left, mult_sign=mult_sign * right_s)
                _walk(node.right, mult_sign=mult_sign * left_s)
            return

        if isinstance(node, _CallNode):
            expected_arity = SUPPORTED_FUNCTION_ARITY.get(node.name)
            if expected_arity is None:
                errors.append(
                    f"Unsupported function '{node.name}()'. Allowed: {sorted(SUPPORTED_FUNCTION_ARITY)}."
                )
                return
            if len(node.args) != expected_arity:
                errors.append(
                    f"Function '{node.name}()' expects {expected_arity} argument(s), got {len(node.args)}."
                )
                return

            if node.name == "rr":
                inner_expr, k_node = node.args
                _walk(inner_expr, mult_sign=1)
                # k must be an unparenthesized finite positive numeric literal (rejects `(2.0)` and `inf`/`nan`).
                if not isinstance(k_node, _NumNode):
                    errors.append(
                        "rr(expr, k) second argument k must be a bare unparenthesized positive numeric literal."
                    )
                else:
                    k_val = k_node.value
                    if not math.isfinite(k_val) or k_val <= 0:
                        errors.append(f"rr() smoothing parameter k must be finite and > 0, got {k_val}.")
                    elif expected_pool_size < 50 and k_val >= 20:
                        span = (1.0 / (1.0 + k_val)) - (1.0 / (max(expected_pool_size, 1) + k_val))
                        warnings.append(
                            f"Small candidate pool (N={expected_pool_size}) with rr(..., k={k_val:g}) "
                            f"compresses dynamic range to {span:.4f} and breaks ties in reversed input order; "
                            "consider smaller k (e.g. k=2) or relying on default_rank."
                        )
            elif node.name == "fill_nan":
                _walk(node.args[0], mult_sign=mult_sign, in_fill_nan_first_arg=True)
                _walk(node.args[1], mult_sign=1)
            elif node.name == "is_nan":
                warnings.append(
                    "Verify is_nan(x) polarity: in serving runtime, is_nan(x) returns 1.0 when NaN "
                    "and 0.0 otherwise (the opposite of an older proto docstring)."
                )
                _walk(node.args[0], mult_sign=1, in_fill_nan_first_arg=True)
            else:  # Strictly increasing monotonic transforms (`log`, `exp`) preserve sign polarity!
                _walk(node.args[0], mult_sign=mult_sign)

    _walk(ast)
    return FormulaValidationResult(
        expression=expr,
        custom_signals=custom_signals,
        errors=errors,
        warnings=warnings,
    )


def build_formula_search_fields(
    ranking_expression: str,
    *,
    expected_pool_size: int = 100,
) -> dict[str, Any]:
    """Return validated Discovery Engine v1 SearchRequest fields for RANK_BY_FORMULA."""
    check = validate_ranking_expression(ranking_expression, expected_pool_size=expected_pool_size)
    if not check.ok:
        raise ValueError("Invalid RANK_BY_FORMULA expression: " + "; ".join(check.errors))
    return {
        "rankingExpression": check.expression,
        "rankingExpressionBackend": "RANK_BY_FORMULA",
    }


def extract_rank_signals(search_result: dict[str, Any]) -> dict[str, Any]:
    """Parse automatically populated `SearchResult.rankSignals` (no flag required).

    Note: `SearchRequest.relevanceScoreSpec.returnRelevanceScore` populates
    `modelScores["relevance_score"]`, NOT `rankSignals`. `freshness_rank` is
    available inside formulas only (`documentAge` is returned here instead).
    `precomputedExpressionValues` is a `repeated float` (list of floats) in v1.
    """
    raw = search_result.get("rankSignals", {})
    default_rank_raw = raw.get("defaultRank")
    parsed: dict[str, Any] = {
        "default_rank": float(default_rank_raw) if default_rank_raw is not None else None,
        "boosting_factor": raw.get("boostingFactor"),
        "keyword_similarity_score": raw.get("keywordSimilarityScore"),
        "relevance_score": raw.get("relevanceScore"),
        "semantic_similarity_score": raw.get("semanticSimilarityScore"),
        "topicality_rank": raw.get("topicalityRank"),
        "pctr_rank": raw.get("pctrRank"),
        "document_age": raw.get("documentAge"),
        "precomputed_expression_values": raw.get("precomputedExpressionValues"),
        "custom_signals": {
            entry["name"]: entry["value"]
            for entry in raw.get("customSignals", [])
            if "name" in entry and "value" in entry
        },
    }
    return {k: v for k, v in parsed.items() if v is not None and v != {}}
