#!/usr/bin/env python3
"""Standalone Discovery Engine v1 RANK_BY_FORMULA AST Validator CLI.

Zero third-party dependencies (Python 3.10+ stdlib only), zero network calls.
Uses a strict recursive-descent parser matching Discovery Engine v1 formula grammar:
  - Allowed operators: +, *, (), negative numeric literals (-1.0)
  - Allowed functions: log(x), exp(x), is_nan(x), rr(expr, bare_pos_k), fill_nan(a, b)
  - Rejects: /, binary -, unary -signal, unary +literal, **, parenthesized rr k, unknown signals
  - Enforces negation of all 1-based ascending rank signals (including through rr(), log(), exp())
  - Rejects negative inputs to log() (e.g., log(-1.0 * default_rank) -> NaN)

Usage:
  python3 scripts/validate_formula.py -- "-1.0*default_rank"
  python3 scripts/validate_formula.py -e "1.0 * rr(-1.0 * default_rank, 2.0)" --pool-size 20
  echo "-1.0 * default_rank" | python3 scripts/validate_formula.py - --json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

SUPPORTED_FUNCTION_ARITY: dict[str, int] = {
    "log": 1,
    "exp": 1,
    "is_nan": 1,
    "rr": 2,
    "fill_nan": 2,
}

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
        "media_actor_match",
        "media_director_match",
        "media_genre_match",
        "media_language_match",
        "media_title_match",
        "media_prefix_similarity_rank",
        "media_semantic_similarity_rank",
    }
)

ASCENDING_RANK_SIGNALS = frozenset(
    {
        "default_rank",
        "base_rank",
        "topicality_rank",
        "pctr_rank",
        "freshness_rank",
        "media_prefix_similarity_rank",
        "media_semantic_similarity_rank",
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

_KNOWN_FLAGS = frozenset({"-h", "--help", "-e", "--expression", "--pool-size", "--json", "--"})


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
    op: str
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
                    "Division '/' is not supported in RANK_BY_FORMULA; use multiplication or rr()."
                )
            if text == "-":
                raise _FormulaSyntaxError(
                    "Unary '-signal' and binary '-' are not supported in RANK_BY_FORMULA; "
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
            node = _BinOpNode("+", node, self._parse_term())
        return node

    def _parse_term(self) -> Any:
        node = self._parse_factor()
        while self._peek().kind == "STAR":
            self._consume("STAR")
            if self._peek().kind == "STAR":
                raise _FormulaSyntaxError("Exponentiation '**' is not supported in RANK_BY_FORMULA.")
            node = _BinOpNode("*", node, self._parse_factor())
        return node

    def _parse_factor(self) -> Any:
        tok = self._peek()
        if tok.kind == "PLUS":
            raise _FormulaSyntaxError(f"Unary '+' at position {tok.pos} is not supported.")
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

    def _is_non_positive_expr(node: Any) -> bool:
        """Detect expressions guaranteed <= 0 (e.g., -1.0 * default_rank or -2.0) passed to log()."""
        if isinstance(node, _ParenNode):
            return _is_non_positive_expr(node.inner)
        if isinstance(node, _NumNode):
            return node.value <= 0
        if isinstance(node, _BinOpNode) and node.op == "*":
            return _product_sign(node) < 0
        return False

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
                        f"Custom signal '{name}' uses a nested path; only top-level numeric "
                        "retrievable fields are supported."
                    )
                elif not _CUSTOM_SIGNAL_NAME_RE.match(raw_field):
                    errors.append(
                        f"Custom signal '{name}' violates identifier syntax c.[a-zA-Z][a-zA-Z0-9_]*."
                    )
                elif not in_fill_nan_first_arg:
                    warnings.append(
                        f"Custom signal '{name}' is not wrapped in fill_nan({name}, default); "
                        "missing values propagate NaN (and zero-present fields fall back to OOTB)."
                    )
                return

            canonical = _to_snake_case(name)
            if canonical not in KNOWN_BUILTIN_SIGNALS:
                errors.append(
                    f"Unknown built-in ranking signal '{name}'. Allowed: {sorted(KNOWN_BUILTIN_SIGNALS)}."
                )
                return
            if canonical in ASCENDING_RANK_SIGNALS and mult_sign > 0:
                errors.append(
                    f"'{name}' is a 1-based ascending rank (1 = best). Positive effective polarity "
                    f"for '{name}' inverts ordering; negate it as '-1.0 * {name}' or 'rr(-1.0 * {name}, 2.0)'."
                )
            if canonical == "document_age" and mult_sign > 0:
                warnings.append(
                    f"'{name}' measures age (smaller = fresher); confirm whether negation is intended."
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
                    f"Function '{node.name}()' expects {expected_arity} arg(s), got {len(node.args)}."
                )
                return

            if node.name == "rr":
                inner_expr, k_node = node.args
                # Preserve outer mult_sign so `-1.0 * rr(-1.0 * default_rank, 2.0)` is caught as inverted!
                _walk(inner_expr, mult_sign=mult_sign)
                if not isinstance(k_node, _NumNode):
                    errors.append(
                        "rr(expr, k) second arg k must be a bare unparenthesized positive numeric literal."
                    )
                else:
                    k_val = k_node.value
                    if not math.isfinite(k_val) or k_val <= 0:
                        errors.append(f"rr() smoothing parameter k must be finite and > 0, got {k_val}.")
                    elif expected_pool_size < 50 and k_val >= 20:
                        span = (1.0 / (1.0 + k_val)) - (1.0 / (max(expected_pool_size, 1) + k_val))
                        warnings.append(
                            f"Small pool (N={expected_pool_size}) with rr(..., k={k_val:g}) compresses "
                            f"range to {span:.4f} and reverses tie order; consider smaller k (e.g. 2.0)."
                        )
            elif node.name == "fill_nan":
                _walk(node.args[0], mult_sign=mult_sign, in_fill_nan_first_arg=True)
                _walk(node.args[1], mult_sign=1)
            elif node.name == "is_nan":
                warnings.append(
                    "Verify is_nan(x) polarity: in observed serving execution (subject to change), "
                    "is_nan(x) returns 1.0 when NaN and 0.0 otherwise (opposite of older proto comments)."
                )
                _walk(node.args[0], mult_sign=1, in_fill_nan_first_arg=True)
            elif node.name == "log":
                if _is_non_positive_expr(node.args[0]):
                    errors.append(
                        "log() argument appears non-positive (e.g., log(-1.0 * default_rank) yields NaN); "
                        "negate outside log instead (e.g., '-1.0 * log(default_rank)')."
                    )
                _walk(node.args[0], mult_sign=mult_sign)
            else:
                _walk(node.args[0], mult_sign=mult_sign)

    _walk(ast)
    return FormulaValidationResult(expr, custom_signals, errors, warnings)


def _normalize_argv(raw_argv: list[str]) -> list[str]:
    """Allow spaceless leading-'-' expressions like '-1.0*default_rank' without argparse failing."""
    normalized: list[str] = []
    i = 0
    while i < len(raw_argv):
        tok = raw_argv[i]
        if tok == "--":
            normalized.extend(raw_argv[i:])
            break
        if tok in {"-e", "--expression"}:
            if i + 1 < len(raw_argv):
                normalized.append(f"--expression={raw_argv[i + 1]}")
                i += 2
                continue
            normalized.append(tok)
        elif tok.startswith("-e="):
            normalized.append(f"--expression={tok[3:]}")
            i += 1
            continue
        elif tok == "--pool-size":
            normalized.append(tok)
            if i + 1 < len(raw_argv):
                normalized.append(raw_argv[i + 1])
                i += 2
                continue
        elif tok.startswith("-") and tok != "-" and tok not in _KNOWN_FLAGS and not tok.startswith(("--expression=", "--pool-size=")):
            normalized.append(f"--expression={tok}")
            i += 1
            continue
        else:
            normalized.append(tok)
        i += 1
    return normalized


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate a Google Cloud Agent Search RANK_BY_FORMULA expression. "
            "Pass the formula positionally (use '--' before leading '-'), via -e/--expression, "
            "or '-' to read from stdin."
        )
    )
    parser.add_argument(
        "positional_expression",
        nargs="?",
        default=None,
        help="Formula string to validate (or '-' to read from stdin).",
    )
    parser.add_argument(
        "-e",
        "--expression",
        dest="flag_expression",
        default=None,
        help="Formula string to validate (safe for leading '-' formulas without '--').",
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=100,
        help="Expected candidate pool size for rr(expr, k) compression checks (default: 100).",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    raw_args = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(_normalize_argv(raw_args))

    expr = args.flag_expression if args.flag_expression is not None else args.positional_expression
    if expr is None:
        parser.error("An expression is required (positional, -e/--expression, or '-' for stdin).")
    if expr == "-":
        expr = sys.stdin.read()

    res = validate_ranking_expression(expr, expected_pool_size=args.pool_size)
    if args.as_json:
        payload = asdict(res)
        payload["ok"] = res.ok
        print(json.dumps(payload, indent=2))
    else:
        print(f"Formula Validation: {'PASS' if res.ok else 'FAIL'}")
        if res.custom_signals:
            print(f"  Custom signals (must stay retrievable=true): {res.custom_signals}")
        for err in res.errors:
            print(f"  [ERROR] {err}")
        for warn in res.warnings:
            print(f"  [WARN]  {warn}")
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
