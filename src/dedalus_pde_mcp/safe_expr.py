"""Whitelist validation for every expression string a client sends.

Dedalus evaluates equation strings with Python ``eval`` (``Problem.add_equation``), and the
server evaluates initial conditions and diagnostics the same way. Before any string reaches
``eval``/``exec`` it is parsed with :mod:`ast` and checked node by node against a whitelist:
numbers, known names, arithmetic, calls and keyword arguments, and attribute access only on
``np``/``d3`` with whitelisted attribute names. Anything else (imports, dunder names, lambdas,
comprehensions, subscripts, string literals, attribute access on objects) is rejected.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

from .errors import ToolFailure

MAX_LENGTH = 4000
MAX_NODES = 800
MAX_POW_EXPONENT = 64
MAX_POW_DEPTH = 2

# numpy functions/constants usable on grid data and (as ufuncs) on Dedalus fields
NP_ALLOWED: frozenset[str] = frozenset(
    [
        "sin",
        "cos",
        "tan",
        "arcsin",
        "arccos",
        "arctan",
        "arctan2",
        "sinh",
        "cosh",
        "tanh",
        "arcsinh",
        "arccosh",
        "arctanh",
        "exp",
        "expm1",
        "log",
        "log1p",
        "log10",
        "log2",
        "sqrt",
        "cbrt",
        "square",
        "abs",
        "absolute",
        "sign",
        "heaviside",
        "maximum",
        "minimum",
        "fmax",
        "fmin",
        "hypot",
        "mod",
        "floor",
        "ceil",
        "round",
        "clip",
        "where",
        "real",
        "imag",
        "conj",
        "conjugate",
        "angle",
        "pi",
        "e",
        "inf",
        "nan",
        "ones_like",
        "zeros_like",
        "full_like",
        "power",
        "exp2",
        "sinc",
    ]
)

# Dedalus public names usable as d3.<name> or bare names in operator expressions
D3_ALLOWED: frozenset[str] = frozenset(
    [
        "grad",
        "div",
        "lap",
        "curl",
        "skew",
        "trace",
        "transpose",
        "integ",
        "ave",
        "dt",
        "lift",
        "interp",
        "dot",
        "cross",
        "Gradient",
        "Divergence",
        "Laplacian",
        "Curl",
        "Skew",
        "Trace",
        "TransposeComponents",
        "Integrate",
        "Average",
        "Differentiate",
        "Interpolate",
        "Lift",
        "TimeDerivative",
        "DotProduct",
        "CrossProduct",
        "Convert",
        "MulCosine",
        "RadialComponent",
        "AngularComponent",
        "AzimuthalComponent",
        "radial",
        "angular",
        "azimuthal",
        "Grid",
        "Coeff",
        "SphericalEllProduct",
        "trans",
        "comp",
        "Component",
        "erf",
        "LiftTau",
    ]
)

# Names visible in grid (initial condition / exact solution) expressions besides coordinates
GRID_CONSTANTS: frozenset[str] = frozenset({"pi"})

_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.MatMult, ast.Mod)
_UNARYOPS = (ast.UAdd, ast.USub)
_CMPOPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


@dataclass
class ExprContext:
    """What an expression may refer to."""

    names: set[str] = field(default_factory=set)  # bare names allowed
    allow_compare: bool = False  # comparisons (masks) for grid expressions
    allow_np: bool = True
    allow_d3: bool = True
    kind: str = "expression"


def _fail(expr: str, why: str, code: str = "DISALLOWED_EXPRESSION") -> ToolFailure:
    return ToolFailure(code, f"{why} in expression {expr!r}")


def parse_checked(expr: str, ctx: ExprContext) -> ast.Expression:
    """Parse ``expr`` in eval mode and validate it. Returns the AST or raises ToolFailure."""
    if not isinstance(expr, str):
        raise ToolFailure("INVALID_ARGUMENT", f"{ctx.kind} must be a string, got {type(expr).__name__}")
    text = expr.strip()
    if not text:
        raise ToolFailure("INVALID_ARGUMENT", f"empty {ctx.kind}")
    if len(text) > MAX_LENGTH:
        raise _fail(text[:60] + "...", f"longer than {MAX_LENGTH} characters")
    if "__" in text:
        raise _fail(text, "double underscores are not allowed")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ToolFailure("DISALLOWED_EXPRESSION", f"syntax error in {ctx.kind} {text!r}: {exc.msg}") from None
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_NODES:
        raise _fail(text, f"more than {MAX_NODES} syntax nodes")
    unknown: list[str] = []
    attr_bases = {id(n.value) for n in nodes if isinstance(n, ast.Attribute)}
    for node in nodes:
        if id(node) in attr_bases:
            continue  # the 'np' / 'd3' in np.sin: checked together with its Attribute node
        _check_node(node, text, ctx, unknown)
    if unknown:
        names = ", ".join(sorted(set(unknown)))
        raise ToolFailure(
            "UNKNOWN_SYMBOL",
            f"unknown name(s) {names} in {ctx.kind} {text!r}",
            "Define them first (set_parameter, create_field, define_substitution), "
            "or use a Dedalus operator / numpy function from dedalus://operators.",
            allowed_examples=sorted(ctx.names)[:60],
        )
    return tree


def _check_node(node: ast.AST, text: str, ctx: ExprContext, unknown: list[str]) -> None:
    if isinstance(node, (ast.operator, ast.unaryop, ast.cmpop)):
        return  # operator tokens are checked on their BinOp / UnaryOp / Compare parent
    if isinstance(node, (ast.Expression, ast.Load, ast.keyword)):
        if isinstance(node, ast.keyword) and (node.arg is None or node.arg.startswith("_")):
            raise _fail(text, "**kwargs and private keyword names are not allowed")
        return
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (bool, int, float, complex)):
            return
        raise _fail(text, f"constant {node.value!r} is not a number")
    if isinstance(node, ast.Name):
        if node.id.startswith("_"):
            raise _fail(text, f"private name {node.id!r}")
        if node.id not in ctx.names:
            unknown.append(node.id)
        return
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _BINOPS):
            raise _fail(text, f"operator {type(node.op).__name__}")
        if isinstance(node.op, ast.Pow):
            # exponents may not contain powers (2**10**10 would hang the server), constants are bounded,
            # and powers nest at most two deep ((a**b)**c)
            if any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow) for n in ast.walk(node.right)):
                raise _fail(text, "an exponent may not contain another power")
            for n in ast.walk(node.right):
                if (
                    isinstance(n, ast.Constant)
                    and isinstance(n.value, (int, float))
                    and abs(n.value) > MAX_POW_EXPONENT
                ):
                    raise _fail(text, f"exponent {n.value} larger than {MAX_POW_EXPONENT}")
            if _pow_depth(node) > MAX_POW_DEPTH:
                raise _fail(text, f"powers nested more than {MAX_POW_DEPTH} deep")
        return
    if isinstance(node, (ast.UnaryOp,)):
        if not isinstance(node.op, _UNARYOPS):
            raise _fail(text, f"unary operator {type(node.op).__name__}")
        return
    if isinstance(node, ast.Compare):
        if not ctx.allow_compare:
            raise _fail(text, "comparisons are only allowed in grid expressions")
        if not all(isinstance(op, _CMPOPS) for op in node.ops):
            raise _fail(text, "comparison operator")
        return
    if isinstance(node, ast.Call):
        func = node.func
        if not isinstance(func, (ast.Name, ast.Attribute, ast.Call)):
            raise _fail(text, "only named functions, np./d3. functions and interpolation calls are allowed")
        if any(isinstance(a, ast.Starred) for a in node.args):
            raise _fail(text, "*args are not allowed")
        return
    if isinstance(node, ast.Attribute):
        base = node.value
        if not isinstance(base, ast.Name):
            raise _fail(text, "attribute access is only allowed as np.<name> or d3.<name>")
        if base.id == "np" and ctx.allow_np and node.attr in NP_ALLOWED:
            return
        if base.id == "d3" and ctx.allow_d3 and node.attr in D3_ALLOWED:
            return
        raise _fail(text, f"attribute {base.id}.{node.attr} is not whitelisted")
    raise _fail(text, f"syntax element {type(node).__name__}")


def _pow_depth(node: ast.AST) -> int:
    """Longest chain of nested ``**`` operations through the base operand."""
    if isinstance(node, ast.BinOp):
        inner = max(_pow_depth(node.left), _pow_depth(node.right))
        return inner + (1 if isinstance(node.op, ast.Pow) else 0)
    if isinstance(node, ast.UnaryOp):
        return _pow_depth(node.operand)
    return 0


def check(expr: str, ctx: ExprContext) -> str:
    """Validate and return the stripped expression text."""
    parse_checked(expr, ctx)
    return expr.strip()


def split_equation(equation: str) -> tuple[str, str]:
    """Split 'LHS = RHS' on the single top-level '=' (not part of ==, <=, >=, != or keyword args)."""
    depth = 0
    splits: list[int] = []
    for i, ch in enumerate(equation):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "=" and depth == 0:
            prev = equation[i - 1] if i > 0 else ""
            nxt = equation[i + 1] if i + 1 < len(equation) else ""
            if prev in "=<>!" or nxt == "=":
                continue
            splits.append(i)
    if len(splits) != 1:
        raise ToolFailure(
            "DISALLOWED_EXPRESSION",
            f"equation {equation!r} must contain exactly one top-level '=' (found {len(splits)})",
            "Write equations as 'LHS = RHS', e.g. 'dt(u) - nu*lap(u) = -u*dx(u)'.",
        )
    k = splits[0]
    return equation[:k].strip(), equation[k + 1 :].strip()


def names_in(expr: str) -> set[str]:
    """Bare names used in an (already validated) expression."""
    tree = ast.parse(expr.strip(), mode="eval")
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


def interpolation_keywords(expr: str) -> list[tuple[str, str]]:
    """(coordinate, value-expression) pairs used in interpolation calls like b(z=0)."""
    tree = ast.parse(expr.strip(), mode="eval")
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg is not None:
                    out.append((kw.arg, ast.unparse(kw.value)))
    return out
