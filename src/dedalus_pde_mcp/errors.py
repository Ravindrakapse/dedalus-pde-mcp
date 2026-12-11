"""Structured errors returned by every tool.

Each error has a stable code, a human-readable message and a concrete suggestion,
so a client can fix the call without reading a Python traceback.
"""

from __future__ import annotations

import json
import re
from typing import Any

# code -> default suggestion
ERROR_CODES: dict[str, str] = {
    "NO_DOMAIN": "Call create_domain first.",
    "NO_PROBLEM": "Call create_problem first.",
    "NO_SOLVER": "Build a solver first (build_solver, solve_lbvp, solve_nlbvp or solve_evp).",
    "INVALID_NAME": "Use a short identifier: a letter followed by letters, digits or underscores.",
    "NAME_IN_USE": "Choose another name or remove the existing object with remove_object.",
    "RESERVED_NAME": "This name is used by Dedalus or the server; choose another name.",
    "OBJECT_NOT_FOUND": "Check get_session_state for the names that exist.",
    "INVALID_ARGUMENT": "Check the tool description for the allowed values.",
    "DISALLOWED_EXPRESSION": "Expressions may use numbers, session names, Dedalus operators and numpy math only.",
    "UNKNOWN_SYMBOL": "Define the symbol first (set_parameter, create_field or define_substitution).",
    "EQUATION_ERROR": "Check operator names, tensor ranks and that every term has matching bases.",
    "NONLINEAR_LHS": "Move nonlinear terms (products of problem variables) to the right-hand side.",
    "EQUATION_COUNT_MISMATCH": "Add one equation per problem variable, including tau variables.",
    "SINGULAR_MATRIX": (
        "Check tau terms and boundary conditions: each Chebyshev/Legendre direction needs one tau per boundary "
        "condition, and pressure-like variables need a gauge such as 'integ(p) = 0' with a constant tau."
    ),
    "WRONG_PROBLEM_TYPE": "Use the solve tool that matches the problem type (IVP, LBVP, NLBVP, EVP).",
    "SOLVER_ERROR": "Inspect the message; lower the time step, raise resolution or check the equations.",
    "NOT_CONVERGED": "Give a better initial guess, use damping < 1 or raise max_iterations.",
    "BLOWUP_NAN": (
        "The solution became NaN/Inf: reduce the time step (CFL safety), add dealiasing (3/2), raise resolution "
        "or check signs of diffusion terms."
    ),
    "TIMEOUT": "Run fewer steps per call or start a background run.",
    "RESOURCE_LIMIT": "Reduce the problem size, or raise the corresponding server limit (see --help).",
    "RUN_NOT_FOUND": "Check list_runs for valid run ids.",
    "FILE_IO_ERROR": "Check the path is inside the workspace and exists.",
    "CUSTOM_CODE_DISABLED": "Start the server with DEDALUS_MCP_ALLOW_CUSTOM_CODE=1 to enable run_custom_code.",
    "DEDALUS_ERROR": "Inspect the message; see the dedalus://tau-guide and dedalus://operators resources.",
}


class ToolFailure(Exception):
    """Raised by tool implementations; converted to a structured error payload."""

    def __init__(self, code: str, message: str, suggestion: str | None = None, **details: Any):
        if code not in ERROR_CODES:
            code = "DEDALUS_ERROR"
        self.code = code
        self.message = message
        self.suggestion = suggestion or ERROR_CODES[code]
        self.details = details
        super().__init__(f"{code}: {message}")

    def payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {"error": self.code, "message": self.message, "suggestion": self.suggestion}
        if self.details:
            out["details"] = self.details
        return out

    def to_json(self) -> str:
        return json.dumps(self.payload(), default=str)


# Map Dedalus / numpy / scipy exception text to error codes.
_PATTERNS: list[tuple[re.Pattern[str], str, str | None]] = [
    (re.compile(r"singular", re.I), "SINGULAR_MATRIX", None),
    (re.compile(r"nonlinear|non-linear|not linear", re.I), "NONLINEAR_LHS", None),
    (
        re.compile(r"number of (equations|variables)|equations.*variables|variables.*equations", re.I),
        "EQUATION_COUNT_MISMATCH",
        None,
    ),
    (re.compile(r"is not defined", re.I), "UNKNOWN_SYMBOL", None),
    (re.compile(r"nan|inf", re.I), "BLOWUP_NAN", None),
]


def from_exception(exc: BaseException, context: str) -> ToolFailure:
    """Convert an arbitrary exception raised while running Dedalus into a ToolFailure."""
    if isinstance(exc, ToolFailure):
        return exc
    text = f"{type(exc).__name__}: {exc}".strip()
    for pattern, code, suggestion in _PATTERNS:
        if pattern.search(text):
            # 'nan|inf' is too loose for generic messages: only use it for FloatingPoint / Value errors about NaN
            if code == "BLOWUP_NAN" and not re.search(r"\bnan\b|\binf\b", text, re.I):
                continue
            return ToolFailure(code, f"{context}: {text}", suggestion)
    return ToolFailure("DEDALUS_ERROR", f"{context}: {text}")
