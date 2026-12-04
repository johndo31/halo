"""Safe, <0.1 ms, AST-only deterministic Engineering Math + 3D AABB Co-Processor.

Zero `eval`/`exec`, zero external dependencies (Python 3.12 stdlib only).
Designed for inline `<think>` execution inside Halo-compatible LLM runtimes
and for parametric expression evaluation in `Engineering-Geometry-Bench`.

Supported syntax:
  - Decimal & integer arithmetic: `+`, `-`, `*`, `×`, `·`, `⋅`, `/`, `÷`, `^`, `**`,
    unary `+`/`-`, parentheses `(...)`, function-argument commas `,`
  - Constants: `pi` (and `\\pi` / `π`)
  - Math functions:
      `sqrt`, `abs`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`,
      `deg`, `rad`, `sind`, `cosd`, `tand`, `asind`, `acosd`, `atand`, `atan2d`,
      `min`, `max`
  - Degree sign: `X°` (also `º`, `^\\circ`, `^{\\circ}`) after a number or `(...)` makes an *angle*, carried in
    degrees (never converted to radians and back, so `19.53° + (-80.93°)` is exactly `19.53 + (-80.93)`):
      - `sin(A)`/`cos(A)`/`tan(A)` of an angle evaluate exactly like `sind`/`cosd`/`tand` of its degrees
        (`sin(30°)` == `sind(30)`) and give a plain number;
      - angle +/- angle, unary +/- angle, `(angle)`, angle * plain, plain * angle, angle / plain -> angle;
      - angle / angle -> plain number (a ratio);
      - `abs(A)` -> angle; `min`/`max` of angles only -> angle;
      - a result that is still an angle is returned in degrees, as a plain number (`30.90° + 20.45° =` -> `51.35`,
        `(30+15)° =` -> `45`); a bare `30°` is a unit annotation and refused;
      - refused (no result): angle +/- plain number, angle * angle, plain / angle, angles in `^`/`**` (base or
        exponent), and an angle as the argument of any other function (`sqrt`, `deg`, `rad`, `sind`, `asin`,
        `atan2`, `rot_extent`, ..., and `min`/`max` mixing angles with plain numbers).
    Expressions without a degree sign are unaffected. Inverse trig is unchanged (`asin`/`acos`/`atan`/`atan2`
    return radians, `asind`... degrees).
  - 3D AABB / geometry helper functions:
      - `aabb_gap(a_min, a_max, b_min, b_max)` -> signed 1D separation distance
        (>0 clearance, 0 flush contact, <0 overlap/clash)
      - `rot_extent(L, W, deg)` -> axis-aligned extent `|L*cos(deg)| + |W*sin(deg)|`

Rejected in inline `<think>` mode (returns None):
  - Unknown variables / identifiers (`x + 5 =`, `W + 2*wall =`, `foo(3) =`)
  - Assignments & comparisons (`==`, `!=`, `<=`, `>=`, `+=`, `:=`, `total =`)
  - Bare constants with no computation (`42 =`, `-5 =`, `(7) =`, `pi =`)
  - Unsafe / DoS inputs (`__import__`, `9**9**9`, >512 chars, >128 AST nodes, depth >32)
  - Domain errors (`sqrt(-1)`, `asin(2)`, `1/0`, `tand(90)`, `aabb_gap` with `min > max`)
"""

from __future__ import annotations

import ast
import math
import re
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from functools import lru_cache
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

# =============================================================================
# SAFETY LIMITS
# =============================================================================

MAX_LOOKBACK_CHARS = 512
MAX_EXPR_CHARS = 512
MAX_INPUT_DIGITS = 80
MAX_OUTPUT_DIGITS = 120
MAX_AST_NODES = 128
MAX_AST_DEPTH = 32
MAX_EXPONENT_ABS = 1000
MAX_TERMINATING_DEC_PLACES = 16

# Version of the calculator's semantics for degree-marked expressions (see the module docstring). Calculator-on eval
# and rollout configs record it, so their results from an older calculator no longer match; calculator-off configs
# never call the calculator and do not record it. v2: angles are carried in degrees (before: `X°` -> radians).
CALC_SEMANTICS = "deg-angles-v2"

# Result formatting (what is injected after `=`). Long results made the model re-derive them by hand, so:
#  - integers are always exact;
#  - an exact terminating decimal is shown exactly if it has at most EXACT_MAX_SIG_DIGITS significant digits
#    (sums and differences of the benchmark's 2-decimal inputs, `5453.8225`);
#  - everything else is rounded to RESULT_SIG_DIGITS significant digits, but never fewer than
#    RESULT_MIN_DECIMALS decimal places (keeps absolute error <= 5e-4 mm, far inside the verifier's 0.01 mm /
#    0.05 deg tolerances) and never more than RESULT_MAX_DECIMALS (smaller magnitudes print as 0);
#  - always fixed-point notation, trailing zeros stripped.
RESULT_SIG_DIGITS = 7
RESULT_MIN_DECIMALS = 3
RESULT_MAX_DECIMALS = 12
EXACT_MAX_SIG_DIGITS = 10

# Characters immediately before '=' that indicate comparison or compound assignment
_FORBIDDEN_BEFORE_EQ = frozenset("!<>=+-*/:%&|^~")

# Strict characters allowed immediately before an expression starts (no whitespace)
_DELIMITER_BEFORE_EXPR = frozenset(":;=$€£¥\"'`«»—–•·")

# Whitelisted constants and functions
_ALLOWED_CONSTANTS: Dict[str, float] = {
    "pi": math.pi,
}

# Map function name -> (min_args, max_args) where max_args=None means variadic (>= min_args)
_ALLOWED_FUNCS: Dict[str, Tuple[int, Optional[int]]] = {
    "sqrt": (1, 1),
    "abs": (1, 1),
    "sin": (1, 1),
    "cos": (1, 1),
    "tan": (1, 1),
    "asin": (1, 1),
    "acos": (1, 1),
    "atan": (1, 1),
    "atan2": (2, 2),
    "deg": (1, 1),
    "rad": (1, 1),
    "sind": (1, 1),
    "cosd": (1, 1),
    "tand": (1, 1),
    "asind": (1, 1),
    "acosd": (1, 1),
    "atand": (1, 1),
    "atan2d": (2, 2),
    "min": (2, 16),
    "max": (2, 16),
    "aabb_gap": (4, 4),
    "rot_extent": (3, 3),
}

# Tokenizer (COMMA is its own token so multi-arg function calls never collide with thousands commas)
_TOKEN_RE = re.compile(
    r"(?P<DOUBLE_NL>[ \t\r]*\n[ \t\r]*\n[ \t\r\n]*)"
    r"|(?P<WS>[ \t\r]+|\n)"
    r"|(?P<OP>\*\*|[+\-*/^])"
    r"|(?P<LPAREN>\()"
    r"|(?P<RPAREN>\))"
    r"|(?P<COMMA>,)"
    r"|(?P<DEG>°)"
    r"|(?P<NUM>\d+(?:\.\d+)?)"
    r"|(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<OTHER>.)"
)

# Simple LaTeX & Unicode normalizations (applied only to the bounded lookback window)
_LATEX_TIMES_RE = re.compile(r"\\times(?![A-Za-z])")
_LATEX_CDOT_RE = re.compile(r"\\cdot(?![A-Za-z])")
_LATEX_DIV_RE = re.compile(r"\\div(?![A-Za-z])")
_LATEX_PI_RE = re.compile(r"\\pi(?![A-Za-z])")
_LATEX_SQRT_RE = re.compile(r"\\sqrt\s*\{([^{}]+)\}")
_UNICODE_SQRT_NUM_RE = re.compile(r"√\s*(\d+(?:\.\d+)?)")
_UNICODE_SQRT_PAREN_RE = re.compile(r"√\s*\(")
_LATEX_CIRC_RE = re.compile(r"\^\s*(?:\{\s*\\circ\s*\}|\\circ(?![A-Za-z]))")

# Internal postfix-degree wrapper emitted by `_prepare_ast_source` for `X°` (never accepted from user text)
_DEG_WRAP = "_deg_"
# `sin(X°)` etc. are dispatched to the exact-snapping degree variants
_DEG_TRIG = {"sin": "sind", "cos": "cosd", "tan": "tand"}

_NumericVal = Union[Fraction, Decimal, float]


@dataclass(frozen=True)
class _Angle:
    """A value made by a postfix degree sign (`X°`), carried in degrees. Only the operations in the module
    docstring accept it; everything else refuses (None), so a plain-number consumer never sees it."""

    deg: _NumericVal


_Val = Union[_NumericVal, _Angle]


@dataclass(frozen=True)
class _Tok:
    kind: str
    text: str
    start: int
    end: int


def _normalize_window(window: str) -> str:
    """Normalize Unicode math operators and simple LaTeX ops within a bounded window."""
    s = (
        window.replace("×", "*")
        .replace("·", "*")
        .replace("⋅", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("π", "pi")
        .replace("º", "°")
    )
    if "\\" in s:
        s = _LATEX_TIMES_RE.sub("*", s)
        s = _LATEX_CDOT_RE.sub("*", s)
        s = _LATEX_DIV_RE.sub("/", s)
        s = _LATEX_PI_RE.sub("pi", s)
        s = _LATEX_CIRC_RE.sub("°", s)
        for _ in range(4):
            s_new = _LATEX_SQRT_RE.sub(r"sqrt(\1)", s)
            if s_new == s:
                break
            s = s_new
    if "√" in s:
        s = _UNICODE_SQRT_PAREN_RE.sub("sqrt(", s)
        s = _UNICODE_SQRT_NUM_RE.sub(r"sqrt(\1)", s)
    return s


def _tokenize(window: str) -> List[_Tok]:
    return [
        _Tok(m.lastgroup or "OTHER", m.group(0), m.start(), m.end())
        for m in _TOKEN_RE.finditer(window)
    ]


def _prev_non_ws(tokens: List[_Tok], idx: int) -> Tuple[int, bool, bool]:
    """Find previous non-WS token before `idx`.
    Returns `(prev_idx, has_double_nl, directly_adjacent)`.
    """
    has_dnl = False
    j = idx - 1
    while j >= 0:
        k = tokens[j].kind
        if k == "DOUBLE_NL":
            has_dnl = True
            j -= 1
            continue
        if k == "WS":
            j -= 1
            continue
        adj = (j == idx - 1) and (tokens[j].end == tokens[idx].start)
        return j, has_dnl, adj
    return -1, has_dnl, False


def extract_candidate_expr(prefix_text: str) -> Optional[str]:
    """Extract the active numeric/geometry expression immediately preceding the trailing '='.

    Returns None if no valid, closed numeric/geometry expression ends at '='.
    """
    if not prefix_text:
        return None
    s = prefix_text.rstrip(" \t")
    if not s.endswith("="):
        return None
    if len(s) >= 2 and s[-2] in _FORBIDDEN_BEFORE_EQ:
        return None

    lhs = s[:-1]
    if not lhs or not lhs.strip():
        return None

    window = _normalize_window(lhs[-MAX_LOOKBACK_CHARS:])
    tokens = _tokenize(window)
    if not tokens:
        return None

    last_idx = len(tokens) - 1
    while last_idx >= 0 and tokens[last_idx].kind in ("WS", "DOUBLE_NL"):
        last_idx -= 1
    if last_idx < 0:
        return None

    last_tok = tokens[last_idx]
    if last_tok.kind == "NUM":
        paren_depth = 0
        state = "BEFORE_ATOM"
    elif last_tok.kind == "RPAREN":
        paren_depth = 1
        state = "BEFORE_OP"
    elif last_tok.kind == "IDENT" and last_tok.text in _ALLOWED_CONSTANTS:
        paren_depth = 0
        state = "BEFORE_ATOM"
    elif last_tok.kind == "DEG":
        paren_depth = 0
        state = "BEFORE_DEG"
    else:
        return None

    cur_idx = last_idx
    start_idx = last_idx

    while True:
        prev_idx, has_dnl, adj = _prev_non_ws(tokens, cur_idx)
        cur_tok = tokens[cur_idx]

        if prev_idx < 0 or has_dnl:
            if state == "BEFORE_ATOM":
                if paren_depth == 0:
                    start_idx = cur_idx
                    break
                return None
            # state == "BEFORE_OP": valid at boundary only for attached unary +/-
            if (
                cur_tok.kind == "OP"
                and cur_tok.text in ("+", "-")
                and paren_depth == 0
                and cur_idx + 1 < len(tokens)
                and tokens[cur_idx + 1].kind in ("NUM", "LPAREN", "IDENT")
                and cur_tok.end == tokens[cur_idx + 1].start
            ):
                start_idx = cur_idx
                break
            return None

        prev_tok = tokens[prev_idx]

        if state == "BEFORE_ATOM":
            if adj:
                if prev_tok.kind == "IDENT":
                    if cur_tok.kind == "LPAREN" and prev_tok.text in _ALLOWED_FUNCS:
                        cur_idx = prev_idx
                        start_idx = cur_idx
                        state = "BEFORE_ATOM"
                        continue
                    return None
                if prev_tok.kind == "OTHER":
                    if prev_tok.text in _DELIMITER_BEFORE_EXPR and paren_depth == 0:
                        start_idx = cur_idx
                        break
                    return None
                if prev_tok.kind in ("NUM", "RPAREN", "DEG"):
                    return None

            if prev_tok.kind == "OP":
                cur_idx = prev_idx
                start_idx = cur_idx
                state = "BEFORE_OP"
                continue

            if prev_tok.kind == "COMMA":
                if paren_depth > 0:
                    cur_idx = prev_idx
                    start_idx = cur_idx
                    state = "BEFORE_OP"
                    continue
                # Comma outside parens: prose separator (e.g. "Next, 3 + 4 =") if not attached to NUM
                if not adj:
                    start_idx = cur_idx
                    break
                return None

            if prev_tok.kind == "LPAREN":
                if paren_depth > 0:
                    paren_depth -= 1
                    cur_idx = prev_idx
                    start_idx = cur_idx
                    state = "BEFORE_ATOM"
                    continue
                return None

            # Whitespace-separated prose boundary
            if paren_depth == 0:
                start_idx = cur_idx
                break
            return None

        elif state == "BEFORE_DEG":
            # Postfix degree sign: must be glued to a number (`36.41°`) or a closing paren (`(30+15)°`)
            if not adj:
                return None
            if prev_tok.kind == "NUM":
                cur_idx = prev_idx
                start_idx = cur_idx
                state = "BEFORE_ATOM"
                continue
            if prev_tok.kind == "RPAREN":
                paren_depth += 1
                cur_idx = prev_idx
                start_idx = cur_idx
                state = "BEFORE_OP"
                continue
            return None

        else:  # state == "BEFORE_OP"
            if prev_tok.kind == "DEG":
                cur_idx = prev_idx
                start_idx = cur_idx
                state = "BEFORE_DEG"
                continue

            if prev_tok.kind == "NUM":
                cur_idx = prev_idx
                start_idx = cur_idx
                state = "BEFORE_ATOM"
                continue

            if prev_tok.kind == "IDENT" and prev_tok.text in _ALLOWED_CONSTANTS:
                cur_idx = prev_idx
                start_idx = cur_idx
                state = "BEFORE_ATOM"
                continue

            if prev_tok.kind == "RPAREN":
                paren_depth += 1
                cur_idx = prev_idx
                start_idx = cur_idx
                state = "BEFORE_OP"
                continue

            # Unary +/- (e.g. `-5`, `(-5)`, `2 * -3`, `aabb_gap(-5, 0, 2, 4)`)
            if cur_tok.kind == "OP" and cur_tok.text in ("+", "-"):
                if prev_tok.kind == "LPAREN":
                    if paren_depth > 0:
                        paren_depth -= 1
                        cur_idx = prev_idx
                        start_idx = cur_idx
                        state = "BEFORE_ATOM"
                        continue
                    if (
                        cur_idx + 1 < len(tokens)
                        and cur_tok.end == tokens[cur_idx + 1].start
                    ):
                        start_idx = cur_idx
                        break
                    return None
                if prev_tok.kind == "COMMA" and paren_depth > 0:
                    cur_idx = prev_idx
                    start_idx = cur_idx
                    state = "BEFORE_OP"
                    continue
                if prev_tok.kind == "OP":
                    cur_idx = prev_idx
                    start_idx = cur_idx
                    state = "BEFORE_OP"
                    continue

                is_attached_right = (
                    cur_idx + 1 < len(tokens)
                    and tokens[cur_idx + 1].kind in ("NUM", "LPAREN", "IDENT")
                    and cur_tok.end == tokens[cur_idx + 1].start
                )
                prev_is_boundary = (not adj) or (
                    prev_tok.kind == "OTHER" and prev_tok.text in _DELIMITER_BEFORE_EXPR
                )
                if is_attached_right and prev_is_boundary and paren_depth == 0:
                    start_idx = cur_idx
                    break

            return None

    if paren_depth != 0:
        return None

    raw_expr = window[tokens[start_idx].start : tokens[last_idx].end].strip()
    return raw_expr if raw_expr else None


# =============================================================================
# SAFE AST EVALUATOR (EXACT RATIONALS + IEEE-754 FLOAT64 TRIG / AABB HELPERS)
# =============================================================================


def _check_input_digits(raw_num: str) -> bool:
    digits_only = raw_num.replace(".", "")
    return len(digits_only) <= MAX_INPUT_DIGITS


def _prepare_ast_source(raw_expr: str) -> Optional[str]:
    """Normalize operators, reject overly long/deeply nested inputs, and validate numeric literals."""
    if not raw_expr or len(raw_expr) > MAX_EXPR_CHARS:
        return None
    norm = _normalize_window(raw_expr)
    tokens = _tokenize(norm)
    if not tokens:
        return None
    parts: List[str] = []
    paren_depth = 0
    open_stack: List[int] = []  # `parts` index of each unclosed "("
    last_atom: Optional[int] = None  # `parts` index where the previous token's atom starts (for postfix `°`)
    for tok in tokens:
        atom_start, last_atom = last_atom, None
        if tok.kind == "LPAREN":
            paren_depth += 1
            if paren_depth > MAX_AST_DEPTH:
                return None
            open_stack.append(len(parts))
            parts.append("(")
        elif tok.kind == "RPAREN":
            paren_depth -= 1
            if paren_depth < 0:
                return None
            last_atom = open_stack.pop()
            parts.append(")")
        elif tok.kind == "NUM":
            if not _check_input_digits(tok.text):
                return None
            last_atom = len(parts)
            parts.append(tok.text)
        elif tok.kind == "DEG":
            # `X°` -> `_deg_(X)`; only directly after a number or `)`; `°°`, bare `°`, `cos(30)°` rejected
            if atom_start is None:
                return None
            if atom_start > 0 and parts[atom_start - 1] in _ALLOWED_FUNCS:
                return None
            parts.insert(atom_start, _DEG_WRAP + "(")
            parts.append(")")
        elif tok.kind == "IDENT" and tok.text == _DEG_WRAP:
            return None
        elif tok.kind in ("WS", "DOUBLE_NL"):
            parts.append(" ")
        elif tok.kind == "OP" and tok.text == "^":
            parts.append("**")
        else:
            parts.append(tok.text)
    if paren_depth != 0:
        return None
    src = "".join(parts).strip()
    return src if src and len(src) <= MAX_EXPR_CHARS else None


@lru_cache(maxsize=2048)
def _parse_expr_cached(raw_expr: str) -> Optional[Tuple[str, ast.AST, bool]]:
    """Parse and cache `(normalized_src, ast_tree, has_computation)`."""
    src = _prepare_ast_source(raw_expr)
    if not src:
        return None
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError:
        return None
    return src, tree, _has_computation(tree)


def _to_float(val: _NumericVal) -> Optional[float]:
    try:
        f = float(val)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


def _to_decimal(val: _NumericVal) -> Optional[Decimal]:
    if isinstance(val, Decimal):
        return val if val.is_finite() else None
    if isinstance(val, Fraction):
        with localcontext() as ctx:
            ctx.prec = 64
            return Decimal(val.numerator) / Decimal(val.denominator)
    if not math.isfinite(val):
        return None
    return Decimal(str(val))


def _snap_trig_deg(deg_val: float) -> Tuple[float, float]:
    """Return `(sin(deg), cos(deg))` with exact snapping on multiples of 90 degrees."""
    rem = deg_val % 360.0
    if abs(rem - 0.0) < 1e-12 or abs(rem - 360.0) < 1e-12:
        return 0.0, 1.0
    if abs(rem - 90.0) < 1e-12:
        return 1.0, 0.0
    if abs(rem - 180.0) < 1e-12:
        return 0.0, -1.0
    if abs(rem - 270.0) < 1e-12:
        return -1.0, 0.0
    rad_val = math.radians(deg_val)
    return math.sin(rad_val), math.cos(rad_val)


def _safe_sqrt(val: _NumericVal) -> Optional[_NumericVal]:
    if isinstance(val, Fraction):
        if val < 0:
            return None
        if val == 0:
            return Fraction(0)
        sn = math.isqrt(val.numerator)
        sd = math.isqrt(val.denominator)
        if sn * sn == val.numerator and sd * sd == val.denominator:
            return Fraction(sn, sd)
        with localcontext() as ctx:
            ctx.prec = 64
            d = Decimal(val.numerator) / Decimal(val.denominator)
            return d.sqrt()
    if isinstance(val, Decimal):
        if val < 0:
            return None
        if val == 0:
            return Decimal(0)
        with localcontext() as ctx:
            ctx.prec = 64
            return val.sqrt()
    if val < 0:
        return None
    res = math.sqrt(val)
    return res if math.isfinite(res) else None


def _safe_pow(base: _NumericVal, exp: _NumericVal) -> Optional[_NumericVal]:
    if isinstance(exp, Fraction) and exp == Fraction(1, 2):
        return _safe_sqrt(base)

    if isinstance(base, Fraction) and isinstance(exp, Fraction) and exp.denominator == 1:
        e_int = exp.numerator
        if abs(e_int) > MAX_EXPONENT_ABS:
            if base in (Fraction(0), Fraction(1), Fraction(-1)):
                if base == 0 and e_int < 0:
                    return None
                return base ** e_int
            return None
        if base == 0:
            if e_int < 0:
                return None
            return Fraction(1) if e_int == 0 else Fraction(0)
        abs_e = abs(e_int)
        num_abs = abs(base.numerator)
        den_abs = base.denominator
        if num_abs > 1 and abs_e * math.log10(num_abs) > MAX_OUTPUT_DIGITS:
            return None
        if den_abs > 1 and abs_e * math.log10(den_abs) > MAX_OUTPUT_DIGITS:
            return None
        return base ** e_int

    fb = _to_float(base)
    fe = _to_float(exp)
    if fb is None or fe is None:
        return None
    if abs(fe) > MAX_EXPONENT_ABS:
        return None
    if fb == 0.0:
        if fe < 0.0:
            return None
        return 1.0 if fe == 0.0 else 0.0
    if fb < 0.0:
        if fe != round(fe):
            return None
        e_int = int(round(fe))
        if abs(fb) > 1.0 and abs(e_int) * math.log10(abs(fb)) > MAX_OUTPUT_DIGITS:
            return None
        try:
            res = math.pow(fb, e_int)
        except (ValueError, OverflowError):
            return None
        return res if math.isfinite(res) else None
    if abs(fe * math.log10(fb)) > MAX_OUTPUT_DIGITS:
        return None
    try:
        res = math.pow(fb, fe)
    except (ValueError, OverflowError):
        return None
    return res if math.isfinite(res) else None


def _eval_func(name: str, args: Sequence[_NumericVal]) -> Optional[_NumericVal]:
    if name == "sqrt":
        return _safe_sqrt(args[0])
    if name == "abs":
        v = args[0]
        return abs(v)
    if name in ("min", "max"):
        f_args = [_to_float(a) for a in args]
        if any(x is None for x in f_args):
            return None
        # Preserve exact type when all are Fractions
        if all(isinstance(a, Fraction) for a in args):
            return min(args) if name == "min" else max(args)  # type: ignore[type-var]
        vals = [x for x in f_args if x is not None]
        return min(vals) if name == "min" else max(vals)

    f_args = [_to_float(a) for a in args]
    if any(x is None for x in f_args):
        return None
    xs = [x for x in f_args if x is not None]

    if name == "sin":
        return math.sin(xs[0])
    if name == "cos":
        return math.cos(xs[0])
    if name == "tan":
        c = math.cos(xs[0])
        if abs(c) < 1e-12:
            return None
        return math.sin(xs[0]) / c
    if name == "asin":
        x = xs[0]
        if x < -1.0 - 1e-12 or x > 1.0 + 1e-12:
            return None
        return math.asin(max(-1.0, min(1.0, x)))
    if name == "acos":
        x = xs[0]
        if x < -1.0 - 1e-12 or x > 1.0 + 1e-12:
            return None
        return math.acos(max(-1.0, min(1.0, x)))
    if name == "atan":
        return math.atan(xs[0])
    if name == "atan2":
        if xs[0] == 0.0 and xs[1] == 0.0:
            return 0.0
        return math.atan2(xs[0], xs[1])
    if name == "deg":
        return math.degrees(xs[0])
    if name == "rad":
        return math.radians(xs[0])
    if name == "sind":
        s_val, _ = _snap_trig_deg(xs[0])
        return s_val
    if name == "cosd":
        _, c_val = _snap_trig_deg(xs[0])
        return c_val
    if name == "tand":
        s_val, c_val = _snap_trig_deg(xs[0])
        if abs(c_val) < 1e-12:
            return None
        return s_val / c_val
    if name == "asind":
        x = xs[0]
        if x < -1.0 - 1e-12 or x > 1.0 + 1e-12:
            return None
        return math.degrees(math.asin(max(-1.0, min(1.0, x))))
    if name == "acosd":
        x = xs[0]
        if x < -1.0 - 1e-12 or x > 1.0 + 1e-12:
            return None
        return math.degrees(math.acos(max(-1.0, min(1.0, x))))
    if name == "atand":
        return math.degrees(math.atan(xs[0]))
    if name == "atan2d":
        if xs[0] == 0.0 and xs[1] == 0.0:
            return 0.0
        return math.degrees(math.atan2(xs[0], xs[1]))
    if name == "aabb_gap":
        a_min, a_max, b_min, b_max = xs
        if a_min > a_max + 1e-12 or b_min > b_max + 1e-12:
            return None
        return max(b_min - a_max, a_min - b_max)
    if name == "rot_extent":
        L, W, deg_val = xs
        if L < 0.0 or W < 0.0:
            return None
        s_val, c_val = _snap_trig_deg(deg_val)
        return L * abs(c_val) + W * abs(s_val)

    return None


def _arith(op: ast.operator, left: _NumericVal, right: _NumericVal) -> Optional[_NumericVal]:
    """`left <op> right` on plain numbers (exact rationals where possible)."""
    if isinstance(op, ast.Pow):
        return _safe_pow(left, right)

    if isinstance(left, Fraction) and isinstance(right, Fraction):
        if isinstance(op, ast.Add):
            return left + right
        if isinstance(op, ast.Sub):
            return left - right
        if isinstance(op, ast.Mult):
            if (
                abs(left.numerator) > 1
                and abs(right.numerator) > 1
                and (left.numerator.bit_length() + right.numerator.bit_length())
                > MAX_OUTPUT_DIGITS * 4
            ):
                return None
            return left * right
        if isinstance(op, ast.Div):
            if right == 0:
                return None
            return left / right
        return None

    if isinstance(left, float) or isinstance(right, float):
        fl = _to_float(left)
        fr = _to_float(right)
        if fl is None or fr is None:
            return None
        if isinstance(op, ast.Add):
            res = fl + fr
        elif isinstance(op, ast.Sub):
            res = fl - fr
        elif isinstance(op, ast.Mult):
            res = fl * fr
        elif isinstance(op, ast.Div):
            if fr == 0.0:
                return None
            res = fl / fr
        else:
            return None
        return res if math.isfinite(res) else None

    # Decimal path (e.g. from irrational sqrt)
    dl = _to_decimal(left)
    dr = _to_decimal(right)
    if dl is None or dr is None:
        return None
    with localcontext() as ctx:
        ctx.prec = 64
        try:
            if isinstance(op, ast.Add):
                res_d = dl + dr
            elif isinstance(op, ast.Sub):
                res_d = dl - dr
            elif isinstance(op, ast.Mult):
                res_d = dl * dr
            elif isinstance(op, ast.Div):
                if dr == 0:
                    return None
                res_d = dl / dr
            else:
                return None
        except (InvalidOperation, OverflowError, ZeroDivisionError):
            return None
    return res_d if res_d.is_finite() else None


def _angle_binop(op: ast.operator, left: _Val, right: _Val) -> Optional[_Val]:
    """A binary operation with at least one angle operand (degrees; see the module docstring), or None."""
    la, ra = isinstance(left, _Angle), isinstance(right, _Angle)
    lv = left.deg if isinstance(left, _Angle) else left
    rv = right.deg if isinstance(right, _Angle) else right
    if isinstance(op, (ast.Add, ast.Sub)):
        if not (la and ra):  # angle +/- plain number: ambiguous
            return None
    elif isinstance(op, ast.Mult):
        if la and ra:
            return None
    elif isinstance(op, ast.Div):
        if la and ra:  # a ratio of two angles is a plain number
            return _arith(op, lv, rv)
        if not la:  # plain / angle
            return None
    else:  # `^`/`**` and anything else
        return None
    res = _arith(op, lv, rv)
    return None if res is None else _Angle(res)


def _eval_angle_func(name: str, args: Sequence[_Val]) -> Optional[_Val]:
    """A whitelisted function with at least one angle argument, or None if that use is not defined."""
    if not all(isinstance(a, _Angle) for a in args):
        return None
    degs = [a.deg for a in args if isinstance(a, _Angle)]
    if name in _DEG_TRIG and len(degs) == 1:  # `sin(A)` == `sind(degrees)`: a plain number
        return _eval_func(_DEG_TRIG[name], degs)
    if name in ("abs", "min", "max"):
        res = _eval_func(name, degs)
        return None if res is None else _Angle(res)
    return None


def _eval_ast_node(
    node: ast.AST,
    src: str,
    counter: List[int],
    depth: int,
    env: Optional[Mapping[str, float]] = None,
) -> Optional[_Val]:
    """Strictly whitelisted recursive AST evaluator (an `_Angle` for degree-marked values)."""
    counter[0] += 1
    if counter[0] > MAX_AST_NODES or depth > MAX_AST_DEPTH:
        return None

    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, src, counter, depth + 1, env)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            return None
        if isinstance(node.value, int):
            return Fraction(node.value)
        if node.col_offset is not None and node.end_col_offset is not None:
            lit = src[node.col_offset : node.end_col_offset].strip()
            try:
                return Fraction(Decimal(lit))
            except (InvalidOperation, ValueError):
                return None
        return Fraction(str(node.value))

    if isinstance(node, ast.Name):
        ident = node.id
        if ident in _ALLOWED_CONSTANTS:
            return _ALLOWED_CONSTANTS[ident]
        if env is not None and ident in env:
            val = env[ident]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return None
            if not math.isfinite(float(val)):
                return None
            return float(val)
        return None

    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast_node(node.operand, src, counter, depth + 1, env)
        if operand is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return _Angle(-operand.deg) if isinstance(operand, _Angle) else -operand
        return None

    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left, src, counter, depth + 1, env)
        right = _eval_ast_node(node.right, src, counter, depth + 1, env)
        if left is None or right is None:
            return None
        if isinstance(left, _Angle) or isinstance(right, _Angle):
            return _angle_binop(node.op, left, right)
        return _arith(node.op, left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or len(node.keywords) != 0:
            return None
        fname = node.func.id
        if fname == _DEG_WRAP:  # postfix `X°` -> an angle in degrees (`(30°)°` is refused)
            if len(node.args) != 1:
                return None
            ev = _eval_ast_node(node.args[0], src, counter, depth + 1, env)
            return None if ev is None or isinstance(ev, _Angle) else _Angle(ev)
        spec = _ALLOWED_FUNCS.get(fname)
        if spec is None:
            return None
        min_a, max_a = spec
        n_args = len(node.args)
        if n_args < min_a or (max_a is not None and n_args > max_a):
            return None
        eval_args: List[_Val] = []
        for a in node.args:
            ev = _eval_ast_node(a, src, counter, depth + 1, env)
            if ev is None:
                return None
            eval_args.append(ev)
        if any(isinstance(a, _Angle) for a in eval_args):
            # `sin(X°)` -> `sind(X)` (exact snapping at multiples of 90 degrees, identical to `sind`)
            return _eval_angle_func(fname, eval_args)
        return _eval_func(fname, eval_args)  # type: ignore[arg-type]

    return None


def _has_computation(tree: ast.AST) -> bool:
    """Require at least one binary operator or whitelisted function call."""
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp):
            return True
        # A bare `30°` (internal `_deg_` wrapper) is a unit annotation, not a computation
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id == _DEG_WRAP):
            return True
    return False


def _is_terminating_denom(q: int) -> Tuple[bool, int]:
    n2 = 0
    while q % 2 == 0:
        q //= 2
        n2 += 1
    n5 = 0
    while q % 5 == 0:
        q //= 5
        n5 += 1
    return (q == 1), max(n2, n5)


def _format_decimal_clean(d: Decimal, max_places: Optional[int] = None) -> Optional[str]:
    if not d.is_finite():
        return None
    if d != 0 and d.adjusted() >= MAX_OUTPUT_DIGITS:
        return None
    if max_places is not None:
        q = Decimal(10) ** (-max_places)
        with localcontext() as ctx:
            ctx.prec = max(64, MAX_OUTPUT_DIGITS + 16)
            try:
                d = d.quantize(q)
            except InvalidOperation:
                return None
    if d == 0:
        return "0"
    s = format(d, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s == "-0":
        s = "0"
    if len(s.lstrip("-").replace(".", "")) > MAX_OUTPUT_DIGITS:
        return None
    return s


def _sig_digits(s: str) -> int:
    """Significant digits of a plain fixed-point decimal string (`-0.00120` -> 2 after stripping)."""
    digits = s.lstrip("-").replace(".", "").lstrip("0")
    return len(digits.rstrip("0")) if "." in s else len(digits)


def _format_rounded(d: Decimal) -> Optional[str]:
    """`d` rounded to RESULT_SIG_DIGITS significant digits (within the decimal-place bounds), fixed-point."""
    if not d.is_finite():
        return None
    if d == 0:
        return "0"
    places = RESULT_SIG_DIGITS - 1 - d.adjusted()
    places = min(max(places, RESULT_MIN_DECIMALS), RESULT_MAX_DECIMALS)
    return _format_decimal_clean(d, max_places=places)


def _format_result(val: _NumericVal) -> Optional[str]:
    if isinstance(val, Fraction):
        if val.denominator == 1:
            s = str(val.numerator)
            return s if len(s.lstrip("-")) <= MAX_OUTPUT_DIGITS else None
        int_digits = len(str(abs(val.numerator) // val.denominator))
        if int_digits > MAX_OUTPUT_DIGITS:
            return None
        is_term, places = _is_terminating_denom(val.denominator)
        with localcontext() as ctx:
            ctx.prec = max(64, int_digits + MAX_TERMINATING_DEC_PLACES + 12)
            d = Decimal(val.numerator) / Decimal(val.denominator)
        if is_term and places <= MAX_TERMINATING_DEC_PLACES:
            exact = _format_decimal_clean(d, max_places=None)
            if exact is not None and _sig_digits(exact) <= EXACT_MAX_SIG_DIGITS:
                return exact
        return _format_rounded(d)

    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        if abs(val) < 1e-12:
            return "0"
        nearest = round(val)
        if abs(val - nearest) < 1e-11 and abs(nearest) < 10**15:
            return str(int(nearest))
        return _format_rounded(Decimal(repr(val)))

    # Decimal (irrational sqrt path)
    if not val.is_finite():
        return None
    nearest_d = val.to_integral_value()
    if abs(val - nearest_d) < Decimal("1e-24"):
        s = format(nearest_d, "f").split(".")[0]
        if s == "-0":
            s = "0"
        return s if len(s.lstrip("-")) <= MAX_OUTPUT_DIGITS else None
    return _format_rounded(val)


def eval_expr_str(raw_expr: str) -> Optional[str]:
    """Safely parse and evaluate a standalone numeric/geometry expression (no variables).

    Returns clean formatted result string, or None if invalid/unsafe/bare constant.
    """
    parsed = _parse_expr_cached(raw_expr)
    if parsed is None:
        return None
    src, tree, has_comp = parsed
    if not has_comp:
        return None
    val = _eval_ast_node(tree, src, counter=[0], depth=0, env=None)
    if val is None:
        return None
    return _format_result(val.deg if isinstance(val, _Angle) else val)  # an angle result is given in degrees


def eval_parametric_expr(
    raw_expr: Union[str, int, float],
    env: Mapping[str, float],
) -> Optional[float]:
    """Safely evaluate a parametric expression (or numeric literal) under slider `env`.

    Allows bare constants and parameter names (e.g. `0`, `W`, `W - wall - clr`).
    Returns finite `float`, or `None` if invalid/unsafe/undefined variable.
    """
    if isinstance(raw_expr, bool):
        return None
    if isinstance(raw_expr, (int, float)):
        f = float(raw_expr)
        return f if math.isfinite(f) else None
    if not isinstance(raw_expr, str):
        return None
    s = raw_expr.strip()
    if s in env:
        v = env[s]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        f = float(v)
        return f if math.isfinite(f) else None
    if s == "0":
        return 0.0
    parsed = _parse_expr_cached(s)
    if parsed is None:
        return None
    src, tree, _ = parsed
    val = _eval_ast_node(tree, src, counter=[0], depth=0, env=env)
    if val is None:
        return None
    return _to_float(val.deg if isinstance(val, _Angle) else val)  # an angle result is given in degrees


def extract_and_eval_expr(prefix_text: str) -> Optional[Tuple[str, str, float]]:
    """Extract and evaluate the active numeric/geometry expression ending at '=' in `prefix_text`.

    Returns `(expr_str, result_str, latency_ms)` or `None`.
    """
    t0 = time.perf_counter()
    expr_str = extract_candidate_expr(prefix_text)
    if expr_str is None:
        return None
    result_str = eval_expr_str(expr_str)
    if result_str is None:
        return None
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return expr_str, result_str, latency_ms
