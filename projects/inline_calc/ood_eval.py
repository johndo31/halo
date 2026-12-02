"""Out-of-distribution test sets for the inline calculator: `rephrased` and `gsm8k`.

- `rephrased`: geo_bench test-split problems (stackup and trig3d long chains) with their numbers, gold answers and
  verifier metadata unchanged, re-rendered with wording and layout the training generator never produces.
- `gsm8k`: a fixed subset of the public GSM8K test split (openai/gsm8k, config `main`, MIT), loaded from the Hub at
  eval time, graded by exact numeric match of the single `<answer>` after the thinking.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from geo_bench import (
    _ANSWER_INSTRUCTION,
    _BOXED_RE,
    _fmt_num,
    _split_bucket,
    VerifyResult,
    extract_answer_block,
    generate_tier,
    verify_prediction,
)

TEST_SETS: Tuple[str, ...] = ("geo", "rephrased", "gsm8k")
ANSWER_INSTRUCTION = _ANSWER_INSTRUCTION  # the benchmark's own answer-tag instruction, kept verbatim

REPHRASED_TIERS: Tuple[str, ...] = ("stackup", "trig3d")
DEFAULT_REPHRASED_PER_TIER = 15
# Only the long-chain subtypes keep their inputs in `verifier_meta`; the short single-formula ones are skipped.
REPHRASED_SUBTYPES: Tuple[str, ...] = ("axial_stack", "chain_dimension", "hole_groups", "rotated_part_clearance",
                                       "bolt_circle_chain", "planar_linkage", "rotated_3d_distance")

GSM8K_TIER = "gsm8k"
GSM8K_REPO = "openai/gsm8k"
GSM8K_CONFIG = "main"
GSM8K_SPLIT = "test"
GSM8K_LICENSE = "MIT"
GSM8K_URL = "https://huggingface.co/datasets/openai/gsm8k"
GSM8K_SUBSET_SEED = 8_000_017
GSM8K_TOL = 1e-6
DEFAULT_GSM8K_N = 100

DEFAULT_OOD_LIMIT: Dict[str, int] = {"rephrased": DEFAULT_REPHRASED_PER_TIER, "gsm8k": DEFAULT_GSM8K_N}

# One number as an answer: optional `=` or `$` in front, optional thousands commas, optional trailing period.
_GSM8K_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def ood_code_sha() -> str:
    """Digest of this module: part of an OOD run's config, so a renderer or loader change never mixes results."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


# =============================================================================
# Rephrased geo_bench problems
# =============================================================================


@dataclass(frozen=True)
class _Style:
    """How numbers and units are written: 2 decimals or trimmed, units after each value or once in a header."""

    trim: bool
    inline_units: bool

    def n(self, x: float) -> str:
        if isinstance(x, int) and not isinstance(x, bool):
            return str(x)
        return _fmt_num(float(x), 4) if self.trim else f"{float(x):.2f}"

    def mm(self, x: float) -> str:
        return f"{self.n(x)} mm" if self.inline_units else self.n(x)

    def tol(self, x: float, t: float) -> str:
        return f"{self.n(x)} ± {self.n(t)} mm" if self.inline_units else f"{self.n(x)} ± {self.n(t)}"

    def pm(self, t: float) -> str:
        return f"±{self.n(t)} mm" if self.inline_units else f"±{self.n(t)}"

    def deg(self, x: float) -> str:
        return f"{self.n(x)}°" if self.inline_units else self.n(x)

    def pt(self, *xs: float) -> str:
        body = "(" + ", ".join(self.n(x) for x in xs) + ")"
        return f"{body} mm" if self.inline_units else body


@dataclass(frozen=True)
class _Spec:
    subject: str
    givens: List[Tuple[str, str]]
    notes: List[str]
    ask: str  # a noun phrase: "the ..."


def _spec_axial_stack(inp: Mapping[str, Any], variant: str, s: _Style) -> _Spec:
    givens = [("Housing length, shoulder face to cover face", s.tol(inp["h"], inp["t_h"]))]
    for i, p in enumerate(inp["parts"], start=1):
        val = s.tol(p["nom"], p["tol"])
        if p["qty"] > 1:
            val = f"{p['qty']} pieces, each {val}"
        givens.append((f"Position {i} counted from the shoulder: {p['name']}", val))
    asks = {
        "nominal": "the end play when every dimension sits exactly at its nominal value",
        "min_worst": "the smallest end play possible when the housing length and every part take their least "
                     "favourable tolerance limits together (arithmetic worst case)",
        "max_worst": "the largest end play possible when the housing length and every part take the tolerance "
                     "limits that open the gap most (arithmetic worst case)",
        "min_rss": "the value left after subtracting the statistical root-sum-square tolerance from the nominal "
                   "end play, combining the housing length tolerance and the tolerance of every single piece (a "
                   "part fitted twice contributes twice) as independent contributors",
    }
    return _Spec(
        subject=f"axial build-up on a {inp['context']}",
        givens=givens,
        notes=["The listed parts sit end to end on the shaft, clamped between shoulder and cover; the axial room "
               "they leave unused is called the end play."],
        ask=asks[variant],
    )


def _spec_chain_dimension(inp: Mapping[str, Any], variant: str, s: _Style) -> _Spec:
    segs, tols = inp["segs"], inp["tols"]
    n, i, j = len(segs), inp["i"], inp["j"]
    givens = [("Number of holes", str(n)), ("Diameter of each hole", s.tol(inp["d"], inp["t_d"])),
              ("Overall strip length from its left end", s.tol(inp["length"], inp["t_len"]))]
    for k, seg in enumerate(segs):
        label = "Spacing, left end → hole 1" if k == 0 else f"Spacing, hole {k} → hole {k + 1}"
        givens.append((label, s.mm(seg) if inp["general"] else s.tol(seg, tols[k])))
    notes = ["The holes lie in one row along the strip and are numbered 1, 2, 3, ... starting at the left end.",
             "Every spacing is incremental: it is taken from the feature just before it."]
    if inp["general"]:
        notes.append(f"Spacings carry a general tolerance of {s.pm(tols[0])} each.")
    asks = {
        "nominal_between": f"the nominal centre distance from hole {i} to hole {j}",
        "max_between": f"the greatest centre distance from hole {i} to hole {j} that the spacing tolerances allow "
                       f"(worst case)",
        "min_between": f"the least centre distance from hole {i} to hole {j} that the spacing tolerances allow "
                       f"(worst case)",
        "min_edge": f"the least possible distance, in the worst case of the overall length and every spacing "
                    f"tolerance, from the centre of the last hole (hole {n}) to the right end of the strip",
        "min_web": f"the thinnest possible band of material between the rims of hole {i} and hole {j}, taking the "
                   f"worst case of both the spacing tolerances and the hole diameter tolerance",
    }
    return _Spec(subject="flat strip with one row of holes", givens=givens, notes=notes, ask=asks[variant])


def _spec_hole_groups(inp: Mapping[str, Any], variant: str, s: _Style) -> _Spec:
    n_a, n_b, i, k = inp["n_a"], inp["n_b"], inp["i"], inp["k"]
    givens = [
        ("Rail length", s.mm(inp["length"])),
        ("Origin", "X = 0 at the left end of the rail"),
        ("Pattern A, number of holes", str(n_a)),
        ("Pattern A, hole diameter", s.mm(inp["d_a"])),
        ("Pattern A, centre of A1 from the left end", s.mm(inp["a0"])),
        ("Pattern A, spacing between neighbouring centres", s.mm(inp["p_a"])),
        ("Pattern B, number of holes", str(n_b)),
        ("Pattern B, hole diameter", s.mm(inp["d_b"])),
        ("Pattern B, centre of B1", f"X = {s.mm(inp['xb1'])}"),
        (f"Pattern B, centre of B{n_b} from the right end", s.mm(inp["b0"])),
    ]
    asks = {
        "ab_web": f"the solid material separating the rim of hole A{n_a}, the last hole of pattern A, from the rim "
                  f"of hole B1",
        "b_kth_from_right": f"the gap from the right-hand end of the rail back to the centre of hole B{k}",
        "a_to_b": f"the spacing between the centres of holes A{i} and B{k}",
        "b_web": "the solid material between the rims of two neighbouring holes of pattern B",
    }
    return _Spec(
        subject="extruded rail with two hole patterns",
        givens=givens,
        notes=["Every hole sits on the centreline of the rail; within each pattern the holes are numbered from "
               "left to right (A1, A2, ...; B1, B2, ...).",
               "Pattern B is evenly spaced, but its spacing is not stated directly."],
        ask=asks[variant],
    )


def _spec_rotated_part_clearance(inp: Mapping[str, Any], variant: str, s: _Style) -> _Spec:
    notes = ["Before turning, each part's own axes line up with the global X and Y axes; angles are positive "
             "anticlockwise."]
    if variant == "pocket_min_clearance":
        givens = [
            ("Pocket, X range", f"0 to {s.mm(inp['pw'])}"),
            ("Pocket, Y range", f"0 to {s.mm(inp['ph'])}"),
            ("Part side along its own x-axis", s.mm(inp["l"])),
            ("Part side along its own y-axis", s.mm(inp["w"])),
            ("Part centre (X, Y)", s.pt(inp["cx"], inp["cy"])),
            ("Turn of the part about its centre", s.deg(inp["theta"])),
        ]
        notes.append("Approximate the turned part by its axis-aligned bounding box.")
        return _Spec("rectangular part turned inside a pocket", givens, notes,
                     "the smallest gap left between that bounding box and any one of the four pocket side walls")
    givens = []
    for m in (1, 2):
        givens += [
            (f"Part {m}, side along its own x-axis", s.mm(inp[f"l{m}"])),
            (f"Part {m}, side along its own y-axis", s.mm(inp[f"w{m}"])),
            (f"Part {m}, centre X (both centres lie on Y = 0)", s.mm(inp[f"c{m}"])),
            (f"Part {m}, turn about its centre", s.deg(inp[f"t{m}"])),
        ]
    notes.append("Approximate each turned part by its axis-aligned bounding box; part 1 is the left one.")
    return _Spec("two turned rectangular parts on one line", givens, notes,
                 "the clearance in the X direction between the two bounding boxes")


def _spec_bolt_circle_chain(inp: Mapping[str, Any], variant: str, s: _Style) -> _Spec:
    notes = ["Angles are taken from the positive X axis, positive anticlockwise.",
             "On every pitch circle the holes are evenly spaced and numbered anticlockwise, starting at hole 1."]
    if variant == "two_circle_ligament":
        givens = [
            ("Common centre of both pitch circles", s.pt(inp["cx"], inp["cy"])),
            ("Inner pitch circle diameter", s.mm(inp["bcd1"])),
            ("Inner pattern", f"{inp['n1']} holes, diameter {s.mm(inp['d1'])}"),
            ("Inner hole 1, angular position", s.deg(inp["a1"])),
            ("Outer pitch circle diameter", s.mm(inp["bcd2"])),
            ("Outer pattern", f"{inp['n2']} holes, diameter {s.mm(inp['d2'])}"),
            ("Outer hole 1, angular position", s.deg(inp["a2"])),
        ]
        return _Spec("flange with two concentric hole patterns", givens, notes,
                     f"the thickness of material separating the rim of inner hole {inp['i']} from the rim of outer "
                     f"hole {inp['j']}")
    givens = [
        ("Pitch circle diameter", s.mm(inp["bcd"])),
        ("Pitch circle centre", s.pt(inp["cx"], inp["cy"])),
        ("Bolt holes", f"{inp['n']} holes, diameter {s.mm(inp['d'])}"),
        ("Bolt hole 1, angular position", s.deg(inp["a0"])),
    ]
    k = inp["k"]
    if variant == "hole_to_dowel":
        givens += [("Dowel hole diameter", s.mm(inp["dp"])), ("Dowel hole centre", s.pt(inp["px"], inp["py"]))]
        return _Spec("flange with a bolt pattern and a dowel hole", givens, notes,
                     f"the thickness of material separating the rim of bolt hole {k} from the rim of the dowel hole")
    givens = [("Plate, X range", f"{s.n(inp['x0'])} to {s.mm(inp['x1'])}"),
              ("Plate, Y range", f"{s.n(inp['y0'])} to {s.mm(inp['y1'])}")] + givens
    return _Spec("rectangular plate with a bolt pattern", givens, notes,
                 f"the thinnest web between the rim of bolt hole {k} and whichever plate edge is closest to it")


def _spec_planar_linkage(inp: Mapping[str, Any], variant: str, s: _Style) -> _Spec:
    links, angles = inp["links"], inp["angles"]
    n = len(links)
    givens = [("Base pivot", s.pt(inp["bx"], inp["by"]))]
    givens += [(f"Link {m + 1} length", s.mm(v)) for m, v in enumerate(links)]
    givens.append(("Heading of link 1, from the +X axis", s.deg(angles[0])))
    givens += [(f"Joint {m + 1} turn, relative to link {m}", s.deg(angles[m])) for m in range(1, n)]
    notes = ["The links form one serial chain in a plane: link 1 starts at the base pivot and each further link "
             "starts where the previous one ends.",
             "All angles are positive anticlockwise; each joint turn is taken from the line of the link before it, "
             "while the heading of link 1 is absolute."]
    if variant == "tip_to_target":
        ask = (f"the straight-line distance between the free end of link {n} (the tool tip) and the fixed point "
               f"{s.pt(inp['tx'], inp['ty'])}")
    elif variant == "joint_clearance":
        where = ("joint 3 (the wrist, where link 2 ends)" if n == 3
                 else "the far end of link 2, where the tool flange sits")
        givens += [(f"Round housing radius, centred on {where}", s.mm(inp["rj"])),
                   ("Cylindrical post radius", s.mm(inp["r_obs"])),
                   ("Cylindrical post axis position", s.pt(inp["ox"], inp["oy"]))]
        ask = "the radial clearance between the round housing and the cylindrical post"
    else:
        ask = f"the {inp['axis']} coordinate of the tool tip at the free end of link 3"
    return _Spec(f"planar arm with {n} links", givens, notes, ask)


def _spec_rotated_3d_distance(inp: Mapping[str, Any], variant: str, s: _Style) -> _Spec:
    givens = [
        ("Stylus ball radius", s.mm(inp["r1"])),
        ("Stylus ball centre before the swing", s.pt(inp["x"], inp["y"], inp["z"])),
        ("Fixed ball radius", s.mm(inp["r2"])),
        ("Fixed ball centre", s.pt(inp["qx"], inp["qy"], inp["qz"])),
    ]
    if variant == "about_z":
        givens.append(("Swing axis", f"parallel to Z, passing through X = {s.n(inp['ax'])}, Y = {s.n(inp['ay'])}"))
        sign = ("Sign of the swing: right-hand rule around +Z, so a positive angle turns anticlockwise when viewed "
                "from above.")
    else:
        givens.append(("Swing axis", f"parallel to X, passing through Y = {s.n(inp['ay'])}, Z = {s.n(inp['az'])}"))
        sign = "Sign of the swing: right-hand rule around +X, so a positive angle carries the +Y direction toward +Z."
    givens.append(("Swing angle", s.deg(inp["theta"])))
    return _Spec("swinging probe arm near a fixed ball", givens,
                 [sign, "The arm is rigid and carries the stylus ball with it; the fixed ball does not move."],
                 "the closest surface-to-surface gap between the two balls once the swing is done")


_SPEC_BUILDERS: Dict[str, Callable[[Mapping[str, Any], str, _Style], _Spec]] = {
    "axial_stack": _spec_axial_stack,
    "chain_dimension": _spec_chain_dimension,
    "hole_groups": _spec_hole_groups,
    "rotated_part_clearance": _spec_rotated_part_clearance,
    "bolt_circle_chain": _spec_bolt_circle_chain,
    "planar_linkage": _spec_planar_linkage,
    "rotated_3d_distance": _spec_rotated_3d_distance,
}

_UNITS_HEADER = "Units: millimetres for lengths and coordinates, degrees for angles."


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _render_spec_sheet(spec: _Spec) -> str:
    """Question first, then a bulleted spec sheet and the assumptions."""
    lines = [f"Question: what is {spec.ask}?", "", f"Spec sheet: {spec.subject}"]
    lines += [f"- {label}: {value}" for label, value in spec.givens]
    lines += ["Assumptions:"] + [f"- {note}" for note in spec.notes]
    return "\n".join(lines) + f"\n\n{ANSWER_INSTRUCTION}"


def _render_table(spec: _Spec) -> str:
    """A markdown table of the givens; units stated once in a header."""
    lines = [f"{_cap(spec.subject)}. {_UNITS_HEADER}", "", "| Quantity | Value |", "| --- | --- |"]
    lines += [f"| {label} | {value} |" for label, value in spec.givens]
    lines += ["", " ".join(spec.notes), "", f"Find {spec.ask}. {ANSWER_INSTRUCTION}"]
    return "\n".join(lines)


def _render_reversed(spec: _Spec) -> str:
    """The requirement first, the conventions next, the data last and in reverse order; units in a header."""
    lines = [f"Required: {spec.ask}.", f"Conventions: {' '.join(spec.notes)} {_UNITS_HEADER}", "Data:"]
    lines += [f"  {label} = {value}" for label, value in reversed(spec.givens)]
    return "\n".join(lines) + f"\n{ANSWER_INSTRUCTION}"


def _render_memo(spec: _Spec) -> str:
    """A short design-check memo with the inputs run together on one line."""
    inputs = "; ".join(f"{label}: {value}" for label, value in spec.givens)
    return (f"Design check ({spec.subject}).\nInputs: {inputs}.\nNotes: {' '.join(spec.notes)}\n"
            f"Please compute {spec.ask}. {ANSWER_INSTRUCTION}")


# (name, renderer, units after each value)
_RENDERERS: Tuple[Tuple[str, Callable[[_Spec], str], bool], ...] = (
    ("spec_sheet", _render_spec_sheet, True),
    ("table", _render_table, False),
    ("reversed", _render_reversed, False),
    ("memo", _render_memo, True),
)


def rephrase_problem(problem: Any) -> Tuple[str, str]:
    """(renderer name, new prompt) for one geo_bench long-chain problem; deterministic in its id."""
    meta = problem.verifier_meta
    if problem.subtype not in _SPEC_BUILDERS or "inputs" not in meta:
        raise ValueError(f"{problem.id}: subtype {problem.subtype!r} has no rephrasing (needs verifier_meta inputs)")
    name, render, inline = _RENDERERS[zlib.crc32(problem.id.encode()) % len(_RENDERERS)]
    style = _Style(trim=zlib.crc32(f"{problem.id}|numbers".encode()) % 2 == 1, inline_units=inline)
    return name, render(_SPEC_BUILDERS[problem.subtype](meta["inputs"], meta["variant"], style))


def build_rephrased_records(per_tier: int = DEFAULT_REPHRASED_PER_TIER,
                            tiers: Sequence[str] = REPHRASED_TIERS) -> List[Dict[str, Any]]:
    """The first `per_tier` long-chain test-split problems of each tier, re-rendered; verifier meta unchanged."""
    if per_tier < 1:
        raise ValueError("per_tier must be >= 1")
    records: List[Dict[str, Any]] = []
    for tier in tiers:
        if tier not in REPHRASED_TIERS:
            raise ValueError(f"tier {tier!r} has no rephrasing; choose from {REPHRASED_TIERS}")
        # generate_tier is prefix-stable, so the pool size does not change which problems are picked.
        pool = generate_tier(tier, split="test", count=4 * per_tier + 40)
        chosen = [p for p in pool if p.subtype in REPHRASED_SUBTYPES][:per_tier]
        if len(chosen) < per_tier:
            raise RuntimeError(f"only {len(chosen)} long-chain {tier} test problems in the pool; need {per_tier}")
        for idx, p in enumerate(chosen):
            if p.split != "test" or _split_bucket(p.signature) != "test":
                raise AssertionError(f"{p.id}: not a test-split problem")
            renderer, prompt = rephrase_problem(p)
            records.append({"id": f"rephrased_{tier}_{idx:04d}", "tier": tier, "subtype": p.subtype,
                            "prompt": prompt, "verifier_meta": p.verifier_meta, "source_id": p.id,
                            "source_prompt": p.prompt, "renderer": renderer})
    return records


# =============================================================================
# GSM8K subset
# =============================================================================


def parse_gsm8k_gold(answer: str) -> int:
    """The integer after the last `####` of a GSM8K answer (thousands commas removed); raises if there is none."""
    if "####" not in answer:
        raise ValueError(f"GSM8K answer without '####': {answer[-80:]!r}")
    return int(answer.rsplit("####", 1)[1].strip().replace(",", ""))


def parse_numeric_answer(inner: str) -> Optional[float]:
    """The one number in an answer block: `18`, `18.0`, `1,234`, `$18`, `= 18`, `\\boxed{18}`, `18.`; else None."""
    s = inner.strip()
    bm = _BOXED_RE.fullmatch(s)
    if bm:
        s = bm.group(1).strip()
    s = s.lstrip("=").strip().lstrip("$").strip()
    if s.endswith(".") and not s.endswith(".."):
        s = s[:-1].rstrip()
    if not _GSM8K_NUM_RE.fullmatch(s):
        return None
    val = float(s.replace(",", ""))
    return val if math.isfinite(val) else None


def verify_gsm8k(prediction: str, meta: Mapping[str, Any]) -> VerifyResult:
    """Exact numeric match (|pred - gold| <= tol) of the single `<answer>` after the last `</think>`."""
    inner = extract_answer_block(prediction)
    pred = None if inner is None else parse_numeric_answer(inner)
    if pred is None:
        return VerifyResult(passed=False, reward=0.0, reason="unparseable_numeric", details={})
    gold, tol = float(meta["gold"]), float(meta["tol"])
    err = abs(pred - gold)
    ok = err <= tol
    return VerifyResult(passed=ok, reward=1.0 if ok else 0.0, reason="ok" if ok else "wrong_answer",
                        details={"pred": pred, "gold": gold, "abs_err": err, "tol": tol})


def verify_any_prediction(prediction: str, meta: Mapping[str, Any]) -> VerifyResult:
    """geo_bench's verifier, or the GSM8K one for a GSM8K record."""
    if meta.get("tier") == GSM8K_TIER:
        return verify_gsm8k(prediction, meta)
    return verify_prediction(prediction, meta)


def load_gsm8k_rows() -> List[Dict[str, str]]:
    """The GSM8K test split from the Hugging Face Hub (cached under HF_HOME / HF_DATASETS_CACHE), in file order."""
    from datasets import load_dataset  # noqa: PLC0415 - in the Halo image only, not needed by the CPU tests

    ds = load_dataset(GSM8K_REPO, GSM8K_CONFIG, split=GSM8K_SPLIT)
    return [{"question": r["question"], "answer": r["answer"]} for r in ds]


def build_gsm8k_records(n: int = DEFAULT_GSM8K_N,
                        rows: Optional[Sequence[Mapping[str, str]]] = None) -> List[Dict[str, Any]]:
    """The first `n` GSM8K test rows after a fixed-seed shuffle, as eval records (`rows` defaults to the Hub)."""
    rows = load_gsm8k_rows() if rows is None else rows
    if not 1 <= n <= len(rows):
        raise ValueError(f"n must be in 1..{len(rows)} (GSM8K test rows); got {n}")
    order = list(range(len(rows)))
    random.Random(GSM8K_SUBSET_SEED).shuffle(order)
    records = []
    for idx in order[:n]:
        row = rows[idx]
        records.append({"id": f"gsm8k_test_{idx:04d}", "tier": GSM8K_TIER, "subtype": GSM8K_TIER,
                        "prompt": f"{row['question'].strip()}\n\n{ANSWER_INSTRUCTION}",
                        "verifier_meta": {"tier": GSM8K_TIER, "gold": parse_gsm8k_gold(row["answer"]),
                                          "tol": GSM8K_TOL}})
    return records


# =============================================================================
# Entry points for eval_inline_calc.py
# =============================================================================


def build_ood_records(test_set: str, limit: Optional[int] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """(records, description for the eval JSON) of an OOD test set; `limit` is per tier (rephrased) or total
    (gsm8k), defaulting to DEFAULT_OOD_LIMIT."""
    if test_set not in DEFAULT_OOD_LIMIT:
        raise ValueError(f"unknown OOD test set {test_set!r}; choose from {tuple(DEFAULT_OOD_LIMIT)}")
    n = DEFAULT_OOD_LIMIT[test_set] if limit is None else int(limit)
    info: Dict[str, Any] = {"test_set": test_set, "ood_sha": ood_code_sha()}
    if test_set == "rephrased":
        records = build_rephrased_records(per_tier=n)
        renderers: Dict[str, int] = {}
        for r in records:
            renderers[r["renderer"]] = renderers.get(r["renderer"], 0) + 1
        info.update(source="geo_bench test split (long-chain stackup and trig3d subtypes), numbers, gold answers "
                           "and verifier unchanged, re-rendered by ood_eval.py",
                    per_tier=n, tiers=list(REPHRASED_TIERS), renderers=renderers)
    else:
        records = build_gsm8k_records(n)
        info.update(source=f"{GSM8K_REPO} (config {GSM8K_CONFIG}, split {GSM8K_SPLIT})", url=GSM8K_URL,
                    license=GSM8K_LICENSE, n=n, subset_seed=GSM8K_SUBSET_SEED, tol=GSM8K_TOL)
    return records, info


def ood_run_config(test_set: str, limit: Optional[int]) -> Dict[str, Any]:
    """Run-config fields of an OOD run (none for `geo`, so existing geo fingerprints stay as they were)."""
    if test_set == "geo":
        return {}
    return {"test_set": test_set, "ood_limit": DEFAULT_OOD_LIMIT[test_set] if limit is None else int(limit),
            "ood_sha": ood_code_sha()}
