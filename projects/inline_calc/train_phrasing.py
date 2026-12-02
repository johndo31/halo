"""Training-only prompt phrasings: the same geo_bench problem in varied wording and layout.

The SFT model learned the generator's sentence templates along with the maths: on reworded test problems
(ood_eval.py `rephrased`) it fell below the base model. This module re-renders TRAIN and VAL problems with
several wordings (a colleague's request, a numbered data list, one prose paragraph, givens in shuffled order, a
terse engineering note, the question placed mid-text) and synonym variants of the subject and of the asked
quantity. Every number, unit and the exact quantity asked are kept, and so is the answer-tag instruction. About
30% of rows keep the original geo_bench wording, so in-distribution behaviour is retained.

The four ood_eval.py layouts (question-first spec sheet, markdown table, reversed data list, one-line memo) are
held out: none of them is produced here, and test_train_phrasing.py asserts that no rendering shares an 8-word
span (numbers, unit words and the answer instruction aside) with any OOD rendering of the same problem.

Only the user prompt changes: verifier metadata, gold answers and the SFT reasoning traces stay as they are.
The test split is never re-rendered (`training_prompt` refuses it). Deterministic per problem id.
Python 3.12 stdlib only.
"""

from __future__ import annotations

import hashlib
import random
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

from geo_bench import _ANSWER_INSTRUCTION, ASSEMBLY_FORMAT_INSTRUCTION

ORIGINAL = "original"
# Renderers for the numeric subtypes. None of them is a table, a question-first spec sheet, a reversed data list
# or a one-line memo (the ood_eval.py layouts).
NUMERIC_RENDERERS: Tuple[str, ...] = ("colleague", "numbered", "inline", "reordered", "terse_note", "embedded")
# Assembly prompts are long structured specs: only their framing (opening request, verification sentence and
# part-list header) is re-worded; the part definitions stay verbatim.
ASSEMBLY_RENDERERS: Tuple[str, ...] = ("colleague", "numbered", "terse_note")
# Share of rows (per mille) that keep the original geo_bench wording.
ORIGINAL_PER_MILLE = 300

_DEG_INSTRUCTION = "Give your final numeric answer in degrees inside <answer>...</answer>."
ANSWER_INSTRUCTIONS: Tuple[str, ...] = (_DEG_INSTRUCTION, _ANSWER_INSTRUCTION, ASSEMBLY_FORMAT_INSTRUCTION)


def phrasing_sha() -> str:
    """Digest of this module: part of the data and rollout step configs, so a wording change reruns them."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def _h(problem_id: str, salt: str) -> int:
    return zlib.crc32(f"{problem_id}|phrasing|{salt}".encode("utf-8"))


def _f(x: Any) -> str:
    """A value written as the benchmark writes it: 2 decimals (integers such as counts stay integers)."""
    if isinstance(x, int) and not isinstance(x, bool):
        return str(x)
    return f"{float(x):.2f}"


def _mm(x: Any) -> str:
    return f"{_f(x)} mm"


def _tol(x: Any, t: Any) -> str:
    return f"{_f(x)} ± {_f(t)} mm"


def _pt(*xs: Any) -> str:
    return "(" + ", ".join(_f(x) for x in xs) + ") mm"


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


@dataclass(frozen=True)
class _Given:
    label: str  # short label for list layouts
    value: str
    sentence: str  # the same fact as a full sentence for prose layouts


def _g(label: str, value: str, sentence: str) -> _Given:
    return _Given(label, value, sentence.format(v=value))


@dataclass(frozen=True)
class _Facts:
    subjects: Tuple[str, ...]  # noun phrases ("a ...", "the ..."), alternatives
    givens: Tuple[_Given, ...]
    notes: Tuple[str, ...]  # conventions, full sentences
    asks: Tuple[str, ...]  # noun phrases for the asked quantity, alternatives that mean exactly the same


# =============================================================================
# Facts per subtype (long chains: from verifier_meta inputs)
# =============================================================================


def _facts_axial_stack(inp: Mapping[str, Any], variant: str) -> _Facts:
    ctx = inp["context"]
    givens = [_g("Shoulder-to-cover distance", _tol(inp["h"], inp["t_h"]),
                 "The shaft shoulder sits {v} from the inner face of the bearing cover.")]
    for i, p in enumerate(inp["parts"], start=1):
        if p["qty"] > 1:
            val = f"{p['qty']} pieces, {_tol(p['nom'], p['tol'])} each"
            givens.append(_g(f"Part {i} from the shoulder: {p['name']}", val,
                             f"Part {i} counted from the shoulder is the {p['name']}: {{v}}."))
        else:
            givens.append(_g(f"Part {i} from the shoulder: {p['name']}", _tol(p["nom"], p["tol"]),
                             f"Part {i} counted from the shoulder is the {p['name']}, {{v}} long."))
    asks = {
        "nominal": ("the nominal end play", "the axial float with every dimension exactly at nominal",
                    "the nominal axial play left over after the parts"),
        "min_worst": ("the worst-case minimum end play (shortest shoulder-to-cover distance, every part at its "
                      "longest)",
                      "the smallest axial float an arithmetic worst-case stack-up allows, with every dimension at "
                      "its least favourable limit"),
        "max_worst": ("the worst-case maximum end play (longest shoulder-to-cover distance, every part at its "
                      "shortest)",
                      "the largest axial float an arithmetic worst-case stack-up allows, with every dimension at "
                      "the limit that opens the gap"),
        "min_rss": ("the nominal end play minus the root-sum-square (RSS) tolerance, where the shoulder-to-cover "
                    "tolerance and every individual piece (each copy of a repeated part counts separately) are "
                    "independent contributors",
                    "the statistical lower value of the axial float: nominal float less the RSS combination of the "
                    "cover-distance tolerance and the tolerance of each single piece, every copy counted on its "
                    "own"),
    }[variant]
    return _Facts(
        subjects=(f"the axial stack on a {ctx}", f"a {ctx} with parts clamped between shoulder and bearing cover"),
        givens=tuple(givens),
        notes=("The parts butt against each other in a row between the shoulder and the cover; any axial length "
               "they do not fill is the end play (axial float).",),
        asks=asks,
    )


def _facts_chain_dimension(inp: Mapping[str, Any], variant: str) -> _Facts:
    segs, tols, general = inp["segs"], inp["tols"], inp["general"]
    n, i, j = len(segs), inp["i"], inp["j"]
    givens = [
        _g("Hole count", str(n), "There are {v} holes, all on the centreline."),
        _g("Hole diameter, all holes", _tol(inp["d"], inp["t_d"]), "Every hole is drilled to {v}."),
        _g("Overall length from the left edge", _tol(inp["length"], inp["t_len"]),
           "Measured from its left edge the strip is {v} long."),
    ]
    for k, seg in enumerate(segs):
        val = _mm(seg) if general else _tol(seg, tols[k])
        if k == 0:
            givens.append(_g("Left edge to hole 1", val, "Hole 1 is placed {v} from the left edge."))
        else:
            givens.append(_g(f"Hole {k} to hole {k + 1}", val, f"Hole {k + 1} follows hole {k} at {{v}}."))
    notes = [f"Holes are numbered 1 to {n} starting from the left edge; each position is an incremental (chain) "
             f"dimension measured from the preceding feature."]
    if general:
        notes.append(f"Each chain dimension has a tolerance of ± {_f(tols[0])} mm.")
    asks = {
        "nominal_between": (f"the nominal centre-to-centre distance from hole {i} to hole {j}",
                            f"the nominal spacing between the centres of hole {i} and hole {j}"),
        "max_between": (f"the largest centre-to-centre distance between hole {i} and hole {j} under worst-case "
                        f"chain tolerances",
                        f"the worst-case maximum spacing between the centres of hole {i} and hole {j}"),
        "min_between": (f"the smallest centre-to-centre distance between hole {i} and hole {j} under worst-case "
                        f"chain tolerances",
                        f"the worst-case minimum spacing between the centres of hole {i} and hole {j}"),
        "min_edge": (f"the worst-case minimum distance from the centre of hole {n} to the right edge, with the "
                     f"overall length and every chain dimension at their least favourable limits",
                     f"the smallest possible edge distance from the centre of hole {n} to the right-hand end of "
                     f"the strip (arithmetic worst case of length and positions)"),
        "min_web": (f"the worst-case minimum material between the edges of hole {i} and hole {j}, with positions "
                    f"and hole diameters both at their least favourable limits",
                    f"the thinnest possible web, rim to rim, between hole {i} and hole {j} in the worst case of "
                    f"the chain tolerances and the diameter tolerance"),
    }[variant]
    return _Facts(subjects=("a laser-cut mounting strip with a single row of holes",
                            "a flat strip whose holes are located by chain dimensions"),
                  givens=tuple(givens), notes=tuple(notes), asks=asks)


def _facts_hole_groups(inp: Mapping[str, Any], variant: str) -> _Facts:
    n_a, n_b, i, k = inp["n_a"], inp["n_b"], inp["i"], inp["k"]
    givens = (
        _g("Rail length", _mm(inp["length"]), "The rail is {v} long."),
        _g("Datum", "X = 0.00 mm at the left end", "The datum is {v}."),
        _g("Group A", f"{n_a} holes A1 to A{n_a}, numbered from the left, diameter {_mm(inp['d_a'])}",
           "Group A has {v}."),
        _g("Centre of A1", f"{_mm(inp['a0'])} from the left end", "Hole A1 is centred {v}."),
        _g("Group A pitch", _mm(inp["p_a"]), "The A holes repeat at a pitch of {v}."),
        _g("Group B", f"{n_b} equally spaced holes B1 to B{n_b}, numbered from the left, diameter "
                      f"{_mm(inp['d_b'])}", "Group B has {v}."),
        _g("Centre of B1", f"X = {_mm(inp['xb1'])}", "Hole B1 is centred at {v}."),
        _g(f"Centre of B{n_b}", f"{_mm(inp['b0'])} from the right end", f"Hole B{n_b} is centred {{v}}."),
    )
    asks = {
        "ab_web": (f"the material web between the edges of hole A{n_a}, the last hole of group A, and hole B1",
                   f"the ligament left between hole A{n_a} and hole B1, measured rim to rim"),
        "b_kth_from_right": (f"the distance from the centre of hole B{k} to the right end of the rail",
                             f"the offset of the centre of hole B{k}, measured back from the rail's right end"),
        "a_to_b": (f"the centre-to-centre distance between hole A{i} and hole B{k}",
                   f"the spacing from the centre of A{i} to the centre of B{k}"),
        "b_web": ("the material web between the edges of two neighbouring group-B holes",
                  "the edge-to-edge gap between adjacent holes of group B"),
    }[variant]
    return _Facts(subjects=("an aluminium extrusion rail with two hole groups",
                            "a rail carrying two groups of holes, one located from each end"),
                  givens=givens, notes=("All holes lie on the rail centreline.",), asks=asks)


def _facts_rotated_part_clearance(inp: Mapping[str, Any], variant: str) -> _Facts:
    if variant == "pocket_min_clearance":
        givens = (
            _g("Pocket extent in X", f"0.00 to {_mm(inp['pw'])}", "Along X the pocket runs from {v}."),
            _g("Pocket extent in Y", f"0.00 to {_mm(inp['ph'])}", "Along Y it runs from {v}."),
            _g("Component length, local X-axis", _mm(inp["l"]), "The component measures {v} along its local X-axis"),
            _g("Component width, local Y-axis", _mm(inp["w"]), "and {v} along its local Y-axis."),
            _g("Component centre", _pt(inp["cx"], inp["cy"]), "Its centre is at {v}."),
            _g("Component rotation about its centre", f"{_f(inp['theta'])} degrees counterclockwise",
               "It is turned {v} about that centre."),
        )
        return _Facts(
            subjects=("a rectangular component turned inside a rectangular pocket",
                      "a rotated rectangular part sitting in a pocket"),
            givens=givens,
            notes=("Use the axis-aligned bounding box of the rotated component as its footprint.",),
            asks=("the smallest clearance between the component's bounding box and any of the four pocket walls",
                  "the minimum wall gap around the rotated component, over all four pocket walls"),
        )
    givens = []
    for m in (1, 2):
        givens += [
            _g(f"Component {m} length, local X-axis", _mm(inp[f"l{m}"]),
               f"Component {m} is {{v}} long along its local X-axis"),
            _g(f"Component {m} width", _mm(inp[f"w{m}"]), "and {v} wide."),
            _g(f"Component {m} centre", f"X = {_mm(inp[f'c{m}'])}, on the line Y = 0",
               f"Component {m} is centred at {{v}}."),
            _g(f"Component {m} rotation about its centre", f"{_f(inp[f't{m}'])} degrees counterclockwise",
               f"Component {m} is turned {{v}} about its centre."),
        ]
    return _Facts(
        subjects=("two rotated rectangular components side by side on a fixture plate",
                  "a pair of turned rectangular parts on a fixture plate"),
        givens=tuple(givens),
        notes=("Both components are represented by their axis-aligned bounding boxes.",),
        asks=("the X-direction gap between the two bounding boxes",
              "the clearance along X separating the axis-aligned bounding boxes of the two components"),
    )


_ANGLE_NOTE = "Angles run counterclockwise from the +X direction, and holes are numbered counterclockwise."


def _facts_bolt_circle_chain(inp: Mapping[str, Any], variant: str) -> _Facts:
    centre = _pt(inp["cx"], inp["cy"])
    if variant == "two_circle_ligament":
        i, j = inp["i"], inp["j"]
        givens = (
            _g("Common centre of both bolt circles", centre, "Both bolt circles are centred at {v}."),
            _g("Inner circle diameter", _mm(inp["bcd1"]), "The inner circle has a diameter of {v}"),
            _g("Inner holes", f"{inp['n1']} equally spaced, diameter {_mm(inp['d1'])}",
               f"and carries {inp['n1']} equally spaced holes of diameter {_mm(inp['d1'])}."),
            _g("Inner hole 1 position", f"{_f(inp['a1'])} degrees", "Inner hole 1 sits at {v}."),
            _g("Outer circle diameter", _mm(inp["bcd2"]), "The outer circle has a diameter of {v}"),
            _g("Outer holes", f"{inp['n2']} equally spaced, diameter {_mm(inp['d2'])}",
               f"and carries {inp['n2']} equally spaced holes of diameter {_mm(inp['d2'])}."),
            _g("Outer hole 1 position", f"{_f(inp['a2'])} degrees", "Outer hole 1 sits at {v}."),
        )
        return _Facts(subjects=("a hub flange with two concentric bolt circles",
                                "a flange carrying an inner and an outer bolt circle"),
                      givens=givens, notes=(_ANGLE_NOTE + " Numbering restarts at 1 on each circle.",),
                      asks=(f"the edge-to-edge ligament between inner hole {i} and outer hole {j}",
                            f"the web of material separating inner hole {i} from outer hole {j}, rim to rim"))
    k = inp["k"]
    givens = [
        _g("Bolt circle diameter", _mm(inp["bcd"]), "The bolt holes lie on a pitch circle of diameter {v}"),
        _g("Bolt circle centre", centre, "centred at {v}."),
        _g("Bolt holes", f"{inp['n']} equally spaced, diameter {_mm(inp['d'])}",
           f"It carries {inp['n']} equally spaced holes of diameter {_mm(inp['d'])}."),
        _g("Hole 1 position", f"{_f(inp['a0'])} degrees", "Hole 1 sits at {v}."),
    ]
    if variant == "hole_to_dowel":
        givens += [_g("Dowel hole diameter", _mm(inp["dp"]), "A dowel hole of diameter {v}"),
                   _g("Dowel hole centre", _pt(inp["px"], inp["py"]), "is centred at {v}.")]
        return _Facts(subjects=("a flange plate with a bolt circle and a dowel hole",
                                "a flange with a ring of bolt holes plus one dowel hole"),
                      givens=tuple(givens), notes=(_ANGLE_NOTE,),
                      asks=(f"the edge-to-edge ligament between bolt hole {k} and the dowel hole",
                            f"the web of material separating bolt hole {k} from the dowel hole, rim to rim"))
    givens = [_g("Plate extent in X", f"{_f(inp['x0'])} to {_mm(inp['x1'])}", "The plate spans X = {v}"),
              _g("Plate extent in Y", f"{_f(inp['y0'])} to {_mm(inp['y1'])}", "and Y = {v}.")] + givens
    return _Facts(subjects=("a rectangular mounting plate with a bolt circle",
                            "a plate drilled with a ring of bolt holes"),
                  givens=tuple(givens), notes=(_ANGLE_NOTE,),
                  asks=(f"the smallest edge material from the edge of hole {k} to the nearest plate edge",
                        f"the minimum ligament between hole {k} and whichever side of the plate is closest to it"))


def _facts_planar_linkage(inp: Mapping[str, Any], variant: str) -> _Facts:
    links, angles = inp["links"], inp["angles"]
    n = len(links)
    givens = [_g("Base joint", _pt(inp["bx"], inp["by"]), "The base joint is at {v}.")]
    givens += [_g(f"Link {m + 1} length (L{m + 1})", _mm(v), f"Link {m + 1} (L{m + 1}) is {{v}} long.")
               for m, v in enumerate(links)]
    givens.append(_g("Link 1 direction", f"{_f(angles[0])} degrees counterclockwise from +X",
                     "Link 1 points {v}."))
    givens += [_g(f"Joint {m + 1} angle", f"{_f(angles[m])} degrees relative to link {m}",
                  f"Joint {m + 1} is turned {{v}}.") for m in range(1, n)]
    notes = [f"The arm is a {n}-link planar serial chain: each link starts where the previous one ends, and each "
             f"relative joint angle is measured from the direction of the previous link, positive counterclockwise."]
    if variant == "tip_to_target":
        target = _pt(inp["tx"], inp["ty"])
        asks = (f"the straight-line distance from the tool point at the end of link {n} to the fixture point at "
                f"{target}",
                f"how far the end of link {n} (the tool point) lies from the fixture point {target}, in a straight "
                f"line")
    elif variant == "joint_clearance":
        where = ("joint 3, the wrist at the end of link 2" if n == 3
                 else "the end of link 2, the tool flange")
        givens += [_g(f"Radius of the round housing centred on {where}", _mm(inp["rj"]),
                      f"A round housing of radius {{v}} is centred on {where}."),
                   _g("Post radius", _mm(inp["r_obs"]), "A cylindrical post of radius {v}"),
                   _g("Post axis position", _pt(inp["ox"], inp["oy"]), "stands at {v}.")]
        asks = ("the clearance from the round housing to the cylindrical post",
                "the radial gap separating the housing from the post")
    else:
        ax = inp["axis"]
        asks = (f"the {ax}-coordinate of the tool point at the end of link 3",
                f"the global {ax} position of the end of link 3 (the tool point)")
    return _Facts(subjects=(f"a {n}-link planar robot arm", f"a planar {n}-link arm on an offset base"),
                  givens=tuple(givens), notes=tuple(notes), asks=asks)


def _facts_rotated_3d_distance(inp: Mapping[str, Any], variant: str) -> _Facts:
    if variant == "about_z":
        axis = f"vertical (parallel to Z) through (X, Y) = {_pt(inp['ax'], inp['ay'])}"
        sign = "A positive angle follows the right-hand rule about +Z, counterclockwise seen from above."
    else:
        axis = f"a horizontal hinge parallel to X through (Y, Z) = {_pt(inp['ay'], inp['az'])}"
        sign = "A positive angle follows the right-hand rule about +X, turning +Y toward +Z."
    givens = (
        _g("Stylus tip radius", _mm(inp["r1"]), "The spherical stylus tip has a radius of {v}"),
        _g("Stylus tip centre before the swing", _pt(inp["x"], inp["y"], inp["z"]), "and starts centred at {v}."),
        _g("Swing axis", axis, "The probe arm swings rigidly about an axis that is {v}."),
        _g("Swing angle", f"{_f(inp['theta'])} degrees", "It swings by {v}."),
        _g("Fixture ball radius", _mm(inp["r2"]), "A fixed fixture ball of radius {v}"),
        _g("Fixture ball centre", _pt(inp["qx"], inp["qy"], inp["qz"]), "is centred at {v}."),
    )
    return _Facts(subjects=("a probe arm swinging a stylus ball near a fixture ball",
                            "a rotating probe arm and a stationary fixture ball"),
                  givens=givens, notes=(sign, "The fixture ball does not move."),
                  asks=("the clearance between the stylus tip and the fixture ball after the swing, surface to "
                        "surface",
                        "the nearest surface-to-surface distance from stylus tip to fixture ball after the rotation"))


# =============================================================================
# Facts per subtype (short single-formula subtypes: from the signature)
# =============================================================================


def _sig_vals(signature: str) -> List[str]:
    return signature.split(":")


def _facts_enclosure_wall_clearance(sig: List[str]) -> _Facts:
    variant = sig[1]
    if variant == "pcb_width":
        outer_w, t_w, clr = sig[2:5]
        return _Facts(
            subjects=("a rectangular enclosure", "a box-shaped electronics enclosure"),
            givens=(_g("Outer width", _mm(outer_w), "The enclosure is {v} wide outside."),
                    _g("Side wall thickness, left and right", _mm(t_w), "Both side walls are {v} thick."),
                    _g("Clearance from each inner wall face to the PCB edge", _mm(clr),
                       "Between each inner wall face and the PCB edge there must be {v} of horizontal clearance.")),
            notes=("The clearance is the same on both sides.",),
            asks=("the maximum PCB width", "the widest PCB that still keeps that clearance on both sides"))
    if variant == "outer_width":
        pcb_w, t_w, clr, flange = sig[2:6]
        return _Facts(
            subjects=("an enclosure with external mounting flanges", "a flanged electronics enclosure"),
            givens=(_g("PCB width", _mm(pcb_w), "The PCB is {v} wide and sits centred."),
                    _g("Clearance on each side of the PCB", _mm(clr), "It has {v} of clearance on each side."),
                    _g("Side wall thickness per side", _mm(t_w), "Each side wall is {v} thick."),
                    _g("Flange beyond each outer wall", _mm(flange),
                       "A mounting flange sticks out {v} beyond each outer wall.")),
            notes=(),
            asks=("the total overall width including the flanges", "the full outside width, both flanges included"))
    outer_w, t_w, pcb_w = sig[2:5]
    return _Facts(
        subjects=("an enclosure with a centred PCB", "a PCB housing"),
        givens=(_g("Enclosure extent along X", f"X = 0.00 mm to X = {_mm(outer_w)}", "The enclosure spans {v}."),
                _g("Side wall thickness, left and right ends", _mm(t_w), "Both end walls are {v} thick."),
                _g("PCB width", _mm(pcb_w), "A PCB {v} wide is centred in the inner cavity.")),
        notes=(),
        asks=("the X-coordinate of the left edge of the PCB", "the X position of the PCB's left edge"))


def _facts_z_height_stackup(sig: List[str]) -> _Facts:
    if sig[1] == "total_outer":
        t_bot, h_st, t_pcb, h_comp, c_top, t_lid = sig[2:8]
        return _Facts(
            subjects=("an electronics enclosure stacked up from Z = 0", "the vertical build of an electronics box"),
            givens=(_g("Bottom wall", _mm(t_bot), "The bottom wall is {v} thick."),
                    _g("Standoffs", _mm(h_st), "The standoffs are {v} tall."),
                    _g("PCB thickness", _mm(t_pcb), "The PCB is {v} thick."),
                    _g("Tallest component", _mm(h_comp), "The tallest component stands {v} high."),
                    _g("Required air clearance above it", _mm(c_top), "Above it {v} of air clearance is required."),
                    _g("Lid wall thickness", _mm(t_lid), "The lid wall is {v} thick.")),
            notes=("The stack starts at Z = 0 and runs bottom wall, standoffs, PCB, component, air gap, lid.",),
            asks=("the total outer Z-height", "the overall outside height of the enclosure"))
    h_outer, t_bot, h_st, t_pcb, h_comp, t_lid = sig[2:8]
    return _Facts(
        subjects=("an enclosure of fixed outer height", "an electronics box with a set outside height"),
        givens=(_g("Total outer height", _mm(h_outer), "The enclosure is {v} tall overall."),
                _g("Bottom wall", _mm(t_bot), "Its bottom wall is {v} thick."),
                _g("Standoffs", _mm(h_st), "The standoffs are {v} tall."),
                _g("PCB", _mm(t_pcb), "The PCB is {v} thick."),
                _g("Component on top of the PCB", _mm(h_comp), "A component {v} tall is mounted on the PCB."),
                _g("Top lid thickness", _mm(t_lid), "The top lid is {v} thick.")),
        notes=("Bottom wall, standoffs, PCB, component and lid are stacked vertically.",),
        asks=("the remaining vertical air clearance above the component",
              "the headroom left between the top of the component and the underside of the lid"))


def _facts_bolt_hole_pattern(sig: List[str]) -> _Facts:
    variant, length, m, n = sig[1], sig[2], sig[3], int(sig[4])
    if variant == "pitch":
        return _Facts(
            subjects=("a mounting rail with equally spaced bolt holes", "a drilled mounting rail"),
            givens=(_g("Rail length", _mm(length), "The rail is {v} long."),
                    _g("Bolt holes", f"{n}, equally spaced along X", "It has {v} bolt holes."),
                    _g("Edge margin to the first and last hole centres", f"{_mm(m)} from each end",
                       "The first and last hole centres are inset {v}.")),
            notes=(), asks=("the centre-to-centre hole pitch", "the spacing between neighbouring hole centres"))
    if variant == "web":
        d = sig[5]
        return _Facts(
            subjects=("a mounting plate with a row of holes", "a drilled mounting plate"),
            givens=(_g("Plate length", _mm(length), "The plate is {v} long."),
                    _g("Holes", f"{n} equally spaced along X, diameter {_mm(d)}", "It has {v} circular holes."),
                    _g("Inset of the first and last hole centres", f"{_mm(m)} from each end",
                       "The first and last hole centres are inset {v}.")),
            notes=(),
            asks=("the minimum edge-to-edge material web between two adjacent holes",
                  "the material left between neighbouring holes, rim to rim"))
    k = int(sig[5])
    return _Facts(
        subjects=("a mounting rail with a row of bolt holes", "a drilled mounting rail"),
        givens=(_g("Rail extent", f"X = 0.00 mm to X = {_mm(length)}", "The rail spans {v}."),
                _g("Bolt holes", f"{n}, equally spaced", "It has {v} bolt holes."),
                _g("Hole 1 centre", f"X = {_mm(m)}", "Hole 1 is centred at {v}."),
                _g(f"Hole {n} centre", f"{_mm(m)} from the far end", f"Hole {n} is centred {{v}}.")),
        notes=(), asks=(f"the X-coordinate of hole {k}", f"the X position of the centre of hole {k}"))


def _facts_tolerance_worst_case(sig: List[str]) -> _Facts:
    variant = sig[1]
    slot, ts, a, ta, b, tb, c, tc = sig[2:10]
    asks = {
        "min_clearance": ("the minimum possible assembly clearance under a worst-case tolerance stack-up",
                          "the smallest leftover gap in the slot with every tolerance at its least favourable "
                          "limit (narrowest slot, widest blocks)"),
        "max_clearance": ("the maximum possible assembly clearance under a worst-case tolerance stack-up",
                          "the largest leftover gap in the slot with every tolerance at the limit that opens it "
                          "(widest slot, narrowest blocks)"),
    }[variant]
    return _Facts(
        subjects=("a machined slot holding three blocks side by side", "three blocks fitted into a machined slot"),
        givens=(_g("Slot width", _tol(slot, ts), "The slot is {v} wide."),
                _g("Block A width", _tol(a, ta), "The first block is {v} wide,"),
                _g("Block B width", _tol(b, tb), "the second {v},"),
                _g("Block C width", _tol(c, tc), "and the third {v}.")),
        notes=(), asks=asks)


def _facts_rotated_box_extent(sig: List[str]) -> _Facts:
    axis, L, W, theta, clr = sig[1:6]
    return _Facts(
        subjects=("a rotated rectangular module in an axis-aligned housing",
                  "a module turned in the XY plane inside a housing"),
        givens=(_g("Module length L, along its local X-axis", _mm(L), "The module has length L = {v}"),
                _g("Module width W, along its local Y-axis", _mm(W), "and width W = {v}."),
                _g("Rotation in the XY plane", f"{_f(theta)} degrees counterclockwise", "It is rotated {v}."),
                _g(f"Clearance at both ends along the global {axis}-axis", _mm(clr),
                   f"The housing needs {{v}} of clearance at both ends along the global {axis}-axis.")),
        notes=(),
        asks=(f"the minimum required inner extent of the housing along the global {axis}-axis",
              f"the smallest inside {axis}-length the housing needs"))


def _facts_space_diagonal_3d(sig: List[str]) -> _Facts:
    x1, y1, z1, x2, y2, z2, off = sig[1:8]
    return _Facts(
        subjects=("a tie-rod between two 3D ball joints", "a straight rod linking two 3D ball joints"),
        givens=(_g("Ball joint P1", _pt(x1, y1, z1), "Ball joint P1 is at {v}."),
                _g("Ball joint P2", _pt(x2, y2, z2), "Ball joint P2 is at {v}."),
                _g("Socket length at each end, from the joint centre along the rod", _mm(off),
                   "Each end socket takes up {v} of the rod axis, measured from its joint centre.")),
        notes=(),
        asks=("the clear tie-rod length between the two sockets", "the free length of rod between the end sockets"))


def _facts_angled_bracket(sig: List[str]) -> _Facts:
    target, x0, z0, arm, theta, thick = sig[1:7]
    coord = "Z-height" if target == "tip_z" else "X-coordinate"
    return _Facts(
        subjects=("an angled mounting bracket in the XZ plane", "a tilted bracket arm with a flange"),
        givens=(_g("Pivot", _pt(x0, z0), "The bracket starts at pivot {v} in the XZ plane."),
                _g("Arm length", _mm(arm), "Its straight arm is {v} long"),
                _g("Arm tilt above the +X axis", f"{_f(theta)} degrees", "and tilts upward by {v} above +X."),
                _g("Flange thickness", _mm(thick), "A flange {v} thick stands perpendicular to the arm.")),
        notes=("The flange extends in the upward-left normal direction (-sin(θ), +cos(θ)).",),
        asks=(f"the {coord} of the upper tip corner", f"the {coord} of the bracket's upper tip corner"))


def _facts_kinematic_2link_arm(sig: List[str]) -> _Facts:
    mode, L1, L2, a, b = sig[1:6]
    lengths = _g("Link lengths", f"L1 = {_mm(L1)}, L2 = {_mm(L2)}", "The link lengths are {v}.")
    if mode == "fk_dist":
        return _Facts(
            subjects=("a 2-link planar robotic arm anchored at the origin (0, 0)",
                      "a 2-link planar arm with its base at (0, 0)"),
            givens=(lengths,
                    _g("Shoulder angle θ1 of link 1", f"{_f(a)} degrees from +X", "Link 1 sits at θ1 = {v}."),
                    _g("Relative elbow angle θ2 of link 2", f"{_f(b)} degrees counterclockwise from link 1",
                       "Link 2 is rotated by θ2 = {v}.")),
            notes=("Link 2's absolute angle is θ1 + θ2.",),
            asks=("the straight-line distance from the origin to the end-effector",
                  "the distance between the base at the origin and the end-effector"))
    return _Facts(
        subjects=("a 2-link planar robotic arm anchored at (0, 0)", "a 2-link planar arm with its base at (0, 0)"),
        givens=(lengths, _g("Target point of the end-effector", _pt(a, b), "The end-effector must reach {v}.")),
        notes=("Take the elbow-down solution, with θ2 = 0° when the arm is fully extended, 0° < θ2 < 180°, and "
               "cos(θ2) = (x² + y² - L1² - L2²) / (2*L1*L2).",),
        asks=("the elbow-down relative bend angle θ2 in degrees, from inverse kinematics",
              "the inverse-kinematics elbow angle θ2 in degrees (elbow-down)"))


_CHAIN_FACTS: Dict[str, Callable[[Mapping[str, Any], str], _Facts]] = {
    "axial_stack": _facts_axial_stack,
    "chain_dimension": _facts_chain_dimension,
    "hole_groups": _facts_hole_groups,
    "rotated_part_clearance": _facts_rotated_part_clearance,
    "bolt_circle_chain": _facts_bolt_circle_chain,
    "planar_linkage": _facts_planar_linkage,
    "rotated_3d_distance": _facts_rotated_3d_distance,
}
_SHORT_FACTS: Dict[str, Callable[[List[str]], _Facts]] = {
    "enclosure_wall_clearance": _facts_enclosure_wall_clearance,
    "z_height_stackup": _facts_z_height_stackup,
    "bolt_hole_pattern": _facts_bolt_hole_pattern,
    "tolerance_worst_case": _facts_tolerance_worst_case,
    "rotated_box_extent": _facts_rotated_box_extent,
    "space_diagonal_3d": _facts_space_diagonal_3d,
    "angled_bracket": _facts_angled_bracket,
    "kinematic_2link_arm": _facts_kinematic_2link_arm,
}
ASSEMBLY_SUBTYPES: Tuple[str, ...] = ("column_bridge", "enclosure_rails", "shaft_mount")
NUMERIC_SUBTYPES: Tuple[str, ...] = tuple(_CHAIN_FACTS) + tuple(_SHORT_FACTS)


def _facts(problem: Any) -> _Facts:
    if problem.subtype in _CHAIN_FACTS:
        meta = problem.verifier_meta
        return _CHAIN_FACTS[problem.subtype](meta["inputs"], meta["variant"])
    if problem.subtype in _SHORT_FACTS:
        return _SHORT_FACTS[problem.subtype](_sig_vals(problem.signature))
    raise ValueError(f"{problem.id}: no training phrasing for subtype {problem.subtype!r}")


# =============================================================================
# Layouts (numeric subtypes)
# =============================================================================


class _Pick:
    """Deterministic choices for one problem."""

    def __init__(self, problem_id: str) -> None:
        self.pid = problem_id

    def one(self, salt: str, options: Sequence[str]) -> str:
        return options[_h(self.pid, salt) % len(options)]


def _sentences(givens: Sequence[_Given]) -> str:
    return " ".join(g.sentence for g in givens)


def _notes(f: _Facts) -> str:
    return (" " + " ".join(f.notes)) if f.notes else ""


_OPENERS = (
    "Hi, could you help me with a quick calculation?",
    "Hey, I need a second pair of eyes on a number.",
    "Morning! Can you run a check for me?",
    "Quick favour: I am stuck on a geometry check.",
)
_CLOSERS = ("Could you work out {ask}?", "What do you get for {ask}?", "I need {ask}.")


def _r_colleague(f: _Facts, pk: _Pick, instr: str) -> str:
    ask = pk.one("ask", f.asks)
    return (f"{pk.one('opener', _OPENERS)} I am working on {pk.one('subject', f.subjects)}. "
            f"{_sentences(f.givens)}{_notes(f)} {pk.one('closer', _CLOSERS).format(ask=ask)} {instr}")


def _r_numbered(f: _Facts, pk: _Pick, instr: str) -> str:
    lines = [f"{_cap(pk.one('subject', f.subjects))}.", "", "Given:"]
    lines += [f"{k}) {g.label}: {g.value}" for k, g in enumerate(f.givens, start=1)]
    if f.notes:
        lines += ["", "Conditions:"] + [f"{k}) {n}" for k, n in enumerate(f.notes, start=1)]
    lines += ["", f"Task: determine {pk.one('ask', f.asks)}.", instr]
    return "\n".join(lines)


def _r_inline(f: _Facts, pk: _Pick, instr: str) -> str:
    return (f"Consider {pk.one('subject', f.subjects)}. {_sentences(f.givens)}{_notes(f)} "
            f"Find {pk.one('ask', f.asks)}. {instr}")


def _r_reordered(f: _Facts, pk: _Pick, instr: str) -> str:
    # Givens whose sentence continues the previous one ("... long along X" + "and ... wide.") move as one unit.
    units: List[List[_Given]] = []
    for g in f.givens:
        if units and not units[-1][-1].sentence.endswith("."):
            units[-1].append(g)
        else:
            units.append([g])
    order = list(range(len(units)))
    random.Random(_h(pk.pid, "order")).shuffle(order)
    body = " ".join(_sentences(units[i]) for i in order)
    return (f"Setting: {pk.one('subject', f.subjects)}.{_notes(f)} The data, in no particular order: {body} "
            f"Compute {pk.one('ask', f.asks)}. {instr}")


def _r_terse_note(f: _Facts, pk: _Pick, instr: str) -> str:
    lines = [f"Eng. note, {pk.one('subject', f.subjects)}"]
    lines += [f"  {g.label} .. {g.value}" for g in f.givens]
    if f.notes:
        lines.append("NB: " + " ".join(f.notes))
    lines += [f"Wanted: {pk.one('ask', f.asks)}.", instr]
    return "\n".join(lines)


def _r_embedded(f: _Facts, pk: _Pick, instr: str) -> str:
    units: List[List[_Given]] = []
    for g in f.givens:
        if units and not units[-1][-1].sentence.endswith("."):
            units[-1].append(g)
        else:
            units.append([g])
    cut = max(1, len(units) // 2)
    first = " ".join(_sentences(u) for u in units[:cut])
    rest = " ".join(_sentences(u) for u in units[cut:])
    return (f"This concerns {pk.one('subject', f.subjects)}. {first} What I am after is "
            f"{pk.one('ask', f.asks)}; the remaining information follows. {rest}{_notes(f)} {instr}")


_NUMERIC_LAYOUTS: Dict[str, Callable[[_Facts, _Pick, str], str]] = {
    "colleague": _r_colleague,
    "numbered": _r_numbered,
    "inline": _r_inline,
    "reordered": _r_reordered,
    "terse_note": _r_terse_note,
    "embedded": _r_embedded,
}
assert tuple(_NUMERIC_LAYOUTS) == NUMERIC_RENDERERS


def _answer_instruction(prompt: str) -> str:
    for instr in ANSWER_INSTRUCTIONS:
        if instr in prompt:
            return instr
    raise ValueError(f"prompt without a known answer instruction: {prompt[-120:]!r}")


# =============================================================================
# Assembly framing
# =============================================================================

_ASM_HEAD = "Design a parametric, clash-free 3D AABB "
_ASM_HEAD_MID = " assembly using the named slider parameters: "
_ASM_VERIFY = ("Your parametric expressions will be verified across 3 distinct slider settings for 0 clashes, "
               "0 floating parts, exact clearances and dimensions, and containment. ")
_ASM_PARTS = "Required parts (each with x_min, x_max, y_min, y_max, z_min, z_max expressions):"

_ASM_FRAMES: Dict[str, Tuple[str, str, str]] = {
    # (opening with {what} and {params}, part-list header, verification sentence); numbers kept: 3 settings, 0, 0.
    "colleague": ("Hi, I need a parametric layout for a {what} assembly built from axis-aligned boxes, with no part "
                  "clashing into another. Please drive it from these slider parameters: {params}.",
                  "These are the parts I need, each given by its x_min, x_max, y_min, y_max, z_min and z_max "
                  "expressions:",
                  "I will check your expressions at 3 different slider settings: there must be 0 clashes and 0 "
                  "floating parts, every clearance and dimension must come out exact, and everything must stay "
                  "inside the envelope. "),
    "numbered": ("Task: write a parametric {what} assembly of axis-aligned boxes (no clashes). Slider parameters "
                 "to use: {params}.",
                 "Parts to define (six expressions each: x_min, x_max, y_min, y_max, z_min, z_max):",
                 "Acceptance test: 3 separate slider settings, each with 0 clashes, 0 floating parts, exact "
                 "clearances and dimensions, and full containment. "),
    "terse_note": ("Eng. note, parametric {what} assembly (axis-aligned boxes, clash-free). Sliders: {params}.",
                   "Parts, as x_min / x_max / y_min / y_max / z_min / z_max expressions:",
                   "Check: 3 slider settings; 0 clashes, 0 floating parts; clearances and dimensions exact; all "
                   "parts contained. "),
}


def _render_assembly(problem: Any, renderer: str) -> str:
    prompt = problem.prompt
    head, sep, rest = prompt.partition("\n")
    if not (head.startswith(_ASM_HEAD) and _ASM_HEAD_MID in head and head.endswith(".") and sep):
        raise ValueError(f"{problem.id}: unexpected assembly prompt header {head!r}")
    what, params = head[len(_ASM_HEAD):-1].split(_ASM_HEAD_MID, 1)
    if _ASM_PARTS not in rest or _ASM_VERIFY not in rest:
        raise ValueError(f"{problem.id}: unexpected assembly prompt body")
    opening, parts_header, verify = _ASM_FRAMES[renderer]
    body = rest.replace(_ASM_PARTS, parts_header, 1).replace(_ASM_VERIFY, verify, 1)
    return opening.format(what=what, params=params) + "\n" + body


# =============================================================================
# Public API
# =============================================================================


def renderers_for(problem: Any) -> Tuple[str, ...]:
    """The non-original renderers available for `problem`."""
    if problem.subtype in ASSEMBLY_SUBTYPES:
        return ASSEMBLY_RENDERERS
    if problem.subtype in NUMERIC_SUBTYPES:
        return NUMERIC_RENDERERS
    return ()


def render_with(problem: Any, renderer: str) -> str:
    """`problem`'s prompt in one named training renderer (`original` returns the geo_bench prompt unchanged)."""
    if renderer == ORIGINAL:
        return problem.prompt
    if renderer not in renderers_for(problem):
        raise ValueError(f"{problem.id}: renderer {renderer!r} not available for subtype {problem.subtype!r}")
    if problem.subtype in ASSEMBLY_SUBTYPES:
        return _render_assembly(problem, renderer)
    instr = _answer_instruction(problem.prompt)
    return _NUMERIC_LAYOUTS[renderer](_facts(problem), _Pick(problem.id), instr)


def choose_renderer(problem: Any) -> str:
    """The renderer of `problem`'s training row: `original` for ~30% of problems, else one of its renderers."""
    options = renderers_for(problem)
    if not options or _h(problem.id, "original") % 1000 < ORIGINAL_PER_MILLE:
        return ORIGINAL
    return options[_h(problem.id, "renderer") % len(options)]


def training_prompt(problem: Any) -> Tuple[str, str]:
    """(renderer name, user prompt) for a TRAIN or VAL problem; deterministic in the problem id."""
    if getattr(problem, "split", None) not in ("train", "val"):
        raise ValueError(f"{problem.id}: training phrasings are for the train and val splits only, not "
                         f"{getattr(problem, 'split', None)!r}")
    name = choose_renderer(problem)
    return name, render_with(problem, name)
