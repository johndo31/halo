"""Pick a trained variant (sft, sftr, sftr2, rft, rftr, ...) from its VALIDATION results only (`--stage val`), never a test set.

Reads `<prefix>_val_geo_n150_<tag>_<on|off>.json` (geometry val split) and `<prefix>_val_gsm8ktrain_n200_<tag>_<on|off>
.json` (held-out GSM8K train slice) from a local copy of the volume's `inline_calc/evals`, prints a table and the pick:
- score = mean(geometry-val accuracy with the calculator on, GSM8K-val accuracy with the calculator on);
- flagged: GSM8K-val accuracy with the calculator on more than 2 points below the base model's with it off;
- the pick is the best unflagged complete variant (all flagged: the best one, said so); ties go to fewer tokens per
  correct answer (mean of the two calculator-on arms);
- with `--tags`, base and sft are always read as references (table and score difference to sft), and the pick is
  among the given tags only, e.g. `--tags rft` compares rft against sft and base.

    modal volume get halo-runs inline_calc/evals runs_modal/evals
    python projects/inline_calc/select_variant.py --results-dir runs_modal/evals --model-family gemma-e4b

Python 3.12 stdlib only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from model_formats import FAMILIES, get_format
from replay_data import val_stem_prefix

FLAG_DROP = 0.02  # GSM8K-val calc-on accuracy this far below base calc-off is flagged
REFERENCE_TAGS = ("base", "sft")  # always read with `--tags`


@dataclass
class Arm:
    accuracy: Optional[float]
    tokens_per_correct: Optional[float]
    complete: bool


@dataclass
class Variant:
    tag: str
    arms: Dict[Tuple[str, str], Arm]  # (geo | gsm8k, on | off) -> arm

    def acc(self, kind: str, calc: str) -> Optional[float]:
        arm = self.arms.get((kind, calc))
        return None if arm is None else arm.accuracy

    @property
    def complete(self) -> bool:
        return all((k, "on") in self.arms and self.arms[(k, "on")].complete for k in ("geo", "gsm8k"))

    @property
    def score(self) -> Optional[float]:
        a, b = self.acc("geo", "on"), self.acc("gsm8k", "on")
        return None if a is None or b is None else (a + b) / 2

    @property
    def tokens_per_correct(self) -> float:
        vals = [self.arms[(k, "on")].tokens_per_correct for k in ("geo", "gsm8k") if (k, "on") in self.arms]
        return math.inf if not vals or any(v is None for v in vals) else sum(vals) / len(vals)


def read_arm(path: Path) -> Arm:
    res = json.loads(path.read_text(encoding="utf-8"))
    seed = (res.get("per_seed") or [{}])[0]
    return Arm(seed.get("accuracy"), seed.get("tokens_per_correct"), bool(res.get("complete")))


def load_variants(results_dir: Path, prefix: str, tags: Optional[Sequence[str]] = None) -> Dict[str, Variant]:
    """Every tag with at least one validation result (or the given tags and REFERENCE_TAGS), keyed by tag."""
    found: Dict[str, Dict[Tuple[str, str], Arm]] = {}
    for kind in ("geo", "gsm8k"):
        pat = re.compile(rf"{re.escape(prefix)}_{re.escape(val_stem_prefix(kind))}(.+)_(on|off)\.json")
        for path in sorted(Path(results_dir).glob(f"{prefix}_{val_stem_prefix(kind)}*.json")):
            m = pat.fullmatch(path.name)
            if m and (tags is None or m.group(1) in tags or m.group(1) in REFERENCE_TAGS):
                found.setdefault(m.group(1), {})[(kind, m.group(2))] = read_arm(path)
    return {tag: Variant(tag, arms) for tag, arms in found.items()}


def flagged(v: Variant, base: Optional[Variant]) -> Optional[bool]:
    """GSM8K-val calc-on accuracy more than FLAG_DROP below base calc-off (None: a result is missing)."""
    ref = None if base is None else base.acc("gsm8k", "off")
    own = v.acc("gsm8k", "on")
    return None if ref is None or own is None else own < ref - FLAG_DROP


def pick(variants: Dict[str, Variant], among: Optional[Sequence[str]] = None) -> Tuple[Optional[str], str]:
    """(picked tag, why) among the non-base variants (or the tags in `among`)."""
    base = variants.get("base")
    cands = [v for t, v in variants.items() if t != "base" and (among is None or t in among) and v.complete
             and v.score is not None]
    if not cands:
        return None, "no complete variant with both calculator-on validation results"
    clean = [v for v in cands if flagged(v, base) is False]
    pool, note = (clean, "best unflagged") if clean else (cands, "all variants flagged or base calc-off missing")
    best = min(pool, key=lambda v: (-v.score, v.tokens_per_correct, v.tag))
    return best.tag, note


def _pct(x: Optional[float]) -> str:
    return "-" if x is None else f"{100 * x:.1f}"


def table(variants: Dict[str, Variant]) -> str:
    base = variants.get("base")
    head = ("tag", "geo on", "geo off", "gsm on", "gsm off", "score", "tok/correct on", "flag", "complete")
    lines = [" | ".join(head), " | ".join("---" for _ in head)]
    for tag in sorted(variants, key=lambda t: (t != "base", t)):
        v = variants[tag]
        f = "" if tag == "base" else {True: "GSM8K DROP", False: "", None: "?"}[flagged(v, base)]
        tpc = v.tokens_per_correct
        lines.append(" | ".join((tag, _pct(v.acc("geo", "on")), _pct(v.acc("geo", "off")), _pct(v.acc("gsm8k", "on")),
                                 _pct(v.acc("gsm8k", "off")), _pct(v.score),
                                 "-" if math.isinf(tpc) else f"{tpc:.0f}", f, "yes" if v.complete else "no")))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pick a variant from validation results (never test sets).")
    ap.add_argument("--results-dir", type=Path, required=True, help="local copy of inline_calc/evals")
    ap.add_argument("--model-family", choices=[f for f in FAMILIES if f != "mimo"], required=True)
    ap.add_argument("--tags", nargs="*", default=None, help="variants to compare (default: every one found)")
    args = ap.parse_args(argv)
    variants = load_variants(args.results_dir, get_format(args.model_family).key_prefix, args.tags)
    if not variants:
        raise SystemExit(f"no validation results for {args.model_family} in {args.results_dir}")
    print(table(variants))
    ref = variants.get("sft")
    for t in sorted(variants):
        v = variants[t]
        if t not in REFERENCE_TAGS and ref is not None and v.score is not None and ref.score is not None:
            print(f"{t} vs sft: score {100 * (v.score - ref.score):+.1f} points")
    tag, note = pick(variants, args.tags or None)
    print(f"\npick: {tag} ({note}); score = mean(geo-val acc calc on, GSM8K-val acc calc on), flag = GSM8K-val calc "
          f"on > {100 * FLAG_DROP:.0f} points below base calc off, ties -> fewer tokens per correct")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
