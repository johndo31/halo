"""The evaluator's MiMo result fingerprints are unchanged by the model families (eval_inline_calc.run_config).

WORK holds the fingerprints recorded on branch `work` before model_formats.py existed, for representative MiMo command
lines with every default left in place. The calculator fix later added `calc_semantics` to calculator-on run configs
(eval_inline_calc.run_config), so CURRENT holds today's values: the calculator-off cases are unchanged, and the
calculator-on cases differ from WORK only by that one field. Other families add `model_family` and
`chat_template_sha`. Stops at the run config, before any model is loaded. Needs torch (imported by the evaluator) but no weights. Run from
projects/inline_calc:
    python3 test_eval_fingerprints.py

The values are those of the Halo image (Linux, glibc), where every result was produced: the configs stored in the
result files give the same fingerprints (final_s0_sft_on: 1da7cb485e3feefc, final_s0_base_off: a3edaa726e711a68).
On macOS the math library rounds the reference answers of a few trig problems differently in the last digit
(test split: 4 of 150, for example 42.10279664402698 against ...699), which changes the problem digest and with it
every fingerprint of a full problem set, so the test runs on Linux only.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from typing import Any, Dict, List

HAVE_TORCH = importlib.util.find_spec("torch") is not None

CASES: Dict[str, List[str]] = {
    "default": [],
    "calc_off": ["--calc", "off"],
    "sft_on": ["--model", "/mnt/halo/inline_calc/checkpoints/sft-merged", "--calc", "on", "--seeds", "0"],
    "limit": ["--limit", "2", "--max-new-tokens", "4096", "--calc", "off"],
    "rollouts": ["--model", "x", "--calc", "on", "--split", "train", "--per-tier", "150", "--num-generations", "8",
                 "--max-new-tokens", "8192", "--seeds", "101", "--dump-offline-grpo", "o.jsonl", "--train-phrasing"],
}
WORK = {"default": "bfd045fdb0177878", "calc_off": "a3edaa726e711a68", "sft_on": "e28b515b7aa019d5",
        "limit": "f0be0aaf57135de0", "rollouts": "c55e3a9ed9671b2d"}
# After the calculator fix (CALC_SEMANTICS on calculator-on configs); calculator-off values equal WORK.
CURRENT = {"default": "68358d79d9b9d837", "calc_off": "a3edaa726e711a68", "sft_on": "1da7cb485e3feefc",
           "limit": "f0be0aaf57135de0", "rollouts": "9832d6c8c2fafcd1"}


class _Stop(Exception):
    pass


def run_config_of(argv: List[str]) -> Dict[str, Any]:
    import eval_inline_calc as ev

    captured: Dict[str, Any] = {}
    orig = ev.run_config

    def grab(args, records):
        captured["cfg"] = orig(args, records)
        raise _Stop

    ev.run_config = grab
    try:
        ev.main(argv)
    except _Stop:
        pass
    finally:
        ev.run_config = orig
    return captured["cfg"]


@unittest.skipUnless(HAVE_TORCH and sys.platform == "linux", "needs torch, and the Linux math library (see the docstring)")
class TestEvalFingerprints(unittest.TestCase):
    def test_mimo_fingerprints(self) -> None:
        from run_state import config_fingerprint

        got = {name: config_fingerprint(run_config_of(argv)) for name, argv in CASES.items()}
        self.assertEqual(got, CURRENT)
        self.assertEqual(got["default"], config_fingerprint(run_config_of(["--model-family", "mimo"])))

    def test_only_calc_semantics_differs_from_branch_work(self) -> None:
        from calc_coprocessor import CALC_SEMANTICS
        from run_state import config_fingerprint

        for name, argv in CASES.items():
            cfg = run_config_of(argv)
            calc_on = cfg["calc"] != "off"
            self.assertEqual(cfg.pop("calc_semantics", None), CALC_SEMANTICS if calc_on else None, name)
            self.assertEqual(config_fingerprint(cfg), WORK[name], name)

    def test_other_families_add_their_fields(self) -> None:
        for fam in ("gpt-oss", "gemma", "gemma-e4b"):
            cfg = run_config_of(["--model-family", fam, "--calc", "off"])
            self.assertEqual(cfg["model_family"], fam)
            self.assertTrue(cfg["chat_template_sha"])
        self.assertNotIn("model_family", run_config_of([]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
