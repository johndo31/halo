"""SFT rows in a target model's native chat format (gpt-oss, Gemma 4) from generate_dataset.py's rows.

generate_dataset.py writes every SFT row in MiMo's message shape (`reasoning_content` + answer-only `content`). It is
left unchanged on purpose: its file digest is part of the MiMo data and SFT step configs (run_modal.py `gen_sha`), so
an edit would make MiMo's finished steps stale. This script converts its `sft_train.jsonl` / `sft_val.jsonl` with
`model_formats.ModelFormat.native_sft_row` (gpt-oss: `thinking` + `content` for the harmony template; Gemma 4, 26B-A4B
and E4B alike: `reasoning_content` + `content` for the thought channel) and writes `sft_train.<data_key>.jsonl` /
`sft_val.<data_key>.jsonl` (data_key gptoss or gemma4) next to them. The reasoning traces, calculator expressions
and prompts are unchanged.

    python projects/inline_calc/render_sft_data.py --model-family gpt-oss --data-dir data/inline_calc

Python 3.12 stdlib only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from model_formats import FAMILIES, get_format


def native_file(data_dir: Path, split: str, family: str) -> Path:
    return Path(data_dir) / f"{split}.{get_format(family).data_key}.jsonl"


def render_split(src: Path, dst: Path, family: str) -> int:
    fmt = get_format(family)
    rows: List[str] = []
    with Path(src).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.dumps(fmt.native_sft_row(json.loads(line)), ensure_ascii=False))
    tmp = Path(dst).with_suffix(".tmp")
    tmp.write_text("".join(r + "\n" for r in rows), encoding="utf-8")
    tmp.replace(dst)
    return len(rows)


def render_all(data_dir: Path, family: str) -> Dict[str, int]:
    if get_format(family).is_mimo:
        raise ValueError("MiMo trains on generate_dataset.py's rows as they are")
    return {split: render_split(Path(data_dir) / f"{split}.jsonl", native_file(data_dir, split, family), family)
            for split in ("sft_train", "sft_val")}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Render generate_dataset.py's SFT rows in a model's native format.")
    ap.add_argument("--model-family", choices=[f for f in FAMILIES if f != "mimo"], required=True)
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory holding sft_train.jsonl and sft_val.jsonl.")
    args = ap.parse_args(argv)
    print(json.dumps(render_all(args.data_dir, args.model_family)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
