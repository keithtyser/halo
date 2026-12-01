#!/usr/bin/env python
"""Generate clean procedural ML Scientist training and held-out eval prompt JSONL files.

Strictly separates procedural training seeds (default ``10000..10511``) and procedural eval seeds
(default ``90000..90031``) from held-out real-world TabArena/BeyondArena tasks and fresh eval seeds
(e.g. ``202601+``).

Usage:
    python scripts/generate_ml_prompts.py \\
        --train-out /home/keith/halo-scratch/data/ml_train_prompts.jsonl \\
        --eval-out /home/keith/halo-scratch/data/ml_eval_prompts.jsonl
"""

import argparse
import json
from pathlib import Path

DEFAULT_TRAIN_OUT = Path("/home/keith/halo-scratch/data/ml_train_prompts.jsonl")
DEFAULT_EVAL_OUT = Path("/home/keith/halo-scratch/data/ml_eval_prompts.jsonl")

# Curriculum tier schedule: 25% Tier 1 (foundations), 50% Tier 2 (realistic shift/leakage), 25% Tier 3 (hard).
_TRAIN_TIER_PATTERN = (1, 2, 2, 3)
_EVAL_TIER_PATTERN = (1, 2, 2, 3)


def _positive_int(raw: str) -> int:
    val = int(raw)
    if val <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {val}")
    return val


def _build_rows(num_rows: int, seed_start: int, tier_pattern: tuple[int, ...], split_tag: str) -> list[dict]:
    rows: list[dict] = []
    for idx in range(num_rows):
        seed = seed_start + idx
        tier = tier_pattern[idx % len(tier_pattern)]
        prompt = (
            f"Solve this tabular ML competition ({split_tag} task #{idx + 1}, tier {tier}). "
            "Inspect problem.md and data/ files, diagnose any data-shift or leakage hazards, "
            "build an honest leak-free validation pipeline, iterate systematically on feature "
            "engineering and model diversity, log verified experiments, and write a clean "
            "submission.csv."
        )
        rows.append({"prompt": prompt, "seed": seed, "tier": tier})
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate procedural ML Scientist train/eval prompt JSONLs.")
    parser.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN_OUT, help="Training prompts JSONL path.")
    parser.add_argument("--eval-out", type=Path, default=DEFAULT_EVAL_OUT, help="Procedural eval prompts JSONL path.")
    parser.add_argument("--num-train", type=_positive_int, default=512, help="Number of procedural training tasks.")
    parser.add_argument("--num-eval", type=_positive_int, default=32, help="Number of procedural eval tasks.")
    parser.add_argument("--train-seed-start", type=int, default=10000, help="Starting seed for training tasks.")
    parser.add_argument("--eval-seed-start", type=int, default=90000, help="Starting seed for eval tasks.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_end = args.train_seed_start + args.num_train - 1
    eval_end = args.eval_seed_start + args.num_eval - 1
    if not (train_end < args.eval_seed_start or eval_end < args.train_seed_start):
        raise SystemExit(
            f"Train seed range [{args.train_seed_start}, {train_end}] overlaps eval range "
            f"[{args.eval_seed_start}, {eval_end}]."
        )

    train_rows = _build_rows(args.num_train, args.train_seed_start, _TRAIN_TIER_PATTERN, "train")
    eval_rows = _build_rows(args.num_eval, args.eval_seed_start, _EVAL_TIER_PATTERN, "eval")
    _write_jsonl(args.train_out, train_rows)
    _write_jsonl(args.eval_out, eval_rows)
    print(
        f"Wrote {len(train_rows)} procedural train prompts (seeds {args.train_seed_start}..{train_end}) -> {args.train_out}"
    )
    print(
        f"Wrote {len(eval_rows)} procedural eval prompts  (seeds {args.eval_seed_start}..{eval_end}) -> {args.eval_out}"
    )


if __name__ == "__main__":
    main()
