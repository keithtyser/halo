#!/usr/bin/env python3
"""Freeze a reproducible, SHA-256-verified fresh procedural ML Scientist evaluation panel.

Writes each generated competition's files, ``y_test.npy``, anchors, ``baseline_kind``, and content hashes
to an isolated manifest directory using a dedicated private eval salt (strictly separate from the training
salt), so Arm 0, Arm 1, Arm 2, Arm 3a, and Arm 3b evaluate on the exact same 20 fresh tasks.
Also verifies every generated task accepts a known-good ground-truth submission cleanly.
"""

import argparse
import hashlib
import json
import os
import secrets
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.environments.tasks.ml_scientist.generator import (  # noqa: E402
    DEFAULT_BASELINE_PYTHON,
    generate_competition,
    load_competition_from_manifest,
)
from halo.environments.tasks.ml_scientist.metrics import compute_skill_reward, evaluate_metric  # noqa: E402


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Freeze fresh procedural ML Scientist eval panel to a static manifest.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/keith/halo-scratch/eval_datasets/fresh_frozen"),
        help="Destination directory for frozen manifest.json and task files.",
    )
    parser.add_argument(
        "--salt-file",
        type=Path,
        default=Path("/home/keith/halo-scratch/secrets/fresh_eval_grader_salt.txt"),
        help="Private eval salt file (auto-created chmod 600 if missing; never shared with training).",
    )
    parser.add_argument("--fresh-seed", type=int, default=202601)
    parser.add_argument("--num-fresh", type=int, default=20)
    parser.add_argument("--fresh-tiers", default="1,2,3")
    parser.add_argument("--baseline-python", default=DEFAULT_BASELINE_PYTHON)
    return parser.parse_args()


def _load_or_create_salt(path: Path) -> str:
    if path.is_file():
        salt = path.read_text(encoding="utf-8").strip()
        if salt:
            return salt
    path.parent.mkdir(parents=True, exist_ok=True)
    salt = secrets.token_hex(16)
    fd = os.open(str(path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(salt + "\n")
    return salt


def main() -> None:
    args = parse_args()
    tiers = tuple(int(t.strip()) for t in args.fresh_tiers.split(",") if t.strip())
    salt = _load_or_create_salt(args.salt_file)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks_meta = []
    for idx in range(args.num_fresh):
        seed = args.fresh_seed + idx
        tier = tiers[idx % len(tiers)]
        task_id = f"fresh_t{tier}_s{seed}"
        spec = generate_competition(
            seed=seed,
            tier=tier,
            grader_salt=salt,
            use_sandbox_baseline=True,
            baseline_python=args.baseline_python,
        )

        # Known-good oracle sanity check: confirm grader scores clean ground-truth predictions to reward 1.0!
        gt_score = evaluate_metric(spec.metric_name, spec.y_test, spec.y_test)
        gt_reward = compute_skill_reward(gt_score, spec.s_dummy, spec.s_base, spec.s_ceiling, higher_is_better=spec.higher_is_better)
        if gt_reward < 0.999:
            raise RuntimeError(f"Sanity check failed on {task_id}: oracle reward={gt_reward:.4f} (< 1.0)")

        task_dir = out_dir / task_id
        task_dir.mkdir(parents=True, exist_ok=True)
        files_map: dict[str, str] = {}
        file_hashes: dict[str, str] = {}
        for rel_path, content in sorted(spec.files.items()):
            dest = task_dir / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            raw_bytes = content.encode("utf-8")
            dest.write_bytes(raw_bytes)
            files_map[rel_path] = str(dest.relative_to(out_dir).as_posix())
            file_hashes[rel_path] = _sha256_bytes(raw_bytes)

        y_test_path = task_dir / "y_test.npy"
        np.save(y_test_path, spec.y_test)
        y_hash = _sha256_bytes(y_test_path.read_bytes())

        test_ids_path = task_dir / "test_ids.json"
        test_ids_bytes = json.dumps(list(spec.test_ids)).encode("utf-8")
        test_ids_path.write_bytes(test_ids_bytes)

        entry = {
            "task_id": task_id,
            "suite": "fresh",
            "suite_split": f"tier{tier}",
            "bucket": f"fresh_tier{tier}",
            "seed": seed,
            "tier": tier,
            "domain": spec.domain,
            "task_type": spec.task_type,
            "metric_name": spec.metric_name,
            "target_col": spec.target_col,
            "id_col": spec.id_col,
            "submission_columns": list(spec.submission_columns or (spec.id_col, spec.target_col)),
            "challenges": list(spec.challenges),
            "baseline_kind": spec.baseline_kind,
            "s_dummy": float(spec.s_dummy),
            "s_base": float(spec.s_base),
            "s_ceiling": float(spec.s_ceiling),
            "scoreable": True,
            "problem_md": spec.problem_md,
            "file_paths": files_map,
            "y_test_path": str(y_test_path.relative_to(out_dir).as_posix()),
            "test_ids_path": str(test_ids_path.relative_to(out_dir).as_posix()),
            "sha256": {
                "files": file_hashes,
                "y_test": y_hash,
            },
        }
        tasks_meta.append(entry)
        print(
            f"[{idx + 1:2d}/{args.num_fresh}] {task_id:18s} | {spec.metric_name:8s} | kind={spec.baseline_kind:16s} "
            f"| dummy={spec.s_dummy:.4f} base={spec.s_base:.4f} ceil={spec.s_ceiling:.4f} | oracle_rew={gt_reward:.3f}"
        )

    manifest = {
        "suite": "fresh_frozen",
        "source_revision": f"procedural_frozen_sha256:{_sha256_bytes(salt.encode())[:12]}",
        "fresh_seed": args.fresh_seed,
        "num_tasks": len(tasks_meta),
        "tiers": list(tiers),
        "scoreable": True,
        "tasks": tasks_meta,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Round-trip load verification through load_competition_from_manifest
    for entry in tasks_meta:
        loaded = load_competition_from_manifest(manifest_path, task_id=entry["task_id"])
        assert loaded.metric_name == entry["metric_name"]
        assert len(loaded.y_test) == len(loaded.test_ids)
    print(f"Froze and verified {len(tasks_meta)} fresh procedural tasks -> {manifest_path}")


if __name__ == "__main__":
    main()
