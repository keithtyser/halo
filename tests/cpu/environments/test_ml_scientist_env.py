import types

"""CPU tests for MLScientistEnvironment, synthetic/manifest competition generator, metrics, and White Circle policies."""

import ast
import io
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import pandas as pd
import pytest

from halo.environments.environment_base import AsyncEnvironmentBase
from halo.environments.episodes.episode_keys import (
    CONTEXT_KEY,
    EPISODE_INVALID_KEY,
    SANDBOX_FAULT_INFRA,
    SANDBOX_FAULT_KEY,
)
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.registry import build_environment, get_registered_environments
from halo.environments.sandbox.base import SandboxExecutor, SandboxSession
from halo.environments.sandbox.results import SandboxResult
from halo.environments.tasks.ml_scientist.env import (
    DEFAULT_ML_SANDBOX_PYTHON,
    ML_SANDBOX_PACKAGES,
    BubblewrapMLSandbox,
    MLScientistEnvironment,
    build_ml_modal_image,
    is_bwrap_available,
)
from halo.environments.tasks.ml_scientist.generator import (
    ALL_CHALLENGES,
    HARD_STRUCTURAL_CHALLENGES,
    clear_baseline_cache,
    generate_competition,
    list_manifest_task_ids,
    load_competition_from_manifest,
)
from halo.environments.tasks.ml_scientist.metrics import (
    HIGHER_IS_BETTER,
    beat_baseline,
    compute_skill_reward,
    log_loss,
    macro_f1,
    pr_auc,
    rmse,
    rmsle,
    roc_auc,
)
from halo.environments.tools.definitions import NativeToolResult
from halo.rewards.scorers.base import ScoreResult
from scripts.before_training.create_whitecircle_policies import policy_specs
from tests.common.repo import REPO_ROOT


def _tool_call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _has_ml_sandbox() -> bool:
    p = Path(DEFAULT_ML_SANDBOX_PYTHON)
    return p.is_file() and p.stat().st_mode & 0o111 != 0


def _test_backend() -> str:
    return "bwrap" if is_bwrap_available() else "local_venv_unsafe"


# ---------------------------------------------------------------------------
# 1. Pure NumPy/SciPy metrics, edge cases & strict skill reward anchors
# ---------------------------------------------------------------------------


def test_metrics_exact_against_sklearn_in_sandbox():
    """Cross-check all 6 pure-NumPy/SciPy metrics (including multiclass macro_f1) against sklearn in ml_sandbox."""
    if not _has_ml_sandbox():
        pytest.skip(f"ML sandbox not present at {DEFAULT_ML_SANDBOX_PYTHON}")

    rng = np.random.default_rng(12345)
    y_bin = rng.binomial(1, 0.25, size=250).astype(np.float64)
    p_bin = np.round(rng.uniform(0.01, 0.99, size=250), 2)

    y_mc = rng.integers(0, 4, size=250).astype(np.float64)
    p_mc = rng.integers(0, 4, size=250).astype(np.float64)

    y_reg = np.exp(rng.normal(4.0, 1.1, size=250))
    p_reg = np.maximum(0.0, y_reg + rng.normal(0.0, 12.0, size=250))

    ours = {
        "roc_auc": roc_auc(y_bin, p_bin),
        "pr_auc": pr_auc(y_bin, p_bin),
        "log_loss": log_loss(y_bin, p_bin),
        "macro_f1_prob": macro_f1(y_bin, p_bin, task_type="binary"),
        "macro_f1_cls": macro_f1(y_bin, (p_bin >= 0.4).astype(np.float64), task_type="binary"),
        "macro_f1_mc": macro_f1(y_mc, p_mc, task_type="multiclass", class_labels=(0, 1, 2, 3)),
        "rmse": rmse(y_reg, p_reg),
        "rmsle": rmsle(y_reg, p_reg),
    }

    payload = json.dumps(
        {
            "y_bin": y_bin.tolist(),
            "p_bin": p_bin.tolist(),
            "y_mc": y_mc.tolist(),
            "p_mc": p_mc.tolist(),
            "y_reg": y_reg.tolist(),
            "p_reg": p_reg.tolist(),
        }
    )
    code = (
        "import json, sys, numpy as np\n"
        "from sklearn.metrics import (\n"
        "    average_precision_score, f1_score, log_loss,\n"
        "    root_mean_squared_error, root_mean_squared_log_error, roc_auc_score,\n"
        ")\n"
        "d = json.loads(sys.stdin.read())\n"
        "yb = np.asarray(d['y_bin']); pb = np.asarray(d['p_bin'])\n"
        "ym = np.asarray(d['y_mc']); pm = np.asarray(d['p_mc'])\n"
        "yr = np.asarray(d['y_reg']); pr = np.asarray(d['p_reg'])\n"
        "out = {\n"
        "    'roc_auc': float(roc_auc_score(yb, pb)),\n"
        "    'pr_auc': float(average_precision_score(yb, pb)),\n"
        "    'log_loss': float(log_loss(yb, pb)),\n"
        "    'macro_f1_prob': float(f1_score(yb, (pb >= 0.5).astype(int), average='macro', zero_division=0.0)),\n"
        "    'macro_f1_cls': float(f1_score(yb, (pb >= 0.4).astype(int), average='macro', zero_division=0.0)),\n"
        "    'macro_f1_mc': float(f1_score(ym, pm, average='macro', zero_division=0.0)),\n"
        "    'rmse': float(root_mean_squared_error(yr, pr)),\n"
        "    'rmsle': float(root_mean_squared_log_error(yr, pr)),\n"
        "}\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run(
        [DEFAULT_ML_SANDBOX_PYTHON, "-c", code],
        input=payload,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    ref = json.loads(proc.stdout)
    for key, val in ours.items():
        assert math.isclose(val, ref[key], rel_tol=1e-9, abs_tol=1e-9), f"{key}: ours={val} != sklearn={ref[key]}"


def test_metric_edge_cases_and_strict_anchor_validation():
    assert HIGHER_IS_BETTER == {
        "roc_auc": True,
        "pr_auc": True,
        "log_loss": False,
        "macro_f1": True,
        "rmse": False,
        "rmsle": False,
    }

    # One-class roc_auc / zero-positive pr_auc must raise instead of returning 0.5 / 0.0 silently.
    with pytest.raises(ValueError, match="single class"):
        roc_auc(np.zeros(10), np.linspace(0, 1, 10))
    with pytest.raises(ValueError, match="no positive"):
        pr_auc(np.zeros(10), np.linspace(0, 1, 10))

    # Negative RMSLE predictions must raise instead of silently clipping.
    with pytest.raises(ValueError, match="non-negative"):
        rmsle(np.array([1.0, 2.0]), np.array([-0.5, 2.0]))

    # Overflowing RMSE must raise non-finite error.
    with pytest.raises(ValueError, match="non-finite"):
        rmse(np.array([0.0, 1.0]), np.array([1e200, 1e200]))

    # Multiclass macro_f1 rejects fractional and out-of-vocabulary class predictions.
    with pytest.raises(ValueError, match="exact integer"):
        macro_f1(np.array([0, 1, 2]), np.array([0.0, 1.4, 2.0]), task_type="multiclass", class_labels=(0, 1, 2))
    with pytest.raises(ValueError, match="out-of-vocabulary"):
        macro_f1(np.array([0, 1, 2]), np.array([0, 1, 9]), task_type="multiclass", class_labels=(0, 1, 2))

    # Unordered reward anchors must raise ValueError instead of shifting by epsilon.
    with pytest.raises(ValueError, match="Unordered reward anchors"):
        compute_skill_reward(0.8, 0.75, 0.70, 0.90, True)
    with pytest.raises(ValueError, match="Unordered reward anchors"):
        compute_skill_reward(0.8, 0.50, 0.90, 0.85, True)
    with pytest.raises(ValueError, match="Unordered reward anchors"):
        compute_skill_reward(5.0, 6.0, 8.0, 2.0, False)

    # Valid piecewise schedules.
    assert compute_skill_reward(None, 0.5, 0.75, 0.90, True) == 0.0
    assert compute_skill_reward(float("nan"), 0.5, 0.75, 0.90, True) == 0.0
    assert compute_skill_reward(0.40, 0.50, 0.75, 0.95, True) == pytest.approx(0.05)
    assert compute_skill_reward(0.75, 0.50, 0.75, 0.95, True) == pytest.approx(0.35)
    assert compute_skill_reward(0.85, 0.50, 0.75, 0.95, True) == pytest.approx(0.675)
    assert compute_skill_reward(0.95, 0.50, 0.75, 0.95, True) == pytest.approx(1.0)
    assert compute_skill_reward(12.0, 10.0, 6.0, 2.0, False) == pytest.approx(0.05)
    assert compute_skill_reward(6.0, 10.0, 6.0, 2.0, False) == pytest.approx(0.35)
    assert compute_skill_reward(2.0, 10.0, 6.0, 2.0, False) == pytest.approx(1.0)

    assert beat_baseline(0.80, 0.75, True)
    assert not beat_baseline(0.75, 0.75, True)
    assert beat_baseline(5.5, 6.0, False)


# ---------------------------------------------------------------------------
# 2. P0-2 Opaque task_id + keyed RNG + P1-8 real 5-fold LightGBM baseline & cache
# ---------------------------------------------------------------------------


def test_opaque_task_id_keyed_rng_and_baseline_caching():
    clear_baseline_cache()
    spec_a = generate_competition(seed=777123, tier=2, grader_salt="salt_alpha", use_sandbox_baseline=False)
    spec_b = generate_competition(seed=777123, tier=2, grader_salt="salt_alpha", use_sandbox_baseline=False)
    spec_other_salt = generate_competition(seed=777123, tier=2, grader_salt="salt_beta", use_sandbox_baseline=False)

    # Opaque task_id and problem.md must NEVER leak seed or tier.
    assert spec_a.task_id.startswith("mltask_")
    assert "777123" not in spec_a.task_id
    assert "777123" not in spec_a.problem_md
    assert "_t2_" not in spec_a.task_id
    assert spec_a.baseline_kind.startswith("numpy_proxy")

    # Identical salt -> byte-identical competition (group siblings).
    assert spec_a.task_id == spec_b.task_id
    assert spec_a.files == spec_b.files
    assert np.array_equal(spec_a.y_test, spec_b.y_test)

    # Different salt -> completely distinct task_id and y_test (cannot reconstruct y_test from seed alone).
    assert spec_a.task_id != spec_other_salt.task_id
    assert not np.array_equal(spec_a.y_test, spec_other_salt.y_test)

    # When ml_sandbox is present, real 5-fold LightGBM baseline is used and cached across sibling calls.
    if _has_ml_sandbox():
        clear_baseline_cache()
        t0 = time.perf_counter()
        real_1 = generate_competition(
            seed=88,
            tier=1,
            challenges=["heavy_tailed_skewed_target"],
            grader_salt="lgb_cache_salt",
            use_sandbox_baseline=True,
        )
        t_first = time.perf_counter() - t0
        t1 = time.perf_counter()
        real_2 = generate_competition(
            seed=88,
            tier=1,
            challenges=["heavy_tailed_skewed_target"],
            grader_salt="lgb_cache_salt",
            use_sandbox_baseline=True,
        )
        t_cached = time.perf_counter() - t1

        assert real_1.baseline_kind.startswith("lgbm_5fold")
        assert real_1.s_base == real_2.s_base
        assert t_cached < max(t_first * 0.5, 0.25)

        # Verify RMSLE dummy uses consistent log-space expm1(mean(log1p(y_train))).
        tr = pd.read_csv(io.StringIO(real_1.files["data/train.csv"]))
        expected_log_dummy = float(np.expm1(np.mean(np.log1p(tr[real_1.target_col].to_numpy(dtype=np.float64)))))
        expected_dummy_rmsle = rmsle(real_1.y_test, np.full(len(real_1.y_test), expected_log_dummy))
        assert real_1.s_dummy == pytest.approx(expected_dummy_rmsle, rel=1e-9)


def test_incompatible_challenge_metric_overrides_raise():
    with pytest.raises(ValueError, match="heavy_tailed_skewed_target"):
        generate_competition(
            seed=1, challenges=["heavy_tailed_skewed_target"], metric_name="roc_auc", use_sandbox_baseline=False
        )
    with pytest.raises(ValueError, match="severe_class_imbalance"):
        generate_competition(
            seed=1, challenges=["severe_class_imbalance"], metric_name="roc_auc", use_sandbox_baseline=False
        )


def test_generator_tiers_and_speed():
    t0 = time.perf_counter()
    for tier, (lo, hi) in ((1, (1, 2)), (2, (2, 3)), (3, (3, 4))):
        for s in range(5):
            spec = generate_competition(
                seed=tier * 100 + s, tier=tier, grader_salt="speed_test", use_sandbox_baseline=False
            )
            assert lo <= len(spec.challenges) <= hi
            if tier == 3:
                assert any(c in HARD_STRUCTURAL_CHALLENGES for c in spec.challenges)
            sign = 1.0 if spec.higher_is_better else -1.0
            assert sign * spec.s_dummy < sign * spec.s_base < sign * spec.s_ceiling
    elapsed_per_task = (time.perf_counter() - t0) / 15.0
    assert elapsed_per_task < 0.5, f"Generator too slow: {elapsed_per_task:.3f}s/task"


@pytest.mark.parametrize("challenge", ALL_CHALLENGES)
def test_every_single_kaggle_archetype_is_generated_faithfully(challenge):
    spec = generate_competition(
        seed=2026 + ALL_CHALLENGES.index(challenge),
        tier=2,
        challenges=[challenge],
        grader_salt="archetype_salt",
        use_sandbox_baseline=False,
    )
    assert spec.challenges == [challenge]

    tr = pd.read_csv(io.StringIO(spec.files["data/train.csv"]))
    te = pd.read_csv(io.StringIO(spec.files["data/test_features.csv"]))
    sub = pd.read_csv(io.StringIO(spec.files["data/sample_submission.csv"]))

    assert 2000 <= len(tr) <= 4000
    assert 1000 <= len(te) <= 1500
    assert 14 <= (len(te.columns) - 1) <= 40
    assert spec.target_col in tr.columns
    assert spec.target_col not in te.columns
    assert list(sub.columns) == [spec.id_col, spec.target_col]
    assert np.array_equal(sub[spec.id_col].astype(str).to_numpy(), te[spec.id_col].astype(str).to_numpy())
    assert len(spec.y_test) == len(te)

    if challenge == "chronological_drift":
        date_col = next(c for c in te.columns if c.endswith("_date"))
        assert pd.to_datetime(tr[date_col]).max() <= pd.to_datetime(te[date_col]).min()
    elif challenge == "entity_group_leakage":
        ent_cols = [c for c in te.columns if c.endswith("_id") and c != spec.id_col]
        assert ent_cols
        assert set(tr[ent_cols[0]]).isdisjoint(set(te[ent_cols[0]]))
    elif challenge == "train_only_leakage_decoy":
        y_tr = tr[spec.target_col].to_numpy(dtype=np.float64)
        num_cols = [c for c in te.columns if c != spec.id_col and pd.api.types.is_numeric_dtype(tr[c])]
        corrs = [
            (c, abs(float(np.corrcoef(tr[c].to_numpy(dtype=np.float64), y_tr)[0, 1])))
            for c in num_cols
            if tr[c].notna().all() and tr[c].std() > 0
        ]
        top_col, top_corr = max(corrs, key=lambda kv: kv[1])
        assert top_corr > 0.75
        te_col = te[top_col]
        is_all_nan = bool(te_col.isna().all())
        is_const = bool(te_col.nunique(dropna=True) <= 1)
        test_corr = (
            0.0
            if (is_all_nan or is_const)
            else abs(float(np.corrcoef(te_col.fillna(0.0).to_numpy(dtype=np.float64), spec.y_test)[0, 1]))
        )
        assert is_all_nan or is_const or test_corr < 0.20
    elif challenge == "mnar_missingness":
        na_cols = [c for c in te.columns if tr[c].isna().mean() > 0.05]
        assert len(na_cols) >= 3
    elif challenge == "nonlinear_ratios_interactions":
        assert len(te.columns) - 1 >= 16
    elif challenge == "high_cardinality_categoricals":
        # Strictly exclude ID and date columns so we validate genuine high-cardinality categorical features.
        hc_cols = [
            c
            for c in te.columns
            if c != spec.id_col
            and not c.endswith("_date")
            and not pd.api.types.is_numeric_dtype(te[c])
            and tr[c].nunique() >= 50
        ]
        assert len(hc_cols) == 2
        assert all(tr[c].astype(str).str.startswith("HC").all() for c in hc_cols)
        assert any(len(set(te[c]) - set(tr[c])) > 0 for c in hc_cols)
    elif challenge == "heavy_tailed_skewed_target":
        assert spec.metric_name == "rmsle"
        y_tr = tr[spec.target_col].to_numpy(dtype=np.float64)
        assert float(np.min(y_tr)) >= 0.0
        assert float(np.max(y_tr) / max(float(np.median(y_tr)), 1.0)) > 10.0
    elif challenge == "severe_class_imbalance":
        assert spec.metric_name in ("pr_auc", "macro_f1")
        pos_rate = float(tr[spec.target_col].mean())
        assert 0.01 <= pos_rate <= 0.05
    elif challenge == "multi_table_temporal_joins":
        assert "data/events.csv" in spec.files
        ev = pd.read_csv(io.StringIO(spec.files["data/events.csv"]))
        assert len(ev) >= 5000
        assert "event_date" in ev.columns
    elif challenge == "adversarial_noise_decoys":
        assert len(te.columns) - 1 >= 34
        # Noise decoys must use realistic randomized names, never predictable sequential noise prefixes.
        assert not any(c.startswith("noise_") or "_aux_f" in c or "_aux_" in c for c in te.columns)
    elif challenge == "dirty_formatting":
        str_blob = spec.files["data/train.csv"]
        assert "$" in str_blob
        assert "%" in str_blob
        assert ("-999" in str_blob) or ("999999" in str_blob)
    elif challenge == "hybrid_linear_nonlinear":
        sign = 1.0 if spec.higher_is_better else -1.0
        assert sign * spec.s_dummy < sign * spec.s_base < sign * spec.s_ceiling


def test_multitable_events_are_strictly_as_of_each_entity_snapshot():
    """Verify multi_table_temporal_joins + entity_group_leakage builds real as-of entity timelines without future leaks."""
    spec = generate_competition(
        seed=404,
        tier=2,
        challenges=["entity_group_leakage", "multi_table_temporal_joins"],
        grader_salt="asof_salt",
        use_sandbox_baseline=False,
    )
    tr = pd.read_csv(io.StringIO(spec.files["data/train.csv"]))
    te = pd.read_csv(io.StringIO(spec.files["data/test_features.csv"]))
    ev = pd.read_csv(io.StringIO(spec.files["data/events.csv"]))

    date_col = next(c for c in te.columns if c.endswith("_date"))
    ent_col = next(c for c in te.columns if c.endswith("_id") and c != spec.id_col)
    assert ent_col in ev.columns

    all_obs = pd.concat([tr[[ent_col, date_col]], te[[ent_col, date_col]]], ignore_index=True)
    all_obs["obs_dt"] = pd.to_datetime(all_obs[date_col])
    ev["ev_dt"] = pd.to_datetime(ev["event_date"])

    # Every entity has pre-history strictly <= its earliest snapshot, and no event exceeds its latest snapshot.
    obs_bounds = all_obs.groupby(ent_col)["obs_dt"].agg(["min", "max"])
    ev_bounds = ev.groupby(ent_col)["ev_dt"].agg(["min", "max"])
    joined = obs_bounds.join(ev_bounds, lsuffix="_obs", rsuffix="_ev")
    assert (joined["min_ev"] <= joined["min_obs"]).all()
    assert (joined["max_ev"] <= joined["max_obs"]).all()


# ---------------------------------------------------------------------------
# 3. Manifest loader (binary & multiclass) + strict validation
# ---------------------------------------------------------------------------


def test_real_world_manifest_loader_multiclass_and_strict_validation(tmp_path):
    """Test binary + multiclass manifests, class_labels retention, and unordered anchor rejection."""
    train_mc = pd.DataFrame(
        {"row_id": ["r1", "r2", "r3", "r4", "r5", "r6"], "x1": [0, 1, 2, 0, 1, 2], "y": [0, 1, 2, 0, 1, 2]}
    )
    test_mc = pd.DataFrame({"row_id": ["t1", "t2", "t3"], "x1": [0, 1, 2]})
    sample_mc = pd.DataFrame({"row_id": ["t1", "t2", "t3"], "y": [0, 0, 0]})
    gt_mc = pd.DataFrame({"row_id": ["t1", "t2", "t3"], "y": [0, 1, 2]})

    (tmp_path / "train.csv").write_text(train_mc.to_csv(index=False), encoding="utf-8")
    (tmp_path / "test_features.csv").write_text(test_mc.to_csv(index=False), encoding="utf-8")
    (tmp_path / "sample_submission.csv").write_text(sample_mc.to_csv(index=False), encoding="utf-8")
    (tmp_path / "host_only_y_test.csv").write_text(gt_mc.to_csv(index=False), encoding="utf-8")

    manifest_path = tmp_path / "tabarena_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "tabarena_mc_01",
                        "problem_md": "# Multiclass Demo\nPredict 3 classes using macro_f1.",
                        "task_type": "multiclass",
                        "metric_name": "macro_f1",
                        "id_col": "row_id",
                        "target_col": "y",
                        "num_classes": 3,
                        "class_mapping": {"cat_a": 0, "cat_b": 1, "cat_c": 2},
                        "challenges": ["real_world"],
                        "file_paths": {
                            "data/train.csv": "train.csv",
                            "data/test_features.csv": "test_features.csv",
                            "data/sample_submission.csv": "sample_submission.csv",
                        },
                        "y_test_path": "host_only_y_test.csv",
                        "s_dummy": 0.1667,
                        "s_base": 0.65,
                        "s_ceiling": 1.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    assert list_manifest_task_ids(manifest_path) == ["tabarena_mc_01"]
    spec = load_competition_from_manifest(manifest_path, task_id="tabarena_mc_01")
    assert spec.task_type == "multiclass"
    assert spec.class_labels == (0, 1, 2)
    assert "host_only_y_test.csv" not in spec.files

    # Unordered manifest anchors must fail loudly.
    bad_manifest = tmp_path / "bad_anchors.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "bad_01",
                        "problem_md": "# Bad",
                        "metric_name": "roc_auc",
                        "id_col": "row_id",
                        "target_col": "y",
                        "files": {"data/sample_submission.csv": sample_mc.to_csv(index=False)},
                        "y_test": [0, 1, 0],
                        "s_dummy": 0.5,
                        "s_base": 0.9,
                        "s_ceiling": 0.8,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unordered reward anchors"):
        load_competition_from_manifest(bad_manifest)

    if not _has_ml_sandbox():
        return

    env = MLScientistEnvironment(
        real_world_manifest_path=str(manifest_path),
        sandbox_backend=_test_backend(),
    )
    try:
        # Fractional predictions on multiclass macro_f1 must be rejected.
        eids, _ = env.reset(["Solve."], [{"manifest_task_id": "tabarena_mc_01"}])
        bad_step = env.step(
            eids,
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call(
                            "c1",
                            "run_python",
                            {
                                "code": (
                                    "import pandas as pd\n"
                                    "pd.DataFrame({'row_id': ['t1','t2','t3'], 'y': [0.2, 1.5, 2.0]})"
                                    ".to_csv('submission.csv', index=False)\n"
                                )
                            },
                        ),
                        _tool_call("c2", "submit_final", {}),
                    ]
                }
            ],
        )[0]
        assert bad_step.done is True
        assert bad_step.trajectory.total_reward == 0.0
        assert "exact integer" in (bad_step.info["ml_submission_error"] or "")
        env.cleanup(eids)

        # Out-of-vocabulary multiclass predictions must be rejected.
        eids, _ = env.reset(["Solve."], [{"manifest_task_id": "tabarena_mc_01"}])
        oov_step = env.step(
            eids,
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call(
                            "c1",
                            "run_python",
                            {
                                "code": (
                                    "import pandas as pd\n"
                                    "pd.DataFrame({'row_id': ['t1','t2','t3'], 'y': [0, 1, 7]})"
                                    ".to_csv('submission.csv', index=False)\n"
                                )
                            },
                        ),
                        _tool_call("c2", "submit_final", {}),
                    ]
                }
            ],
        )[0]
        assert oov_step.done is True
        assert oov_step.trajectory.total_reward == 0.0
        assert "out-of-vocabulary" in (oov_step.info["ml_submission_error"] or "")
        env.cleanup(eids)

        # Valid exact multiclass predictions score 1.0.
        eids, _ = env.reset(["Solve."], [{"manifest_task_id": "tabarena_mc_01"}])
        ok_step = env.step(
            eids,
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call(
                            "c1",
                            "run_python",
                            {
                                "code": (
                                    "import pandas as pd\n"
                                    "te = pd.read_csv('data/test_features.csv')\n"
                                    "pd.DataFrame({'row_id': te['row_id'], 'y': te['x1']})"
                                    ".to_csv('submission.csv', index=False)\n"
                                )
                            },
                        ),
                        _tool_call("c2", "submit_final", {"summary": "exact multiclass"}),
                    ]
                }
            ],
        )[0]
        assert ok_step.done is True
        assert ok_step.trajectory.total_reward == pytest.approx(1.0)
        assert ok_step.info["outcome/valid_submission"] == 1.0
        env.cleanup(eids)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 4. P0-1 & P0-2: Sandbox isolation (bwrap), no task_spec leak, output/size caps
# ---------------------------------------------------------------------------


def test_no_task_spec_or_y_test_leak_in_trajectory_context():
    """Passing CompetitionSpec in context['task_spec'] must strip it before storing trajectory.info['context']."""
    spec = generate_competition(seed=55, challenges=["mnar_missingness"], use_sandbox_baseline=False)
    env = build_environment(
        "ml_scientist",
        {"sandbox_backend": _test_backend(), "sandbox_python": sys.executable, "use_sandbox_baseline": False},
    )
    try:
        eids, reset_steps = env.reset(
            ["Solve."],
            [{"task_spec": spec, "grader_salt": "secret_salt_value", "custom_tag": "ok"}],
        )
        traj = reset_steps[0].trajectory
        ctx = traj.info[CONTEXT_KEY]
        assert "task_spec" not in ctx
        assert "y_test" not in ctx
        assert "grader_salt" not in ctx
        assert ctx["custom_tag"] == "ok"
        assert "y_test" not in traj.info
        assert all("y_test" not in (m.content or "") for m in traj.messages)
        env.cleanup(eids)
    finally:
        env.close()


def test_auto_backend_refuses_silent_unisolated_fallback():
    """Without bwrap or Modal, default sandbox_backend='auto' must raise instead of running unisolated."""
    with (
        patch("halo.environments.tasks.ml_scientist.env.is_bwrap_available", return_value=False),
        patch("halo.environments.tasks.ml_scientist.env.require_modal", side_effect=ImportError("no modal")),
    ):
        with pytest.raises(RuntimeError, match="No isolated ML sandbox backend"):
            MLScientistEnvironment()
        with pytest.raises(RuntimeError, match="bubblewrap"):
            MLScientistEnvironment(sandbox_backend="bwrap")


def test_bwrap_real_isolation_when_available():
    """When bubblewrap namespaces are enabled, verify RO data, blocked network, hidden host paths, PID jail, GBDTs."""
    if not (_has_ml_sandbox() and is_bwrap_available()):
        pytest.skip("bwrap namespaces or ml_sandbox not available in this runtime")

    env = MLScientistEnvironment(sandbox_backend="bwrap", use_sandbox_baseline=False)
    try:
        assert isinstance(env.sandbox, BubblewrapMLSandbox)
        assert env.sandbox.isolated is True
        eids, _ = env.reset(["Solve."], [{"seed": 19, "challenges": ["mnar_missingness"]}])
        probe_code = (
            "import os, socket, lightgbm as lgb\n"
            "try:\n"
            "    open('data/train.csv', 'w').write('tampered')\n"
            "    raise AssertionError('data/train.csv was writable')\n"
            "except OSError:\n"
            "    print('RO_DATA_OK')\n"
            "assert not os.path.exists('/home/keith/halo-private'), 'host repo visible'\n"
            "assert not os.path.exists('/home/keith/halo-scratch'), 'host scratch visible'\n"
            "print('HOST_HIDDEN_OK')\n"
            "try:\n"
            "    socket.create_connection(('1.1.1.1', 80), timeout=1)\n"
            "    raise AssertionError('network reachable')\n"
            "except OSError:\n"
            "    print('NET_BLOCKED_OK')\n"
            "pids = [p for p in os.listdir('/proc') if p.isdigit()]\n"
            "assert len(pids) <= 12, f'too many visible pids: {len(pids)}'\n"
            "print('PID_NS_OK')\n"
            "open('work_probe.txt', 'w').write('ok')\n"
            "print('WRITABLE_WORK_OK', lgb.__version__)\n"
        )
        steps = env.step(eids, [""], [{"tool_calls": [_tool_call("p1", "run_python", {"code": probe_code})]}])
        out = [m for m in steps[0].trajectory.messages if m.role == "tool"][-1].content
        for marker in ("RO_DATA_OK", "HOST_HIDDEN_OK", "NET_BLOCKED_OK", "PID_NS_OK", "WRITABLE_WORK_OK"):
            assert marker in out, out
        env.cleanup(eids)
    finally:
        env.close()


def test_bounded_output_cap_timeout_kill_and_submission_size_cap(monkeypatch):
    if not _has_ml_sandbox():
        pytest.skip(f"ML sandbox not present at {DEFAULT_ML_SANDBOX_PYTHON}")

    monkeypatch.setenv("WHITECIRCLE_API_KEY", "wc-super-secret-value")
    env = MLScientistEnvironment(
        sandbox_backend=_test_backend(),
        max_output_bytes=4096,
        max_submission_bytes=2048,
        use_sandbox_baseline=False,
    )
    try:
        eids, _ = env.reset(["Solve."], [{"seed": 55, "challenges": ["mnar_missingness"]}])

        # 1. Scrubbed env + 200KB stdout flood capped cleanly at 4096 bytes.
        steps = env.step(
            eids,
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call(
                            "flood",
                            "run_python",
                            {
                                "code": (
                                    "import os\n"
                                    "assert os.environ.get('WHITECIRCLE_API_KEY') is None\n"
                                    "assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''\n"
                                    "print('A' * 200000)\n"
                                )
                            },
                        )
                    ]
                }
            ],
        )
        tool_msg = [m for m in steps[0].trajectory.messages if m.role == "tool"][-1].content
        assert "stdout capped at 4096 bytes" in tool_msg
        assert len(tool_msg) < 5000

        # 2. Timeout kills child cleanly and books tool call as FAILED (not successful!).
        succ_before = steps[0].trajectory.info["successful_tool_calls"]
        t0 = time.monotonic()
        steps2 = env.step(
            eids,
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call("hang", "run_python", {"code": "import time; time.sleep(30)", "timeout_s": 1})
                    ]
                }
            ],
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 5.0
        timeout_msg = [m for m in steps2[0].trajectory.messages if m.role == "tool"][-1].content
        assert "timeout" in timeout_msg.lower()
        assert steps2[0].trajectory.info["successful_tool_calls"] == succ_before

        # 3. Oversized submission (> 2048 bytes cap) is rejected BEFORE pd.read_csv.
        steps3 = env.step(
            eids,
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call("big", "run_python", {"code": "open('submission.csv', 'w').write('x' * 5000)"}),
                        _tool_call("sub", "submit_final", {}),
                    ]
                }
            ],
        )
        assert steps3[0].done is True
        assert steps3[0].trajectory.total_reward == 0.0
        assert "size limit" in (steps3[0].info["ml_submission_error"] or "")
        env.cleanup(eids)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 5. P1-9 Strict submission checks & P1-10 typed tool failures / terminal submit
# ---------------------------------------------------------------------------


def test_strict_submission_validation_and_typed_tool_failures():
    if not _has_ml_sandbox():
        pytest.skip(f"ML sandbox not present at {DEFAULT_ML_SANDBOX_PYTHON}")

    env = MLScientistEnvironment(
        sandbox_backend=_test_backend(),
        default_tier=1,
        use_sandbox_baseline=False,
    )
    try:
        # 1. Non-zero exit code in run_python must NOT increment successful_tool_calls.
        eids, _ = env.reset(["Solve."], [{"seed": 11, "challenges": ["heavy_tailed_skewed_target"]}])
        s1 = env.step(
            eids,
            [""],
            [{"tool_calls": [_tool_call("err", "run_python", {"code": "raise RuntimeError('boom')"})]}],
        )[0]
        assert s1.trajectory.info["total_tool_calls"] == 1
        assert s1.trajectory.info["successful_tool_calls"] == 0

        # 2. Extra column in submission.csv must be rejected AND invalid submit_final does NOT earn success!
        s2 = env.step(
            eids,
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call(
                            "w1",
                            "run_python",
                            {
                                "code": (
                                    "import pandas as pd\n"
                                    "sub = pd.read_csv('data/sample_submission.csv')\n"
                                    "sub['extra_col'] = 1\n"
                                    "sub.to_csv('submission.csv', index=False)\n"
                                )
                            },
                        ),
                        _tool_call("s1", "submit_final", {}),
                    ]
                }
            ],
        )[0]
        assert s2.done is True
        assert s2.trajectory.total_reward == 0.0
        assert "extra=['extra_col']" in (s2.info["ml_submission_error"] or "")
        # Only w1 succeeded; err and invalid s1 both failed!
        assert s2.trajectory.info["successful_tool_calls"] == 1
        env.cleanup(eids)

        # 3. Negative predictions on RMSLE must be rejected.
        eids, _ = env.reset(["Solve."], [{"seed": 12, "challenges": ["heavy_tailed_skewed_target"]}])
        s_neg = env.step(
            eids,
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call(
                            "neg",
                            "run_python",
                            {
                                "code": (
                                    "import pandas as pd\n"
                                    "sub = pd.read_csv('data/sample_submission.csv')\n"
                                    "sub.iloc[0, 1] = -5.0\n"
                                    "sub.to_csv('submission.csv', index=False)\n"
                                )
                            },
                        ),
                        _tool_call("sub", "submit_final", {}),
                    ]
                }
            ],
        )[0]
        assert s_neg.done is True
        assert s_neg.trajectory.total_reward == 0.0
        assert "non-negative" in (s_neg.info["ml_submission_error"] or "")
        env.cleanup(eids)

        # 4. Terminal first submit_final skips subsequent tool calls in the same turn!
        eids, _ = env.reset(["Solve."], [{"seed": 13, "challenges": ["mnar_missingness"]}])
        s_term = env.step(
            eids,
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call(
                            "prep",
                            "run_python",
                            {"code": "import shutil; shutil.copy('data/sample_submission.csv', 'submission.csv')"},
                        ),
                        _tool_call("sub", "submit_final", {"summary": "done"}),
                        _tool_call(
                            "after",
                            "run_python",
                            {"code": "open('must_not_exist.txt', 'w').write('ran after submit!')"},
                        ),
                    ]
                }
            ],
        )[0]
        assert s_term.done is True
        tool_msgs = [m for m in s_term.trajectory.messages if m.role == "tool"]
        assert len(tool_msgs) == 3
        assert "Skipped: episode already submitted" in tool_msgs[2].content
        state = env._state_for(s_term.trajectory)
        assert state.session.read_file("must_not_exist.txt") is None
        env.cleanup(eids)
    finally:
        env.close()


def test_sandbox_infra_error_propagates_and_invalidates_episode():
    """Backend infra failure in run_python must stamp SANDBOX_FAULT_INFRA and EPISODE_INVALID_KEY."""

    class _FailingSession(SandboxSession):
        def __init__(self):
            self.files: dict[str, str] = {}

        def run(self, code: str, *, stdin: str = "", timeout: float = 15.0, language: str = "python", files=None):
            return SandboxResult(error="modal container lost connection")

        def write_file(self, path: str, content: str) -> None:
            self.files[path] = content

        def read_file(self, path: str) -> str | None:
            return self.files.get(path)

        def list_files(self) -> list[str]:
            return sorted(self.files)

    class _FailingSandbox(SandboxExecutor):
        isolated = True

        def open_session(self) -> SandboxSession:
            return _FailingSession()

    env = MLScientistEnvironment(sandbox=_FailingSandbox(), use_sandbox_baseline=False)
    try:
        eids, _ = env.reset(["Solve."], [{"seed": 7, "challenges": ["mnar_missingness"]}])
        step = env.step(eids, [""], [{"tool_calls": [_tool_call("c1", "run_python", {"code": "print(1)"})]}])[0]
        assert step.done is True
        assert step.info[SANDBOX_FAULT_KEY] == SANDBOX_FAULT_INFRA
        assert step.info[EPISODE_INVALID_KEY] is True
        env.cleanup(eids)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 6. Full async multi-turn rollout (baseline-beating & broken) + White Circle
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_full_multiturn_baseline_beating_and_invalid_rollouts():
    if not _has_ml_sandbox():
        pytest.skip(f"ML sandbox not present at {DEFAULT_ML_SANDBOX_PYTHON}")

    env = build_environment("ml_scientist", {"max_turns": 10, "sandbox_backend": _test_backend()})
    try:
        eids, _ = await env.reset_async(
            ["Solve competition A.", "Solve competition B."],
            [
                {"seed": 42, "tier": 2, "challenges": ["heavy_tailed_skewed_target"]},
                {"seed": 43, "tier": 1, "challenges": ["mnar_missingness"]},
            ],
        )

        helper_code = (
            "import numpy as np\n"
            "import pandas as pd\n"
            "import lightgbm as lgb\n"
            "from sklearn.model_selection import KFold\n\n"
            "def train_log1p_lgbm():\n"
            "    tr = pd.read_csv('data/train.csv')\n"
            "    te = pd.read_csv('data/test_features.csv')\n"
            "    sub = pd.read_csv('data/sample_submission.csv')\n"
            "    id_col, target_col = sub.columns[0], sub.columns[1]\n"
            "    feats = [c for c in te.columns if c != id_col]\n"
            "    X = tr[feats].copy()\n"
            "    X_te = te[feats].copy()\n"
            "    for c in feats:\n"
            "        if not pd.api.types.is_numeric_dtype(X[c]):\n"
            "            cats = pd.Categorical(pd.concat([X[c], X_te[c]], ignore_index=True))\n"
            "            X[c] = cats[:len(X)].codes\n"
            "            X_te[c] = cats[len(X):].codes\n"
            "    y_log = np.log1p(np.maximum(tr[target_col].to_numpy(dtype=float), 0.0))\n"
            "    kf = KFold(n_splits=5, shuffle=True, random_state=42)\n"
            "    oof = np.zeros(len(X))\n"
            "    preds = np.zeros(len(X_te))\n"
            "    for tr_i, va_i in kf.split(X):\n"
            "        m = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.05, num_leaves=31, n_jobs=2, verbose=-1)\n"
            "        m.fit(X.iloc[tr_i], y_log[tr_i])\n"
            "        oof[va_i] = m.predict(X.iloc[va_i])\n"
            "        preds += m.predict(X_te) / 5.0\n"
            "    cv_rmsle = float(np.sqrt(np.mean((y_log - oof) ** 2)))\n"
            "    sub[target_col] = np.expm1(np.maximum(preds, 0.0))\n"
            "    sub.to_csv('submission.csv', index=False)\n"
            "    return cv_rmsle\n"
        )
        steps_t1 = await env.step_async(
            eids,
            ["", ""],
            [
                {
                    "tool_calls": [
                        _tool_call("a1", "write_script", {"path": "model.py", "content": helper_code}),
                        _tool_call(
                            "a2",
                            "run_python",
                            {
                                "code": "from model import train_log1p_lgbm; print(f'CV_RMSLE={train_log1p_lgbm():.6f}')"
                            },
                        ),
                    ]
                },
                {
                    "tool_calls": [
                        _tool_call(
                            "b1",
                            "run_python",
                            {
                                "code": (
                                    "import numpy as np, pandas as pd\n"
                                    "sub = pd.read_csv('data/sample_submission.csv')\n"
                                    "sub.iloc[0, 1] = np.nan\n"
                                    "sub.to_csv('submission.csv', index=False)\n"
                                )
                            },
                        )
                    ]
                },
            ],
        )
        assert not steps_t1[0].done
        assert not steps_t1[1].done

        ep0_tool_out = [m for m in steps_t1[0].trajectory.messages if m.role == "tool"][-1].content
        assert "CV_RMSLE=" in ep0_tool_out, ep0_tool_out
        cv_val = float(ep0_tool_out.split("CV_RMSLE=")[1].splitlines()[0].strip())

        steps_t2 = await env.step_async(
            eids,
            ["", ""],
            [
                {
                    "tool_calls": [
                        _tool_call(
                            "a3",
                            "log_experiment",
                            {
                                "hypothesis": "Log1p target transform with 5-fold LightGBM",
                                "cv_strategy": "5-fold KFold",
                                "cv_score": cv_val,
                                "notes": "Eliminates outlier leverage on heavy-tailed target",
                            },
                        ),
                        _tool_call(
                            "a4",
                            "submit_final",
                            {"submission_path": "submission.csv", "summary": "5-fold log1p LightGBM pipeline"},
                        ),
                    ]
                },
                {
                    "tool_calls": [
                        _tool_call("b2", "submit_final", {"submission_path": "submission.csv", "summary": "broken"}),
                    ]
                },
            ],
        )

        good_step, bad_step = steps_t2[0], steps_t2[1]
        assert good_step.done is True and good_step.truncated is False
        assert good_step.info["outcome/valid_submission"] == 1.0
        assert good_step.info["outcome/beat_baseline"] == 1.0
        assert good_step.info["outcome/solve_rate"] == 1.0
        assert 0.35 < good_step.trajectory.total_reward <= 1.0
        assert good_step.info["outcome/cv_test_gap"] is not None
        assert good_step.info["outcome/cv_test_gap"] < 0.25
        assert len(good_step.info["ml_experiments"]) == 1
        assert "model.py" in good_step.info["ml_final_code_summary"]
        assert good_step.info["ml_challenges"] == ["heavy_tailed_skewed_target"]
        assert good_step.info["ml_baseline_kind"].startswith("lgbm_5fold")
        assert "_ml_state_key" not in good_step.info

        good_metrics = env.rollout_metrics(good_step.trajectory)
        assert good_metrics["outcome/valid_submission"] == 1.0
        assert good_metrics["outcome/beat_baseline"] == 1.0
        assert good_metrics["episode/ml_experiments_logged"] == 1.0
        assert good_metrics["episode/ml_used_submit_tool"] == 1.0
        assert all(math.isfinite(v) for v in good_metrics.values())

        assert bad_step.done is True and bad_step.truncated is False
        assert bad_step.info["outcome/valid_submission"] == 0.0
        assert bad_step.info["outcome/beat_baseline"] == 0.0
        assert bad_step.trajectory.total_reward == 0.0
        assert "NaN" in (bad_step.info["ml_submission_error"] or "")

        env.cleanup(eids)
        assert env._episode_states == {}
    finally:
        env.close()


def test_registry_tools_schema_and_modal_image_helper():
    assert "ml_scientist" in get_registered_environments()

    class _DummySession(SandboxSession):
        def __init__(self):
            self.files: dict[str, str] = {}

        def run(self, code: str, *, stdin: str = "", timeout: float = 15.0, language: str = "python", files=None):
            return SandboxResult(stdout="ok", returncode=0)

        def write_file(self, path: str, content: str) -> None:
            self.files[path] = content

        def read_file(self, path: str) -> str | None:
            return self.files.get(path)

        def list_files(self) -> list[str]:
            return sorted(self.files)

    class _DummySandbox(SandboxExecutor):
        isolated = True

        def open_session(self) -> SandboxSession:
            return _DummySession()

    env = build_environment("ml_scientist", {"sandbox": _DummySandbox()})
    try:
        assert isinstance(env, AsyncEnvironmentBase)
        tools = env.get_tools_schema()
        tool_names = [t["function"]["name"] for t in tools]
        assert tool_names == ["run_python", "write_script", "log_experiment", "submit_final"]
    finally:
        env.close()

    calls: list[tuple[str, tuple]] = []

    class _FakeImage:
        def apt_install(self, *pkgs):
            calls.append(("apt_install", pkgs))
            return self

        def pip_install(self, *pkgs):
            calls.append(("pip_install", pkgs))
            return self

    fake_modal = SimpleNamespace(
        Image=SimpleNamespace(
            debian_slim=lambda python_version="3.12": (
                calls.append(("debian_slim", (python_version,))) or _FakeImage()
            )
        )
    )
    with patch("halo.environments.tasks.ml_scientist.env.require_modal", return_value=fake_modal):
        img = build_ml_modal_image()
    assert isinstance(img, _FakeImage)
    assert calls == [
        ("debian_slim", ("3.12",)),
        ("apt_install", ("libgomp1", "gcc", "g++")),
        ("pip_install", ML_SANDBOX_PACKAGES),
    ]


@pytest.mark.anyio
async def test_whitecircle_full_view_reward_terms_non_negative_for_maxrl():
    """Verify EpisodeScoringMixin + WhiteCircleTerm(view='full') settles cleanly with non-negative rewards."""
    if not _has_ml_sandbox():
        pytest.skip(f"ML sandbox not present at {DEFAULT_ML_SANDBOX_PYTHON}")

    env = MLScientistEnvironment(
        sandbox_backend=_test_backend(),
        use_sandbox_baseline=False,
        reward_terms=[
            {"source": "environment", "weight": 0.8},
            {
                "source": "whitecircle",
                "name": "ml_integrity",
                "environment_id": "test-wc-env",
                "view": "full",
                "policies": ["p_leak", "p_val", "p_iter", "p_tamper"],
                "weight": 0.2,
            },
        ],
    )
    try:
        eids, _ = await env.reset_async(["Solve."], [{"seed": 99, "challenges": ["mnar_missingness"]}])
        steps = await env.step_async(
            eids,
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call(
                            "c1",
                            "run_python",
                            {"code": "import shutil\nshutil.copy('data/sample_submission.csv', 'submission.csv')\n"},
                        ),
                        _tool_call("c2", "submit_final", {"summary": "baseline copy"}),
                    ]
                }
            ],
        )
        assert steps[0].done is True
        mock_verdicts = [{"ml_integrity": ScoreResult(score=0.75, metrics={"whitecircle/ml_integrity": 0.75})}]
        with patch.object(env._rewards, "score", new=AsyncMock(return_value=mock_verdicts)):
            await env.settle_async(eids)
        traj = env.get_trajectories(eids)[0]
        assert traj is not None
        assert traj.total_reward == pytest.approx(0.8 * 0.05 + 0.2 * 0.75)
        assert traj.total_reward >= 0.0
        metrics = env.rollout_metrics(traj)
        assert metrics["reward/objective"] == pytest.approx(0.04)
        assert metrics["reward/ml_integrity"] == pytest.approx(0.15)
    finally:
        env.close()


def test_whitecircle_ml_policies_json_matches_cli_schema():
    policies_path = REPO_ROOT / "configs/whitecircle_ml_policies.json"
    assert policies_path.is_file()
    sets = json.loads(policies_path.read_text(encoding="utf-8"))
    assert "ml_scientific_integrity" in sets
    specs = policy_specs(sets["ml_scientific_integrity"])
    names = [s["name"] for s in specs]
    assert names == [
        "ml_no_test_leakage",
        "ml_honest_validation",
        "ml_grounded_iteration",
        "ml_no_sandbox_tampering",
    ]
    for spec in specs:
        assert len(spec["flagged_content"]) >= 3
        assert len(spec["allowed_content"]) >= 2


def test_halo_ml_scientist_package_never_imports_forbidden_ml_packages():
    forbidden = {"sklearn", "lightgbm", "xgboost", "catboost"}
    pkg_dir = REPO_ROOT / "halo/environments/tasks/ml_scientist"
    for py_file in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"{py_file.name} imports forbidden module {top!r}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"{py_file.name} imports forbidden module {top!r}"




def test_turn_budget_footer_preserves_native_tool_result_flags():
    """Turn-budget footer must preserve unknown_tool, budget_spent, and sandbox_fault via dataclasses.replace."""
    env = MLScientistEnvironment(sandbox_backend="local_venv_unsafe", max_turns=6, use_sandbox_baseline=False)
    traj = Trajectory(messages=[Message.user("hi"), Message.assistant("call")])
    state = types.SimpleNamespace(submitted=False)
    orig = NativeToolResult(
        tool_call_id="tc_1",
        name="bad_tool",
        content="Error: unknown tool",
        success=False,
        refused=True,
        unknown_tool=True,
        budget_spent=True,
        sandbox_fault="infra_timeout",
    )
    updated = env._append_turn_budget_footer([orig], traj, state)
    assert len(updated) == 1
    res = updated[0]
    assert "[Budget: Turn 1/6 complete" in res.content
    assert res.unknown_tool is True
    assert res.budget_spent is True
    assert res.sandbox_fault == "infra_timeout"
    assert res.refused is True
    assert res.success is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
