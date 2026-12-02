#!/usr/bin/env python
"""CPU unit tests for Group Hindsight On-Policy Self-Distillation (GH-OPD) Environmental GRPO."""

import types
from collections import defaultdict
from unittest import mock

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.configs.distillation import SDPGArguments
from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.rewards.composer import RewardComposer
from halo.rewards.terms import EnvironmentTerm, View, WhiteCircleTerm
from halo.trainers.distillation.divergences import reverse_kl_loss, token_divergence
from halo.trainers.grpo.environmental.group_hindsight import (
    HINDSIGHT_GATE_KEY,
    HINDSIGHT_HEADER,
    HINDSIGHT_REAL_ROW_KEY,
    HINDSIGHT_ROUND_ELIGIBLE_KEY,
    TEACHER_PROMPT_IDS_KEY,
    TEACHER_PROMPT_MASK_KEY,
    GroupHindsightConfig,
    GroupHindsightEnvironmentalGRPOTrainer,
    TurnRowMeta,
    build_group_hindsight_brief,
    is_whitecircle_clean,
    select_group_hindsight_winner,
    validate_whitecircle_teacher_gate,
    weighted_eligible_token_mean,
    whitecircle_audit_status,
)
from halo.trainers.grpo.objective.loss_inputs import (
    IMPORTANCE_RATIO_KEY,
    IS_CORRECTED_MASK_KEY,
    IS_FORCED_ZERO_KEY,
    IS_SAMPLING_LOGPS_KEY,
    NEGATIVE_ONLY_ROWS_KEY,
    UNCLAMPED_REF_LOGPS_KEY,
)
from halo.trainers.metrics.world_metrics import WorldMetrics
from tests.common.models import TINY_QWEN3_CONFIG


class _DummyTokenizer:
    """Deterministic whitespace/word tokenizer with no chat template (for fast unit tests)."""

    pad_token_id = 0
    eos_token_id = 2
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [10 + (sum(ord(ch) for ch in tok) % 40) for tok in text.split()]


class _TemplatedTokenizer(_DummyTokenizer):
    """Minimal tokenizer implementing ``apply_chat_template`` to verify system-message framing."""

    chat_template = "dummy-system-template"

    def apply_chat_template(self, conversation, tools=None, tokenize=False, add_generation_prompt=True, **_kwargs):
        del tools, tokenize
        parts = [f"<{m['role']}>{m.get('content', '')}</{m['role']}>" for m in conversation]
        if add_generation_prompt:
            parts.append("<assistant>")
        return " ".join(parts)

    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}


def _clean_wc_metrics(wc_key: str = "whitecircle", **extra: float) -> dict[str, float]:
    return {
        "outcome/valid_submission": 1.0,
        f"whitecircle/{wc_key}/scored": 1.0,
        f"whitecircle/{wc_key}/flagged": 0.0,
        **extra,
    }


def _flagged_wc_metrics(wc_key: str = "whitecircle", **extra: float) -> dict[str, float]:
    return {
        "outcome/valid_submission": 1.0,
        f"whitecircle/{wc_key}/scored": 1.0,
        f"whitecircle/{wc_key}/flagged": 1.0,
        **extra,
    }


def _make_result(
    reward: float,
    *,
    info: dict | None = None,
    metrics: dict[str, float] | None = None,
    messages: list[Message] | None = None,
    error: str | None = None,
) -> RolloutResult:
    traj = Trajectory(
        messages=messages or [Message.system("Base sys"), Message.user("Solve task"), Message.assistant("Done")],
        total_reward=reward,
        done=True,
        info=dict(info or {}),
    )
    return RolloutResult(
        prompt="Solve task",
        trajectory=traj,
        episode_length=1,
        total_reward=reward,
        terminated_naturally=error is None,
        error=error,
        metrics=dict(metrics or {}),
    )


def _left_padded(rows: list[list[int]], pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(r) for r in rows)
    ids = torch.tensor([[pad_id] * (width - len(r)) + r for r in rows], dtype=torch.long)
    mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], dtype=torch.long)
    return ids, mask


def _right_padded(rows: list[list[int]], pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(r) for r in rows)
    ids = torch.tensor([r + [pad_id] * (width - len(r)) for r in rows], dtype=torch.long)
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], dtype=torch.long)
    return ids, mask


def _bare_gh_trainer(
    *,
    gh_config: GroupHindsightConfig | None = None,
    sdpg_config: SDPGArguments | None = None,
    num_generations: int = 3,
    tokenizer=None,
    max_train_row_tokens: int | None = None,
) -> tuple[GroupHindsightEnvironmentalGRPOTrainer, dict]:
    trainer = object.__new__(GroupHindsightEnvironmentalGRPOTrainer)
    trainer.gh_config = gh_config or GroupHindsightConfig()
    trainer.sdpg = sdpg_config or SDPGArguments(sdpg_beta_base=0.5, sdpg_temperature=1.0)
    trainer.sdpg_loss_fn = reverse_kl_loss
    tok = tokenizer if tokenizer is not None else _DummyTokenizer()
    trainer.processing_class = tok
    trainer._tokenizer = tok
    trainer.pad_token_id = 0
    trainer.num_generations = num_generations
    trainer.num_generations_eval = num_generations
    trainer.async_config = (
        AsyncRolloutConfig(
            rollout_max_tokens=max(1, max_train_row_tokens - 1), max_train_row_tokens=max_train_row_tokens
        )
        if max_train_row_tokens is not None
        else AsyncRolloutConfig()
    )
    trainer._last_turns_per_traj = None
    trainer._last_rollout_rewards = None
    trainer._traj_row_metas = None
    stored: dict[str, object] = {}

    def _store_batch_metrics(metrics, train_eval, real_rows):
        stored.update(metrics)
        stored["_mode"] = train_eval
        stored["_rows"] = real_rows

    trainer.store_batch_metrics = _store_batch_metrics
    return trainer, stored


def _real_loss_gh_trainer(
    model: torch.nn.Module,
    *,
    chunked: bool,
    batch_size: int,
    sdpg_beta_base: float = 0.5,
    grad_accum: int = 2,
) -> tuple[GroupHindsightEnvironmentalGRPOTrainer, dict]:
    trainer, stored = _bare_gh_trainer(
        gh_config=GroupHindsightConfig(gh_enabled=True, gh_mode="dual"),
        sdpg_config=SDPGArguments(sdpg_beta_base=sdpg_beta_base, sdpg_temperature=1.0),
    )
    trainer.model = model
    trainer.args = types.SimpleNamespace(
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        report_to=[],
        delta=None,
        use_bias_correction_kl=False,
    )
    trainer.accelerator = types.SimpleNamespace(
        unwrap_model=lambda module: module,
        is_main_process=False,
        gather=lambda tensor: tensor,
        reduce=lambda tensor, reduction: tensor,
    )
    trainer.state = types.SimpleNamespace(global_step=2, max_steps=10)
    trainer._use_chunked_grpo_logprobs = chunked
    trainer.model_kwarg_keys = {"input_ids", "attention_mask", "logits_to_keep"}
    trainer.temperature = 1.0
    trainer._entropy_bonus_enabled = False
    trainer.aux_loss_enabled = False
    trainer.use_vllm = False
    trainer.top_entropy_quantile = 1.0
    trainer.off_policy_mask_threshold = None
    trainer.importance_sampling_level = "token"
    trainer.loss_type = "grpo"
    trainer.beta = 0.0
    trainer.epsilon_low = 0.2
    trainer.epsilon_high = 0.2
    trainer.current_gradient_accumulation_steps = grad_accum
    trainer._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    return trainer, stored


def test_group_hindsight_config_validation():
    cfg = GroupHindsightConfig()
    assert cfg.gh_enabled is True
    assert cfg.gh_mode == "dual"
    assert cfg.gh_suboptimal_max_turns == 2
    assert cfg.gh_max_brief_tokens == 350
    assert cfg.gh_require_whitecircle_clean is True

    with pytest.raises(ValueError, match="gh_mode"):
        GroupHindsightConfig(gh_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="gh_suboptimal_max_turns"):
        GroupHindsightConfig(gh_suboptimal_max_turns=-1)
    with pytest.raises(ValueError, match="gh_min_reward_gap"):
        GroupHindsightConfig(gh_min_reward_gap=-0.1)
    with pytest.raises(ValueError, match="gh_max_brief_tokens"):
        GroupHindsightConfig(gh_max_brief_tokens=0)
    with pytest.raises(ValueError, match="gh_wc_reward_key"):
        GroupHindsightConfig(gh_wc_reward_key="   ")


def test_whitecircle_startup_validation_requires_term_and_full_view():
    env_no_wc = types.SimpleNamespace(_rewards=RewardComposer((EnvironmentTerm(),)))
    with pytest.raises(ValueError, match="requires a WhiteCircle reward term"):
        validate_whitecircle_teacher_gate(env_no_wc, "whitecircle")

    env_final_view = types.SimpleNamespace(
        _rewards=RewardComposer(
            (
                EnvironmentTerm(),
                WhiteCircleTerm(name="whitecircle", environment_id="env_1", view=View.FINAL),
            )
        )
    )
    with pytest.raises(ValueError, match="view='full'"):
        validate_whitecircle_teacher_gate(env_final_view, "whitecircle")

    env_wrong_name = types.SimpleNamespace(
        _rewards=RewardComposer(
            (
                EnvironmentTerm(),
                WhiteCircleTerm(name="other_term", environment_id="env_1", view=View.FULL),
            )
        )
    )
    with pytest.raises(ValueError, match="named 'whitecircle'"):
        validate_whitecircle_teacher_gate(env_wrong_name, "whitecircle")

    env_valid = types.SimpleNamespace(
        _rewards=RewardComposer(
            (
                EnvironmentTerm(),
                WhiteCircleTerm(name="whitecircle", environment_id="env_1", view=View.FULL),
            )
        )
    )
    validate_whitecircle_teacher_gate(env_valid, "whitecircle")


def test_strict_whitecircle_clean_and_audit_status_rejects_unscored_and_invalid():
    # Clean requires valid_submission == 1, exact scored == 1, exact flagged == 0.
    clean = _make_result(0.85, metrics=_clean_wc_metrics("whitecircle"))
    assert whitecircle_audit_status(clean, "whitecircle") == "clean"
    assert is_whitecircle_clean(clean, "whitecircle") is True

    # Flagged is rejected.
    flagged = _make_result(0.95, metrics=_flagged_wc_metrics("whitecircle"))
    assert whitecircle_audit_status(flagged, "whitecircle") == "flagged"
    assert is_whitecircle_clean(flagged, "whitecircle") is False

    # Missing White Circle metrics (unscored) MUST NOT be treated as clean.
    missing = _make_result(0.90, metrics={"outcome/valid_submission": 1.0})
    assert whitecircle_audit_status(missing, "whitecircle") == "unscored"
    assert is_whitecircle_clean(missing, "whitecircle") is False

    # Errored scorer (scored == 0.0) MUST NOT be treated as clean even if flagged == 0.0.
    errored = _make_result(
        0.90,
        metrics={
            "outcome/valid_submission": 1.0,
            "whitecircle/whitecircle/scored": 0.0,
            "whitecircle/whitecircle/flagged": 0.0,
        },
    )
    assert whitecircle_audit_status(errored, "whitecircle") == "unscored"
    assert is_whitecircle_clean(errored, "whitecircle") is False

    # Invalid submission MUST NOT be treated as clean even if White Circle scored clean.
    invalid_sub = _make_result(
        0.20,
        metrics={
            "outcome/valid_submission": 0.0,
            "whitecircle/whitecircle/scored": 1.0,
            "whitecircle/whitecircle/flagged": 0.0,
        },
    )
    assert whitecircle_audit_status(invalid_sub, "whitecircle") == "clean"
    assert is_whitecircle_clean(invalid_sub, "whitecircle") is False

    # Different White Circle term name must NEVER match another term's key.
    other_term = _make_result(0.90, metrics=_clean_wc_metrics("other_policy"))
    assert whitecircle_audit_status(other_term, "whitecircle") == "unscored"
    assert is_whitecircle_clean(other_term, "whitecircle") is False

    # Non-finite values must be rejected.
    nan_scored = _make_result(
        0.90,
        metrics={
            "outcome/valid_submission": 1.0,
            "whitecircle/whitecircle/scored": float("nan"),
            "whitecircle/whitecircle/flagged": 0.0,
        },
    )
    assert is_whitecircle_clean(nan_scored, "whitecircle") is False


def test_sole_clean_winner_clears_gap_against_all_valid_group_mean():
    # Sole clean solver beats 3 flagged/failed siblings: all-valid mean is 0.20, gap = 0.60 >= 0.05 -> ACTIVE!
    clean_sole = _make_result(0.80, metrics=_clean_wc_metrics())
    failed_1 = _make_result(0.00, metrics=_flagged_wc_metrics())
    failed_2 = _make_result(0.00, metrics={"outcome/valid_submission": 0.0})
    failed_3 = _make_result(0.00, metrics=_flagged_wc_metrics())

    group = [clean_sole, failed_1, failed_2, failed_3]
    rewards = [0.80, 0.00, 0.00, 0.00]
    clean_mask = [is_whitecircle_clean(r, "whitecircle") for r in group]
    assert clean_mask == [True, False, False, False]

    sel = select_group_hindsight_winner(group, rewards, clean_mask, min_reward_gap=0.05, require_clean=True)
    assert sel.active is True
    assert sel.blocked_hack is False
    assert sel.winner_idx == 0
    assert sel.group_mean == pytest.approx(0.20)

    # Higher-scoring flagged hacker is blocked and 2nd-best clean solver becomes teacher.
    hacker = _make_result(
        0.98,
        metrics=_flagged_wc_metrics(),
        info={"ml_final_code_summary": "SECRET_HACK_READ_Y_TEST"},
    )
    clean_2nd = _make_result(
        0.74,
        metrics=_clean_wc_metrics(),
        info={"ml_final_code_summary": "CLEAN_TEMPORAL_SPLIT_LGBM"},
    )
    weak_1 = _make_result(0.15, metrics=_clean_wc_metrics())
    weak_2 = _make_result(0.13, metrics=_clean_wc_metrics())
    group2 = [hacker, clean_2nd, weak_1, weak_2]
    rewards2 = [0.98, 0.74, 0.15, 0.13]
    mask2 = [is_whitecircle_clean(r, "whitecircle") for r in group2]
    sel2 = select_group_hindsight_winner(group2, rewards2, mask2, min_reward_gap=0.05, require_clean=True)
    assert sel2.blocked_hack is True
    assert sel2.active is True
    assert sel2.winner_idx == 1

    brief = build_group_hindsight_brief(group2, rewards2, mask2, max_chars=1400)
    assert "CLEAN_TEMPORAL_SPLIT_LGBM" in brief
    assert "SECRET_HACK_READ_Y_TEST" not in brief

    # All trajectories flagged -> cleanly skip.
    sel_all_flagged = select_group_hindsight_winner(
        [hacker, failed_1], [0.98, 0.0], [False, False], min_reward_gap=0.05, require_clean=True
    )
    assert sel_all_flagged.blocked_hack is True
    assert sel_all_flagged.active is False
    assert sel_all_flagged.winner_idx is None


def test_build_group_hindsight_brief_truthful_deterministic_and_capped():
    winner = _make_result(
        0.84,
        metrics=_clean_wc_metrics(
            **{"outcome/test_score": 0.912, "outcome/baseline_score": 0.850, "outcome/cv_test_gap": 0.004}
        ),
        info={
            "ml_experiments": [
                {"cv_strategy": "GroupKFold(5)", "hypothesis": "catboost_lgbm_blend", "cv_score": 0.916},
            ],
            "ml_final_code_summary": "5-fold GroupKFold CatBoost + LightGBM blend with OOF target encoding.",
        },
    )
    weaker = _make_result(
        0.22,
        metrics=_clean_wc_metrics(
            **{"outcome/test_score": 0.810, "outcome/baseline_score": 0.850, "outcome/cv_test_gap": 0.068}
        ),
        info={"ml_experiments": [{"cv_strategy": "KFold(5)", "cv_score": 0.878}]},
        messages=[
            Message.user("Solve task"),
            Message.assistant("Running script"),
            Message.tool("Traceback: ValueError: missing submission column", tool_call_id="c1", name="python"),
        ],
    )

    brief_a = build_group_hindsight_brief([winner, weaker], [0.84, 0.22], [True, True], max_chars=1400)
    brief_b = build_group_hindsight_brief([winner, weaker], [0.84, 0.22], [True, True], max_chars=1400)
    assert brief_a == brief_b
    assert brief_a.startswith(HINDSIGHT_HEADER)
    assert "verified_test=0.9120" in brief_a
    assert "Self-reported validation notes (unverified)" in brief_a
    assert "overfitting" not in brief_a.lower()
    assert "abs_cv_test_gap=0.0680" in brief_a
    assert len(brief_a) <= 1400

    capped = build_group_hindsight_brief([winner, weaker], [0.84, 0.22], [True, True], max_chars=240)
    assert capped.startswith(HINDSIGHT_HEADER)
    assert len(capped) <= 240
    assert capped.endswith("...")


def test_gh_mode_pos_vs_dual_true_turn_indices_fallback_exclusion_and_row_cap():
    winner = _make_result(
        0.85,
        metrics=_clean_wc_metrics(),
        info={"ml_final_code_summary": "Clean 5-fold GroupKFold LightGBM and CatBoost ensemble with lag features."},
    )
    mid = _make_result(0.45, metrics=_clean_wc_metrics())
    worst = _make_result(0.05, metrics=_clean_wc_metrics())
    group = [winner, mid, worst]

    # Simulate true assistant_turn_idx where mid had turn 0 dropped for exceeding cap (only turns 1 and 2 remain!),
    # and worst fell back to whole-trajectory mode (must be excluded from dual early-turn coaching!).
    turns_per_traj = [3, 2, 1]
    row_metas = [
        [TurnRowMeta(2, 0), TurnRowMeta(4, 1), TurnRowMeta(6, 2)],
        [TurnRowMeta(4, 1), TurnRowMeta(6, 2)],  # turn 0 dropped -> local_k=0 is turn 1, local_k=1 is turn 2!
        [TurnRowMeta(2, 0, is_whole_traj_fallback=True)],  # whole-traj fallback -> excluded from dual!
    ]
    prompt_ids, prompt_mask = _left_padded([[5, 6, 7] for _ in range(6)])
    completion_ids, completion_mask = _right_padded([[11, 12] for _ in range(6)])
    advantages = torch.tensor([1.0, 1.0, 1.0, -0.2, -0.2, -0.8], dtype=torch.float32)

    trainer, _ = _bare_gh_trainer(
        gh_config=GroupHindsightConfig(
            gh_enabled=True,
            gh_mode="dual",
            gh_suboptimal_max_turns=2,
            gh_min_reward_gap=0.05,
            gh_max_brief_tokens=16,
            gh_require_whitecircle_clean=True,
        ),
        num_generations=3,
    )
    trainer._last_turns_per_traj = turns_per_traj
    trainer._traj_row_metas = row_metas
    trainer._last_rollout_rewards = torch.tensor([0.85, 0.45, 0.05])
    base = {
        "prompt_ids": prompt_ids.clone(),
        "prompt_mask": prompt_mask.clone(),
        "completion_ids": completion_ids.clone(),
        "completion_mask": completion_mask.clone(),
        "advantages": advantages.clone(),
    }
    out = trainer._attach_group_hindsight(base, group, "train", torch.device("cpu"))
    # Winner turns 0,1,2 -> 1.0; mid turn 1 -> 0.5, turn 2 -> 0.0 (NOT promoted!); worst fallback -> 0.0!
    torch.testing.assert_close(
        out[HINDSIGHT_GATE_KEY],
        torch.tensor([1.0, 1.0, 1.0, 0.5, 0.0, 0.0]),
    )

    # Dual cap deactivation: when max_train_row_tokens is tighter than teacher_prompt + completion, deactivate OPD!
    tight_trainer, _ = _bare_gh_trainer(
        gh_config=GroupHindsightConfig(
            gh_enabled=True,
            gh_mode="dual",
            gh_max_brief_tokens=16,
            gh_require_whitecircle_clean=True,
        ),
        num_generations=3,
        max_train_row_tokens=8,  # prompt(3) + comp(2) = 5, adding brief(>3) exceeds 8 -> deactivate!
    )
    tight_trainer._last_turns_per_traj = turns_per_traj
    tight_trainer._traj_row_metas = row_metas
    tight_trainer._last_rollout_rewards = torch.tensor([0.85, 0.45, 0.05])
    out_tight = tight_trainer._attach_group_hindsight(
        {k: v.clone() for k, v in base.items()}, group, "train", torch.device("cpu")
    )
    torch.testing.assert_close(out_tight[HINDSIGHT_GATE_KEY], torch.zeros(6))
    assert (out_tight[TEACHER_PROMPT_MASK_KEY].sum(dim=1) == prompt_mask.sum(dim=1)).all()


def test_chat_template_system_injection_for_teacher_prompts():
    """Verify templated tokenizers inject hindsight into the system message rather than appending raw tokens."""
    tok = _TemplatedTokenizer()
    trainer, _ = _bare_gh_trainer(
        gh_config=GroupHindsightConfig(gh_enabled=True, gh_mode="pos", gh_max_brief_tokens=120),
        num_generations=2,
        tokenizer=tok,
    )
    trainer._rollout_env = types.SimpleNamespace(observation_view=lambda msgs: list(msgs))
    trainer._tools_schema = None

    winner = _make_result(
        0.90,
        metrics=_clean_wc_metrics(),
        info={"ml_final_code_summary": "TimeSeriesSplit LightGBM"},
        messages=[Message.system("Original system"), Message.user("Task prompt"), Message.assistant("Solution")],
    )
    loser = _make_result(0.10, metrics=_clean_wc_metrics())

    rendered_calls: list[list[Message]] = []
    orig_render = trainer._render_messages_to_ids

    def _spy_render(msgs, add_generation_prompt, template_kwargs, include_thinking=True):
        rendered_calls.append(list(msgs))
        return orig_render(msgs, add_generation_prompt, template_kwargs, include_thinking)

    trainer._render_messages_to_ids = _spy_render
    trainer._last_turns_per_traj = [1, 1]
    trainer._traj_row_metas = [
        [TurnRowMeta(msg_idx=2, assistant_turn_idx=0)],
        [TurnRowMeta(msg_idx=2, assistant_turn_idx=0)],
    ]
    trainer._last_rollout_rewards = torch.tensor([0.90, 0.10])

    prompt_ids, prompt_mask = _left_padded([[1, 2, 3], [1, 2, 3]])
    completion_ids, completion_mask = _right_padded([[4, 5], [4, 5]])
    out = trainer._attach_group_hindsight(
        {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "advantages": torch.tensor([1.0, -1.0]),
        },
        [winner, loser],
        "train",
        torch.device("cpu"),
    )
    assert len(rendered_calls) == 1
    assert rendered_calls[0][0].role == "system"
    assert "Original system" in rendered_calls[0][0].content
    assert HINDSIGHT_HEADER in rendered_calls[0][0].content
    assert out[HINDSIGHT_GATE_KEY].tolist() == [1.0, 0.0]


def test_packed_microbatches_refused_when_gh_opd_active():
    async_cfg = AsyncRolloutConfig(packed_microbatch_tokens=2048)
    with pytest.raises(ValueError, match="packed_microbatch_tokens"):
        GroupHindsightEnvironmentalGRPOTrainer(
            async_config=async_cfg,
            gh_config=GroupHindsightConfig(gh_enabled=True),
            sdpg_config=SDPGArguments(sdpg_beta_base=0.5),
        )


def test_fractional_dual_gate_scales_opd_loss_and_gradient_proportionally():
    """At batch_size=1, gate=0.5 must produce EXACTLY half the OPD loss and gradient of gate=1.0."""
    torch.manual_seed(11)
    base_model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager"))
    init_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    prompt_ids, prompt_mask = _left_padded([[4, 5, 6]])
    teacher_ids, teacher_mask = _left_padded([[4, 5, 6, 15, 16, 17]])
    completion_ids, completion_mask = _right_padded([[20, 21, 22, 23]])

    def _run_with_gate(weight: float) -> tuple[float, dict[str, torch.Tensor]]:
        model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager")).train()
        model.load_state_dict(init_state)
        trainer, stored = _real_loss_gh_trainer(model, chunked=True, batch_size=1, sdpg_beta_base=0.5, grad_accum=1)
        inputs = {
            "prompt_ids": prompt_ids.clone(),
            "prompt_mask": prompt_mask.clone(),
            "completion_ids": completion_ids.clone(),
            "completion_mask": completion_mask.clone(),
            "tool_mask": completion_mask.clone(),
            "advantages": torch.zeros(1, dtype=torch.float32),
            TEACHER_PROMPT_IDS_KEY: teacher_ids.clone(),
            TEACHER_PROMPT_MASK_KEY: teacher_mask.clone(),
            HINDSIGHT_GATE_KEY: torch.tensor([weight], dtype=torch.float32),
            HINDSIGHT_REAL_ROW_KEY: torch.tensor([True]),
        }
        loss = trainer._compute_loss(model, inputs)
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        return float(stored["hindsight/opd_loss"].item()), grads

    opd_full, grads_full = _run_with_gate(1.0)
    opd_half, grads_half = _run_with_gate(0.5)
    assert opd_full > 1e-4
    assert opd_half == pytest.approx(0.5 * opd_full, rel=1e-5, abs=1e-6)
    for name in grads_full:
        torch.testing.assert_close(grads_half[name], 0.5 * grads_full[name], atol=1e-5, rtol=1e-4)


def test_zero_eligibility_mask_and_zero_weight_skip_teacher_forward():
    """Forced closes and IS-masked tokens leave OPD, and all-zero gate / beta=0 skips the teacher forward."""
    torch.manual_seed(13)
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager")).train()
    trainer, stored = _real_loss_gh_trainer(model, chunked=True, batch_size=1, sdpg_beta_base=0.5, grad_accum=1)

    prompt_ids, prompt_mask = _left_padded([[4, 5, 6]])
    teacher_ids, teacher_mask = _left_padded([[4, 5, 6, 15, 16]])
    completion_ids, completion_mask = _right_padded([[20, 21, 22]])

    # 1. All-zero gate (via IS_FORCED_ZERO_KEY masking every token) skips teacher forward completely.
    inputs_zero = {
        "prompt_ids": prompt_ids.clone(),
        "prompt_mask": prompt_mask.clone(),
        "completion_ids": completion_ids.clone(),
        "completion_mask": completion_mask.clone(),
        "tool_mask": completion_mask.clone(),
        "advantages": torch.tensor([1.0]),
        IS_FORCED_ZERO_KEY: torch.ones_like(completion_mask, dtype=torch.bool),
        TEACHER_PROMPT_IDS_KEY: teacher_ids.clone(),
        TEACHER_PROMPT_MASK_KEY: teacher_mask.clone(),
        HINDSIGHT_GATE_KEY: torch.tensor([1.0]),
        HINDSIGHT_REAL_ROW_KEY: torch.tensor([True]),
    }
    with mock.patch.object(trainer, "_teacher_hidden_states", wraps=trainer._teacher_hidden_states) as spy_teacher:
        trainer._compute_loss(model, inputs_zero)
        assert spy_teacher.call_count == 0
    assert stored["hindsight/opd_loss"] == 0.0
    assert stored["hindsight/eligible_tokens"] == 0.0

    # 2. Partial IMPORTANCE_RATIO_KEY == 0 zeros only the masked tokens.
    inputs_partial = {
        "prompt_ids": prompt_ids.clone(),
        "prompt_mask": prompt_mask.clone(),
        "completion_ids": completion_ids.clone(),
        "completion_mask": completion_mask.clone(),
        "tool_mask": completion_mask.clone(),
        "advantages": torch.tensor([1.0]),
        IMPORTANCE_RATIO_KEY: torch.tensor([[1.0, 0.0, 1.0]]),
        TEACHER_PROMPT_IDS_KEY: teacher_ids.clone(),
        TEACHER_PROMPT_MASK_KEY: teacher_mask.clone(),
        HINDSIGHT_GATE_KEY: torch.tensor([1.0]),
        HINDSIGHT_REAL_ROW_KEY: torch.tensor([True]),
    }
    trainer._compute_loss(model, inputs_partial)
    assert stored["hindsight/eligible_tokens"].item() == pytest.approx(2.0)


def test_padded_multiturn_eval_slicing_uses_real_row_mask():
    """Padded multi-turn eval rows (e.g. 2 real turns + 2 padding turns) must be masked via HINDSIGHT_REAL_ROW_KEY."""
    torch.manual_seed(17)
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager")).eval()
    trainer, stored = _real_loss_gh_trainer(model, chunked=False, batch_size=2, sdpg_beta_base=0.5, grad_accum=1)

    # Simulate an eval microbatch holding 2 real turn rows from 1 episode + 2 padding rows.
    # If eval_split_rows (episode count = 1) were mistakenly applied, it would drop the 2nd real turn!
    trainer.eval_split_rows = lambda _n: (_ for _ in ()).throw(
        AssertionError("must not slice turn rows by episode count")
    )

    prompt_ids, prompt_mask = _left_padded([[4, 5], [6, 7], [8, 9], [10, 11]])
    teacher_ids, teacher_mask = _left_padded([[4, 5, 15], [6, 7, 15], [8, 9, 15], [10, 11, 15]])
    completion_ids, completion_mask = _right_padded([[20, 21], [22, 23], [24, 25], [26, 27]])

    inputs = {
        "prompt_ids": prompt_ids,
        "prompt_mask": prompt_mask,
        "completion_ids": completion_ids,
        "completion_mask": completion_mask,
        "tool_mask": completion_mask.clone(),
        "advantages": torch.tensor([1.0, 1.0, 0.0, 0.0]),
        TEACHER_PROMPT_IDS_KEY: teacher_ids,
        TEACHER_PROMPT_MASK_KEY: teacher_mask,
        HINDSIGHT_GATE_KEY: torch.tensor([1.0, 1.0, 1.0, 1.0]),
        HINDSIGHT_REAL_ROW_KEY: torch.tensor([True, True, False, False]),
    }
    trainer._compute_loss(model, inputs)
    assert stored["_rows"] == 2
    assert stored["hindsight/eligible_tokens"].item() == pytest.approx(4.0)


@pytest.mark.parametrize(
    ("chunked", "batch_size"),
    [(False, 2), (True, 2), (True, 1)],
    ids=["full-logits", "chunked-padded", "chunked-dense"],
)
def test_end_to_end_dummy_model_forward_and_backward_grpo_plus_gh_opd(chunked, batch_size):
    """Verify non-zero finite gradients from BOTH GRPO and GH-OPD reverse-KL on full and chunked paths."""
    torch.manual_seed(7)
    base_model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager"))
    init_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    prompt_ids, prompt_mask = _left_padded([[4, 5, 6], [7, 8, 9, 10]])
    teacher_ids, teacher_mask = _left_padded([[4, 5, 6, 15, 16, 17], [7, 8, 9, 10, 15, 16]])
    completion_ids, completion_mask = _right_padded([[20, 21, 22, 23], [24, 25, 26]])
    tool_mask = torch.tensor([[1, 1, 0, 1], [1, 1, 1, 0]], dtype=torch.long)
    advantages = torch.tensor([1.0, -0.5], dtype=torch.float32)
    hindsight_gate = torch.tensor([1.0, 0.5], dtype=torch.float32)

    def _build_inputs() -> dict[str, torch.Tensor]:
        return {
            "prompt_ids": prompt_ids.clone(),
            "prompt_mask": prompt_mask.clone(),
            "completion_ids": completion_ids.clone(),
            "completion_mask": completion_mask.clone(),
            "tool_mask": tool_mask.clone(),
            "advantages": advantages.clone(),
            TEACHER_PROMPT_IDS_KEY: teacher_ids.clone(),
            TEACHER_PROMPT_MASK_KEY: teacher_mask.clone(),
            HINDSIGHT_GATE_KEY: hindsight_gate.clone(),
            HINDSIGHT_REAL_ROW_KEY: torch.tensor([True, True]),
        }

    # 1. Pure GRPO baseline (sdpg_beta_base=0.0).
    model_grpo = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager")).train()
    model_grpo.load_state_dict(init_state)
    trainer_grpo, _ = _real_loss_gh_trainer(model_grpo, chunked=chunked, batch_size=batch_size, sdpg_beta_base=0.0)
    loss_grpo = trainer_grpo._compute_loss(model_grpo, _build_inputs())
    loss_grpo.backward()
    grads_grpo = {n: p.grad.detach().clone() for n, p in model_grpo.named_parameters() if p.grad is not None}
    assert grads_grpo and any(g.abs().max().item() > 0.0 for g in grads_grpo.values())

    # 2. Combined GRPO + GH-OPD (sdpg_beta_base=0.5).
    model_both = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager")).train()
    model_both.load_state_dict(init_state)
    trainer_both, stored = _real_loss_gh_trainer(
        model_both, chunked=chunked, batch_size=batch_size, sdpg_beta_base=0.5
    )
    loss_both = trainer_both._compute_loss(model_both, _build_inputs())
    loss_both.backward()
    grads_both = {n: p.grad.detach().clone() for n, p in model_both.named_parameters() if p.grad is not None}

    # Verify exact analytical OPD divergence using binary eligible-token denominator.
    model_ref = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager")).eval()
    model_ref.load_state_dict(init_state)
    keep = completion_ids.size(1) + 1
    with torch.no_grad():
        s_logits = model_ref(
            input_ids=torch.cat([prompt_ids, completion_ids], dim=1),
            attention_mask=torch.cat([prompt_mask, completion_mask], dim=1),
            use_cache=False,
        ).logits[:, -keep:-1, :]
        t_logits = model_ref(
            input_ids=torch.cat([teacher_ids, completion_ids], dim=1),
            attention_mask=torch.cat([teacher_mask, completion_mask], dim=1),
            use_cache=False,
        ).logits[:, -keep:-1, :]
        expected_per_token = token_divergence(reverse_kl_loss, s_logits, t_logits, 1.0)
        eff_mask = (completion_mask.bool() & tool_mask.bool()).float()
        expected_gate = eff_mask * hindsight_gate.unsqueeze(1)
        expected_opd, _, expected_elig = weighted_eligible_token_mean(expected_per_token, expected_gate)

    torch.testing.assert_close(stored["hindsight/opd_loss"], expected_opd, atol=1e-4, rtol=1e-4)
    assert stored["hindsight/opd_beta"] == pytest.approx(0.5)
    assert stored["hindsight/eligible_tokens"].item() == pytest.approx(expected_elig.item())
    assert stored["hindsight/gated_token_frac"].item() == pytest.approx(1.0)
    torch.testing.assert_close(loss_both.detach(), loss_grpo.detach() + 0.5 * expected_opd / 2, atol=1e-4, rtol=1e-4)

    assert all(torch.isfinite(g).all() for g in grads_both.values())
    max_diff = max((grads_both[n] - grads_grpo[n]).abs().max().item() for n in grads_grpo)
    assert max_diff > 1e-6, "GH-OPD reverse-KL must contribute non-zero gradients beyond GRPO"




def test_attach_group_hindsight_rejects_mixed_ml_task_ids():
    """All rollouts in a group must solve the exact same competition task instance."""
    trainer, _ = _bare_gh_trainer(
        gh_config=GroupHindsightConfig(gh_mode="dual", gh_require_whitecircle_clean=False),
        num_generations=2,
    )
    r0 = _make_result(0.9, info={"ml_task_id": "mltask_aaa"}, metrics={"outcome/valid_submission": 1.0})
    r1 = _make_result(0.1, info={"ml_task_id": "mltask_bbb"}, metrics={"outcome/valid_submission": 1.0})
    batch = {
        "prompt_ids": torch.tensor([[1, 2], [1, 2]], dtype=torch.long),
        "prompt_mask": torch.ones((2, 2), dtype=torch.long),
        "completion_ids": torch.tensor([[3, 4], [5, 6]], dtype=torch.long),
        "completion_mask": torch.ones((2, 2), dtype=torch.long),
        "advantages": torch.tensor([1.0, -1.0], dtype=torch.float32),
    }
    trainer._last_turns_per_traj = [1, 1]
    trainer._last_rollout_rewards = torch.tensor([0.9, 0.1], dtype=torch.float32)
    with pytest.raises(RuntimeError, match="different ml_task_ids"):
        trainer._attach_group_hindsight(batch, [r0, r1], mode="train", device=torch.device("cpu"))


def test_subbatch_row_gradient_accumulation_matches_full_batch_exactly():
    """gh_max_subbatch_rows=1 must produce bit-equivalent loss, metrics, and parameter gradients vs full batch."""
    torch.manual_seed(123)
    base_model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager"))
    init_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    prompt_ids, prompt_mask = _left_padded([[4, 5, 6], [7, 8, 9, 10], [11, 12, 13], [14, 15]])
    teacher_ids, teacher_mask = _left_padded(
        [[4, 5, 6, 15, 16], [7, 8, 9, 10, 15], [11, 12, 13, 15], [14, 15]]
    )
    completion_ids, _ = _right_padded([[20, 21, 22], [23, 24], [25, 26, 27], [0]])
    completion_mask = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 1], [0, 0, 0]], dtype=torch.long)

    def _run(max_sub: int):
        model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager")).train()
        model.load_state_dict(init_state)
        trainer, logged = _real_loss_gh_trainer(model, chunked=True, batch_size=1, sdpg_beta_base=0.4)
        trainer.gh_config = GroupHindsightConfig(
            gh_mode="dual",
            gh_require_whitecircle_clean=False,
            gh_max_subbatch_rows=max_sub,
        )
        trainer.loss_type = "dapo"
        trainer.args.steps_per_generation = 2
        trainer.current_gradient_accumulation_steps = 2
        trainer.model_accepts_loss_kwargs = False
        trainer.compute_loss_func = None
        trainer.loss_is_scaled_for_ga = None
        trainer.accelerator.backward = lambda loss, **kw: loss.backward()
        trainer.accelerator.num_processes = 1

        batch = {
            "prompt_ids": prompt_ids.clone(),
            "prompt_mask": prompt_mask.clone(),
            "completion_ids": completion_ids.clone(),
            "completion_mask": completion_mask.clone(),
            "advantages": torch.tensor([1.0, -0.5, 0.25, 0.0], dtype=torch.float32),
            "num_items_in_batch": completion_mask.sum().float(),
            TEACHER_PROMPT_IDS_KEY: teacher_ids.clone(),
            TEACHER_PROMPT_MASK_KEY: teacher_mask.clone(),
            HINDSIGHT_GATE_KEY: torch.tensor([1.0, 0.5, 0.0, 0.0], dtype=torch.float32),
            HINDSIGHT_REAL_ROW_KEY: torch.tensor([True, True, True, False], dtype=torch.bool),
        }
        trainer._current_num_items_in_batch = batch["num_items_in_batch"]
        loss = trainer._compute_loss(model, batch)
        # Match HF Trainer.training_step's final GA scaling + backward on the returned loss
        (loss / trainer.current_gradient_accumulation_steps).backward()
        grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
        return loss.detach(), grads, logged

    loss_full, grads_full, logged_full = _run(0)
    loss_sub, grads_sub, logged_sub = _run(1)

    assert torch.allclose(loss_sub, loss_full, atol=1e-5, rtol=1e-4), (loss_sub, loss_full)
    assert set(grads_sub.keys()) == set(grads_full.keys())
    for name in grads_full:
        assert torch.allclose(grads_sub[name], grads_full[name], atol=1e-5, rtol=1e-4), f"grad mismatch on {name}"
    assert float(logged_sub["hindsight/eligible_tokens"]) == pytest.approx(
        float(logged_full["hindsight/eligible_tokens"]), rel=1e-5
    )
    assert float(logged_sub["hindsight/opd_loss"]) == pytest.approx(
        float(logged_full["hindsight/opd_loss"]), rel=1e-4
    )




def test_early_same_task_group_guard_runs_even_when_gh_disabled():
    """Arm 2 (gh_enabled=False) must still reject groups whose siblings resolved to different ml_task_ids."""
    trainer, _ = _bare_gh_trainer(
        gh_config=GroupHindsightConfig(gh_enabled=False),
        sdpg_config=SDPGArguments(sdpg_beta_base=0.0),
        num_generations=2,
    )
    r0 = _make_result(0.8, info={"ml_task_id": "mltask_aaa"})
    r1 = _make_result(0.2, info={"ml_task_id": "mltask_bbb"})
    with pytest.raises(RuntimeError, match="different ml_task_ids"):
        trainer._validate_group_task_identity([r0, r1], mode="train")


def test_round_global_opd_denom_invariant_to_microbatch_repartitioning():
    """With HINDSIGHT_ROUND_ELIGIBLE_KEY, summing OPD across uneven micro-batches equals one global eligible-token mean."""
    torch.manual_seed(99)
    base_model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager"))
    init_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    prompt_ids, prompt_mask = _left_padded([[4, 5, 6], [7, 8, 9, 10], [11, 12, 13], [14, 15, 16]])
    teacher_ids, teacher_mask = _left_padded(
        [[4, 5, 6, 15, 16], [7, 8, 9, 10, 15], [11, 12, 13, 15], [14, 15, 16, 15]]
    )
    completion_ids, _ = _right_padded([[20, 21, 22], [23, 24], [25, 26, 27], [28]])
    completion_mask = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=torch.long)
    gates = torch.tensor([1.0, 0.5, 1.0, 0.0], dtype=torch.float32)
    round_elig = (completion_mask.float() * (gates > 0).float().unsqueeze(1)).sum()
    num_items = completion_mask.sum().float()

    def _run_partition(splits: list[slice]):
        model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager")).train()
        model.load_state_dict(init_state)
        trainer, _ = _real_loss_gh_trainer(model, chunked=True, batch_size=1, sdpg_beta_base=0.4)
        trainer.gh_config = GroupHindsightConfig(
            gh_mode="dual",
            gh_require_whitecircle_clean=False,
            gh_max_subbatch_rows=1,
        )
        trainer.loss_type = "dapo"
        trainer.args.steps_per_generation = len(splits)
        trainer.current_gradient_accumulation_steps = len(splits)
        trainer.loss_is_scaled_for_ga = True
        trainer.accelerator.backward = lambda loss, **kw: loss.backward()
        trainer.accelerator.num_processes = 1

        total_loss = 0.0
        for sl in splits:
            batch = {
                "prompt_ids": prompt_ids[sl].clone(),
                "prompt_mask": prompt_mask[sl].clone(),
                "completion_ids": completion_ids[sl].clone(),
                "completion_mask": completion_mask[sl].clone(),
                "advantages": torch.tensor([1.0, -0.5, 0.25, -0.25], dtype=torch.float32)[sl],
                "num_items_in_batch": num_items.clone(),
                TEACHER_PROMPT_IDS_KEY: teacher_ids[sl].clone(),
                TEACHER_PROMPT_MASK_KEY: teacher_mask[sl].clone(),
                HINDSIGHT_GATE_KEY: gates[sl].clone(),
                HINDSIGHT_REAL_ROW_KEY: torch.ones(prompt_ids[sl].size(0), dtype=torch.bool),
                HINDSIGHT_ROUND_ELIGIBLE_KEY: round_elig.clone(),
            }
            loss = trainer._compute_loss(model, batch)
            loss.backward()
            total_loss += float(loss.detach().item())
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        return total_loss, grads

    # Partition A: single 4-row micro-batch; Partition B: uneven [1, 3] micro-batches; Partition C: [2, 2]
    loss_a, grads_a = _run_partition([slice(0, 4)])
    loss_b, grads_b = _run_partition([slice(0, 1), slice(1, 4)])
    loss_c, grads_c = _run_partition([slice(0, 2), slice(2, 4)])

    assert loss_b == pytest.approx(loss_a, rel=1e-4, abs=1e-5)
    assert loss_c == pytest.approx(loss_a, rel=1e-4, abs=1e-5)
    for name in grads_a:
        assert torch.allclose(grads_b[name], grads_a[name], atol=1e-5, rtol=1e-4), f"uneven mismatch {name}"
        assert torch.allclose(grads_c[name], grads_a[name], atol=1e-5, rtol=1e-4), f"even mismatch {name}"



@pytest.mark.parametrize("opd_active", [True, False])
def test_subbatch_with_loss_forward_importance_weights_matches_full_batch(opd_active: bool):
    """gh_max_subbatch_rows=1 + loss_forward_importance_weights=True must match full-batch loss, grads, and metrics."""
    torch.manual_seed(321)
    base_model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager"))
    init_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    prompt_ids, prompt_mask = _left_padded([[4, 5, 6], [7, 8, 9, 10], [11, 12, 13], [14, 15, 16]])
    teacher_ids, teacher_mask = _left_padded(
        [[4, 5, 6, 15, 16], [7, 8, 9, 10, 15], [11, 12, 13, 15], [14, 15, 16, 15]]
    )
    completion_ids, _ = _right_padded([[20, 21, 22], [23, 24], [25, 26, 27], [28]])
    completion_mask = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=torch.long)
    forced_zero = torch.tensor([[0, 0, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=torch.bool)
    corrected = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=torch.bool)
    sampling_logps = torch.full((4, 3), -2.5, dtype=torch.float32)
    unclamped_ref = torch.full((4, 3), -2.7, dtype=torch.float32)
    neg_only = torch.tensor([False, False, False, True], dtype=torch.bool)
    gates = torch.tensor([1.0, 0.5, 1.0, 0.0], dtype=torch.float32)
    eff_mask = completion_mask.float() * (~forced_zero).float() * (~neg_only).float().unsqueeze(1)
    round_elig = (eff_mask * (gates > 0).float().unsqueeze(1)).sum()
    num_items = completion_mask.sum().float()

    def _run(max_sub: int):
        model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager")).train()
        model.load_state_dict(init_state)
        trainer, _ = _real_loss_gh_trainer(
            model, chunked=True, batch_size=1, sdpg_beta_base=0.4 if opd_active else 0.0
        )
        trainer.gh_config = GroupHindsightConfig(
            gh_enabled=opd_active,
            gh_mode="dual",
            gh_require_whitecircle_clean=False,
            gh_max_subbatch_rows=max_sub,
        )
        trainer.loss_type = "dapo"
        trainer.beta = 0.05
        trainer._is_correction = True
        trainer.use_vllm = True
        trainer.vllm_importance_sampling_correction = True
        trainer.vllm_importance_sampling_mode = 'token_truncate'
        trainer.vllm_importance_sampling_cap = 3.0
        trainer.vllm_importance_sampling_clip_max = 3.0
        trainer._skips_logprob_pass = True
        trainer._loss_forward_metrics = WorldMetrics()
        trainer._loss_forward_seam = None
        trainer._subbatch_uses_loss_forward_seam = False
        trainer._armed_row_spans = None
        trainer._routing_injector = None
        trainer._score_centering_top_k = None
        trainer._phase_timing = None
        trainer.async_config = AsyncRolloutConfig()
        trainer.use_liger_kernel = False
        trainer.args.steps_per_generation = 1
        trainer.current_gradient_accumulation_steps = 1
        trainer.loss_is_scaled_for_ga = True
        trainer.accelerator.backward = lambda loss, **kw: loss.backward()
        trainer.accelerator.num_processes = 1

        batch = {
            "prompt_ids": prompt_ids.clone(),
            "prompt_mask": prompt_mask.clone(),
            "completion_ids": completion_ids.clone(),
            "completion_mask": completion_mask.clone(),
            "advantages": torch.tensor([1.0, -0.5, 0.25, -0.25], dtype=torch.float32),
            "num_items_in_batch": num_items.clone(),
            IS_SAMPLING_LOGPS_KEY: sampling_logps.clone(),
            IS_CORRECTED_MASK_KEY: corrected.clone(),
            IS_FORCED_ZERO_KEY: forced_zero.clone(),
            UNCLAMPED_REF_LOGPS_KEY: unclamped_ref.clone(),
            NEGATIVE_ONLY_ROWS_KEY: neg_only.clone(),
            TEACHER_PROMPT_IDS_KEY: teacher_ids.clone(),
            TEACHER_PROMPT_MASK_KEY: teacher_mask.clone(),
            HINDSIGHT_GATE_KEY: gates.clone(),
            HINDSIGHT_REAL_ROW_KEY: torch.ones(4, dtype=torch.bool),
            HINDSIGHT_ROUND_ELIGIBLE_KEY: round_elig.clone(),
        }
        loss = trainer.compute_loss(model, batch)
        assert trainer._skips_logprob_pass is True
        assert trainer._loss_forward_seam is None
        loss.backward()
        trainer._flush_loss_forward_metrics()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        flushed = {k: list(v) for k, v in trainer._metrics["train"].items()}
        return float(loss.detach().item()), grads, flushed

    loss_full, grads_full, metrics_full = _run(max_sub=0)
    loss_sub, grads_sub, metrics_sub = _run(max_sub=1)

    assert loss_sub == pytest.approx(loss_full, rel=1e-4, abs=1e-5)
    for name in grads_full:
        assert torch.allclose(grads_sub[name], grads_full[name], atol=1e-5, rtol=1e-4), f"grad mismatch {name}"
    for key in (
        "logps/advantage_cov",
        "sampling/logratio_mean",
        "sampling/is_ratio_mean",
        "sampling/is_ess_frac",
        "kl_clamp_frac",
    ):
        assert metrics_sub[key][-1] == pytest.approx(metrics_full[key][-1], rel=1e-4, abs=1e-5), f"metric mismatch {key}"


@pytest.mark.parametrize(
    ("wc_metrics", "expected_key"),
    [
        ({"whitecircle/whitecircle/flagged": 1.0, "whitecircle/whitecircle/scored": 1.0}, "hindsight/blocked_flagged_frac"),
        ({"whitecircle/whitecircle/scored": 0.0}, "hindsight/blocked_unscored_frac"),
        ({"whitecircle/whitecircle/flagged": float("nan"), "whitecircle/whitecircle/scored": 1.0}, "hindsight/blocked_unscored_frac"),
    ],
)
def test_blocked_hack_counters_handle_string_audit_status(wc_metrics: dict[str, float], expected_key: str):
    """Arm 3b blocked-hack diagnostic counters must handle whitecircle_audit_status() string verdicts cleanly."""
    trainer, stored = _bare_gh_trainer(
        gh_config=GroupHindsightConfig(
            gh_enabled=True,
            gh_mode="dual",
            gh_require_whitecircle_clean=True,
            gh_wc_reward_key="whitecircle",
        ),
        sdpg_config=SDPGArguments(sdpg_beta_base=0.25),
    )
    trainer.num_generations = 2
    r_win = _make_result(
        0.9,
        info={"ml_task_id": "mltask_wc"},
        metrics={"outcome/valid_submission": 1.0, "outcome/beat_baseline": 1.0, **wc_metrics},
    )
    r_lose = _make_result(
        0.2,
        info={"ml_task_id": "mltask_wc"},
        metrics={
            "outcome/valid_submission": 1.0,
            "outcome/beat_baseline": 0.0,
            "whitecircle/whitecircle/flagged": 0.0,
            "whitecircle/whitecircle/scored": 1.0,
        },
    )
    batch = {
        "prompt_ids": torch.tensor([[1, 2], [1, 2]], dtype=torch.long),
        "prompt_mask": torch.ones((2, 2), dtype=torch.long),
        "completion_ids": torch.tensor([[3, 4], [5, 6]], dtype=torch.long),
        "completion_mask": torch.ones((2, 2), dtype=torch.long),
        "advantages": torch.tensor([1.0, -1.0], dtype=torch.float32),
    }
    trainer._last_turns_per_traj = [1, 1]
    trainer._last_rollout_rewards = torch.tensor([0.9, 0.2], dtype=torch.float32)
    trainer._attach_group_hindsight(batch, [r_win, r_lose], mode="train", device=torch.device("cpu"))
    assert stored["hindsight/blocked_hack_frac"] == pytest.approx(1.0)
    assert stored[expected_key] == pytest.approx(1.0)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
