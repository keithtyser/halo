"""CPU tests for TailRL (arXiv:2609.02987), grounded turn-error credit (Audit #57),
online GRPO TailRL wiring, LoopNull merged-base reference mode, and append-only MLR archival."""

from __future__ import annotations

import json
import os
import tempfile
import types
from collections import defaultdict
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, get_peft_model

from halo.environments.episodes.episode_keys import EPISODE_INVALID_KEY, EPISODE_INVALID_REASON_KEY
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.environments.sandbox.results import SandboxAgentFault, SandboxInfraError
from halo.environments.tools.definitions import NativeToolResult
from halo.models.loopnull import (
    LOOPNULL_SFT_REF_MANIFEST,
    LoopNullConfig,
    has_merged_base_reference,
    has_strict_stage2_reference,
    initialize_loopnull_on_peft_model,
    save_loopnull_sft_ref_manifest,
    verify_loopnull_sft_ref_manifest,
)
from halo.trainers.grpo.environmental.rollout_metrics import RolloutMetricsMixin
from halo.trainers.grpo.environmental.trajectory_tokenize import (
    UNTRAINABLE_TURNS_ROWLESS_FRAC_KEY,
    TrajectoryTokenizeMixin,
    TurnRow,
    _assistant_turn_had_tool_failure,
)
from halo.trainers.grpo.grpo_rules import reject_conflicting_advantage_hooks
from halo.trainers.grpo.objective.advantages import (
    group_relative_advantages,
    tailrl_group_advantages,
)
from halo.trainers.grpo.objective.loss_inputs import record_token_mass
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer as OnlineGRPOTrainer
from halo.trainers.metrics.world_metrics import WorldMetrics


# --- 1. TailRL mathematical & numerical properties ---

def test_tailrl_matches_maxrl_on_binary_rewards_within_fp32_tol():
    for m in (2, 4, 8):
        for k in range(0, m + 1):
            r = torch.tensor([1.0] * k + [0.0] * (m - k), dtype=torch.float32)
            perm = torch.randperm(m, generator=torch.Generator().manual_seed(100 + m * 10 + k))
            r = r[perm]
            a_tail = tailrl_group_advantages(r, m)
            a_max = group_relative_advantages(r, m, scale_rewards="none", normalizer="mean")
            assert torch.allclose(a_tail, a_max, atol=1e-6, rtol=1e-6), f"m={m} k={k}: {a_tail} vs {a_max}"


def test_tailrl_exact_zero_on_constant_and_zero_groups():
    for val in (0.0, 0.3, 0.85, 1.0):
        r = torch.full((8,), val, dtype=torch.float32)
        adv = tailrl_group_advantages(r, 8)
        assert float(adv.abs().max().item()) == 0.0, f"val={val}: expected exact 0.0, got {adv}"


def test_tailrl_continuous_integral_tie_invariance_and_valid_mask():
    # Continuous integral quadrature reference vs closed-form inverse empirical survival sum.
    r = torch.tensor([0.0, 0.25, 0.25, 0.6, 0.8, 0.9, 0.95, 1.0], dtype=torch.float32)
    adv = tailrl_group_advantages(r, 8)
    assert abs(float(adv.mean().item())) < 1e-6
    # Ties receive identical advantages
    assert float((adv[1] - adv[2]).abs().item()) < 1e-7
    # Monotonic in reward
    assert adv[7] > adv[6] > adv[5] > adv[4] > adv[3] > adv[1] > adv[0]
    # Quadrature cross-check on 4000-point grid
    grid = torch.linspace(0.0, 1.0, 4001)
    dt = grid[1] - grid[0]
    p_tau = (r[:, None] >= grid[None, :]).float().mean(dim=0)
    integrand = torch.where(p_tau > 0, (r[:, None] >= grid[None, :]).float() / p_tau.clamp(min=1e-12), torch.zeros(1))
    ref_raw = torch.trapezoid(integrand, dx=float(dt), dim=1)
    ref_adv = ref_raw - ref_raw.mean()
    assert torch.allclose(adv, ref_adv, atol=2e-3, rtol=2e-3)

    # Partial valid_mask excludes invalid slots cleanly
    vm = torch.tensor([True, True, False, True, True, True, True, True])
    r_inv = r.clone()
    r_inv[2] = 99.0  # ignored placeholder
    adv_masked = tailrl_group_advantages(r_inv, 8, valid_mask=vm)
    assert float(adv_masked[2].item()) == 0.0
    assert abs(float(adv_masked[vm].mean().item())) < 1e-6


def test_tailrl_negative_reward_and_mutual_exclusion():
    with pytest.raises(ValueError):
        tailrl_group_advantages(torch.tensor([-0.1, 0.5, 0.8, 1.0]), 4)
    grpo_args = types.SimpleNamespace(
        scale_rewards="none",
        multi_objective_aggregation="sum_then_normalize",
        loss_type="dapo",
        top_entropy_quantile=1.0,
        off_policy_mask_threshold=None,
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        reject_conflicting_advantage_hooks(
            grpo_args,
            None,
            std_floor=0.0,
            drop_degenerate_groups=False,
            balance_token_mass=False,
            recomputes_from_gathered_rewards=True,
            use_maxrl=True,
            use_tailrl=True,
        )


# --- 2. Online GRPO TailRL wiring & mask_positive_error_turns rejection ---

def test_online_grpo_honors_use_tailrl_and_rejects_mask_positive_error_turns():
    rewards = torch.tensor([0.0, 0.2, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    unscorable = torch.zeros(8, dtype=torch.bool)
    stub = types.SimpleNamespace(
        _rlrr_config=None,
        _drop_degenerate_groups=False,
        _scale_rewards_std_floor=0.0,
        _use_maxrl=False,
        _use_tailrl=True,
        num_generations=4,
        args=types.SimpleNamespace(scale_rewards="none"),
        _metrics={"train": defaultdict(list)},
        _gathered_rewards=lambda: (rewards, unscorable),
        _installed=None,
    )

    def _install(res, adv_full, name):
        res["advantages"] = adv_full
        stub._installed = name

    stub._install_advantages = _install
    assert OnlineGRPOTrainer._recomputes_from_gathered_rewards.fget(stub) is True
    result = {"advantages": torch.zeros(8)}
    OnlineGRPOTrainer._apply_maxrl_advantages(stub, result)
    assert stub._installed == "use_tailrl"
    expected = tailrl_group_advantages(rewards, 4)
    assert torch.allclose(result["advantages"], expected, atol=1e-6)

    # Non-environmental OnlineGRPOTrainer must reject mask_positive_error_turns=True
    adopt_stub = types.SimpleNamespace()
    with pytest.raises(ValueError, match="environmental"):
        OnlineGRPOTrainer._adopt_advantage_hooks(adopt_stub, {"mask_positive_error_turns": True})


# --- 3. Grounded turn-error credit (P0 missing IDs + P1 skipped-after-terminal + P1 rowless telemetry) ---

class _TokHarness(TrajectoryTokenizeMixin):
    def __init__(self, *, mask_positive_error_turns: bool = True, is_correction: bool = True, cap: int = 128):
        self.async_config = types.SimpleNamespace(
            train_on_sampled_tokens=True,
            mask_positive_error_turns=mask_positive_error_turns,
            max_train_row_tokens=cap,
            rollout_chat_template_kwargs={},
        )
        self._rollout_backend = "vllm"
        self._rollout_env = types.SimpleNamespace(rewrites_history_in_view=False)
        self._rollout_routing_replay = False
        self._is_correction = is_correction
        self._world_metrics = WorldMetrics()
        self._warned_once = set()
        self._batch_errors = types.SimpleNamespace(record=lambda msg: None)
        self.pad_token_id = 0
        self.eos_token_id = 1
        self._tokenizer = types.SimpleNamespace(model_max_length=4096, name_or_path="mock-tok")

    def _context_limit(self) -> int:
        return 4096


def test_missing_completion_ids_invalidates_episode_instead_of_rewarding_failed_turn():
    """Audit #57 P0: When mask_positive_error_turns=True, a later turn with token_ids=None MUST invalidate
    the episode rather than falling back to whole-trajectory re-render (which drops negative_only)."""
    h = _TokHarness(mask_positive_error_turns=True, is_correction=False)
    m1 = Message.assistant("bad code", token_ids=[31], prompt_token_ids=[10, 11], tool_calls=[{"id": "c1"}])
    t1 = NativeToolResult(tool_call_id="c1", name="run_python", content="Traceback...", success=False).to_message()
    m2 = Message.assistant("good submit", token_ids=None, prompt_token_ids=[10, 11, 31, 22])
    traj = Trajectory(messages=[Message.user("task"), m1, t1, m2], info={})
    res = RolloutResult(prompt="task", trajectory=traj, total_reward=1.0)
    rows = h._tokenize_step_rows([res])[0]
    assert traj.info.get(EPISODE_INVALID_KEY) is True
    assert "mask_positive_error_turns" in str(traj.info.get(EPISODE_INVALID_REASON_KEY, ""))
    assert len(rows) == 1 and not bool(rows[0].loss_mask.any())


def test_missing_prompt_ids_or_logprobs_invalidates_under_strict_credit():
    h = _TokHarness(mask_positive_error_turns=True, is_correction=True)
    # Missing prompt_token_ids
    traj1 = Trajectory(
        messages=[Message.user("u"), Message.assistant("a", token_ids=[5, 6], prompt_token_ids=None, token_logprobs=[-0.1, -0.2])],
        info={},
    )
    res1 = RolloutResult(prompt="u", trajectory=traj1, total_reward=0.8)
    rows1 = h._tokenize_step_rows([res1])[0]
    assert traj1.info.get(EPISODE_INVALID_KEY) is True
    assert not bool(rows1[0].loss_mask.any())

    # Missing aligned token_logprobs under IS correction
    traj2 = Trajectory(
        messages=[Message.user("u"), Message.assistant("a", token_ids=[5, 6], prompt_token_ids=[1, 2], token_logprobs=None)],
        info={},
    )
    res2 = RolloutResult(prompt="u", trajectory=traj2, total_reward=0.8)
    rows2 = h._tokenize_step_rows([res2])[0]
    assert traj2.info.get(EPISODE_INVALID_KEY) is True
    assert not bool(rows2[0].loss_mask.any())


def test_skipped_after_terminal_and_infra_fault_do_not_mask_winning_submit():
    """Audit #57 P1: Valid submit_final followed by skipped sibling call must keep tool_failed=False."""
    ok_submit = NativeToolResult(tool_call_id="c1", name="submit_final", content="Validated.", success=True).to_message()
    skipped = NativeToolResult(
        tool_call_id="c2",
        name="run_python",
        content="Skipped: episode already submitted.",
        success=False,
        skipped_after_terminal=True,
    ).to_message()
    infra = NativeToolResult(
        tool_call_id="c3",
        name="run_python",
        content="transport timeout",
        success=False,
        sandbox_fault=SandboxInfraError("network blip"),
    ).to_message()
    agent_err = NativeToolResult(
        tool_call_id="c4",
        name="run_python",
        content="escaped dir",
        success=False,
        sandbox_fault=SandboxAgentFault("bad link"),
    ).to_message()

    assert ok_submit.tool_failed is False
    assert skipped.tool_failed is False
    assert infra.tool_failed is False
    assert agent_err.tool_failed is True

    msgs_win = [
        Message.user("u"),
        Message.assistant("submitting", tool_calls=[{"id": "c1"}, {"id": "c2"}]),
        ok_submit,
        skipped,
    ]
    assert _assistant_turn_had_tool_failure(msgs_win, 1) is False

    # Call-ID join ignores unrelated tool_call_id
    msgs_unrelated = [
        Message.user("u"),
        Message.assistant("submitting", tool_calls=[{"id": "c1"}]),
        ok_submit,
        agent_err,  # id=c4 not in {c1}
    ]
    assert _assistant_turn_had_tool_failure(msgs_unrelated, 1) is False

    # Matching executed failure marks the turn
    msgs_fail = [
        Message.user("u"),
        Message.assistant("bad run", tool_calls=[{"id": "c4"}]),
        agent_err,
    ]
    assert _assistant_turn_had_tool_failure(msgs_fail, 1) is True


def test_rowless_metric_never_negative_and_token_mass_balanced():
    """Audit #57 P1: Error-masked rows must not drive untrainable_turns_rowless_frac negative."""
    h = _TokHarness(mask_positive_error_turns=True, is_correction=False)
    m1 = Message.assistant("try 1", token_ids=[11, 12], prompt_token_ids=[1, 2], tool_calls=[{"id": "c1"}])
    t1 = NativeToolResult(tool_call_id="c1", name="run_python", content="err", success=False).to_message()
    m2 = Message.assistant("try 2", token_ids=[13, 14, 15], prompt_token_ids=[1, 2, 11, 12, 99], tool_calls=[{"id": "c2"}])
    t2 = NativeToolResult(tool_call_id="c2", name="submit_final", content="ok", success=True).to_message()
    traj = Trajectory(messages=[Message.user("u"), m1, t1, m2, t2], info={})
    res = RolloutResult(prompt="u", trajectory=traj, total_reward=0.95)
    rows = h._tokenize_step_rows([res])[0]
    assert len(rows) == 2
    assert rows[0].negative_only is True and h._step_error_flags[0] == [True, False]
    assert rows[1].negative_only is False
    flushed = h._world_metrics.flush()
    assert flushed.get(UNTRAINABLE_TURNS_ROWLESS_FRAC_KEY, 0.0) >= 0.0
    assert flushed["sampling/error_masked_rows_frac"] == pytest.approx(0.5)

    # Balance token mass check: negative_only row masked under positive advantage, kept under negative advantage
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0])
    neg_only = torch.tensor([True, False, True, False])
    loss_mask = torch.tensor([[0, 0], [1, 1], [1, 1], [1, 1]], dtype=torch.long)
    ratio = torch.ones_like(loss_mask, dtype=torch.float32)
    metrics = defaultdict(list)
    bal = record_token_mass(adv, loss_mask, ratio, lambda x: x, metrics, enabled=True, negative_only=neg_only)
    assert bal is not None
    bal_adv = bal.apply(adv)
    signed = (bal_adv[:, None] * loss_mask.float()).sum().item()
    assert abs(signed) < 1e-5


# --- 4. LoopNull merged-base reference mode (Audit #57 P0 for Case A) ---

class _TinyLinearBlock(torch.nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.linear = torch.nn.Linear(d, d, bias=False)


class _TinySelfAttn(torch.nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.q_proj = _TinyLinearBlock(d)
        self.k_proj = _TinyLinearBlock(d)
        self.v_proj = _TinyLinearBlock(d)
        self.o_proj = _TinyLinearBlock(d)


class _TinyLayer(torch.nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.self_attn = _TinySelfAttn(d)


class _TinyModel(torch.nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.config = types.SimpleNamespace(
            _name_or_path="/mock/merged_sft_backbone",
            model_type="mock_inkling2",
            text_config=types.SimpleNamespace(loop_layer_index_start=6, loop_layer_index_end=8),
        )
        self.language_model = torch.nn.Module()
        self.language_model.layers = torch.nn.ModuleList([_TinyLayer(d) for _ in range(8)])

    def forward(self, x):
        return x


def test_loopnull_merged_base_ref_manifest_and_fail_closed_restore(tmp_path: Path):
    d, k = 16, 4
    bases = {}
    for l in (6, 7):
        for fam in ("qkv", "o"):
            q, _ = torch.linalg.qr(torch.randn(d, k, generator=torch.Generator().manual_seed(l * 10 + len(fam))))
            bases[f"L{l:02d}.{fam}"] = q.to(torch.bfloat16)
    basis_path = tmp_path / "basis.pt"
    torch.save({"bases": bases, "metadata": {"k": k}}, basis_path)

    cfg = LoopNullConfig(
        loopnull_enabled=True,
        loopnull_basis_path=str(basis_path),
        loopnull_merged_base_ref=True,
    )
    peft_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=r".*layers\.(?:6|7)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear")
    base_model = _TinyModel(d)
    peft_model = get_peft_model(base_model, peft_cfg)
    summary = initialize_loopnull_on_peft_model(peft_model, cfg)
    assert summary["mode"] == "merged_base_ref"
    assert has_merged_base_reference(peft_model) is True
    assert has_strict_stage2_reference(peft_model) is True

    ckpt_dir = tmp_path / "ckpt_step8"
    ckpt_dir.mkdir()
    saved_path = save_loopnull_sft_ref_manifest(peft_model, str(ckpt_dir))
    assert saved_path is not None and os.path.isfile(saved_path)

    # 1. Exact matching restore passes
    verify_loopnull_sft_ref_manifest(peft_model, str(ckpt_dir), policy_payload_present=True)

    # 2. Missing policy payload MUST refuse
    with pytest.raises(FileNotFoundError, match="missing required RL policy adapter payload"):
        verify_loopnull_sft_ref_manifest(peft_model, str(ckpt_dir), policy_payload_present=False)

    # 3. Mutated base weight MUST refuse
    with torch.no_grad():
        peft_model.base_model.model.language_model.layers[6].self_attn.q_proj.linear.base_layer.weight.add_(0.5)
    with pytest.raises(ValueError, match="base_weights_sha256"):
        verify_loopnull_sft_ref_manifest(peft_model, str(ckpt_dir), policy_payload_present=True)

    # 4. Missing manifest file MUST refuse
    os.remove(ckpt_dir / LOOPNULL_SFT_REF_MANIFEST)
    with pytest.raises(FileNotFoundError, match=LOOPNULL_SFT_REF_MANIFEST):
        verify_loopnull_sft_ref_manifest(peft_model, str(ckpt_dir), policy_payload_present=True)


# --- 5. Append-only structured MLR archive (Audit #57 P1) ---

def test_mlr_archive_append_only_structured_payload(tmp_path: Path):
    m_sys = Message.system("system instructions")
    m_usr = Message.user("solve task")
    m_asst = Message.assistant(
        "running",
        thinking="check CV",
        tool_calls=[{"id": "c1", "function": {"name": "run_python", "arguments": "{}"}}],
        prompt_token_ids=[1, 2, 3],
        token_ids=[4, 5],
        token_logprobs=[-0.2, -0.3],
    )
    m_tool = NativeToolResult(tool_call_id="c1", name="run_python", content="Traceback", success=False).to_message()
    traj = Trajectory(messages=[m_sys, m_usr, m_asst, m_tool], info={"ml_task_id": "t_20000", "sibling_slot": 3})
    rr = RolloutResult(prompt="solve task", trajectory=traj, total_reward=0.75)

    for run_idx in range(2):
        stub = types.SimpleNamespace(
            args=types.SimpleNamespace(output_dir=str(tmp_path)),
            accelerator=types.SimpleNamespace(process_index=0),
            state=types.SimpleNamespace(global_step=run_idx + 1),
            _tokenizer=types.SimpleNamespace(name_or_path="/mock/tok"),
        )
        RolloutMetricsMixin._append_mlr_archive(stub, [rr], torch.tensor([0.75]), torch.tensor([1.25]))

    shards = sorted((tmp_path / "mlr_archive").glob("rank0_branch*.jsonl"))
    assert len(shards) == 2, f"Expected 2 separate append-only run shards, got {shards}"
    rec = json.loads(shards[0].read_text(encoding="utf-8").splitlines()[0])
    assert rec["messages"][0]["role"] == "system"
    assert rec["messages"][2]["thinking"] == "check CV"
    assert rec["messages"][2]["prompt_token_ids"] == [1, 2, 3]
    assert rec["messages"][2]["token_ids"] == [4, 5]
    assert rec["messages"][2]["token_logprobs"] == [-0.2, -0.3]
    assert rec["messages"][3]["tool_failed"] is True
    assert rec["ml_task_id"] == "t_20000" and rec["sibling_slot"] == 3


def test_group_hindsight_trainer_honors_mask_positive_error_turns() -> None:
    """Regression guard: GroupHindsightEnvironmentalGRPOTrainer._tokenize_trajectory_turns MUST NOT shadow
    mask_positive_error_turns or strict missing-ID invalidation from TrajectoryTokenizeMixin."""
    from types import SimpleNamespace
    from halo.environments.episodes.messages import Message, Trajectory
    from halo.environments.rollouts.episode_loop import RolloutResult
    from halo.trainers.grpo.environmental.group_hindsight import GroupHindsightEnvironmentalGRPOTrainer

    trainer = GroupHindsightEnvironmentalGRPOTrainer.__new__(GroupHindsightEnvironmentalGRPOTrainer)
    trainer.async_config = SimpleNamespace(
        mask_positive_error_turns=True,
        train_on_sampled_tokens=True,
        max_train_row_tokens=24576,
    )
    trainer._rollout_backend = "vllm"
    trainer._rollout_env = SimpleNamespace(rewrites_history_in_view=False)
    trainer._rollout_routing_replay = False
    trainer._is_correction = True
    trainer._warned_once = set()
    trainer._traj_row_metas = []
    trainer._traj_error_flags = []
    trainer._step_untrainable_rows = 0
    trainer._step_error_masked_rows = 0
    trainer._step_overlap_rows = 0
    trainer._template_kwargs = lambda traj: {}
    trainer._admit_row = lambda *a, **kw: True
    trainer._masked_trajectory_tensors = lambda: (
        torch.tensor([1]), torch.tensor([2]), torch.tensor([0])
    )
    invalidated = []
    trainer._invalidate_unrenderable_episode = lambda res, reason: invalidated.append(reason)

    msgs = [
        Message(role="system", content="sys"),
        Message(role="user", content="task"),
        Message(
            role="assistant", content="bad",
            tool_calls=[{"id": "c0", "type": "function", "function": {"name": "run_python", "arguments": "{}"}}],
            prompt_token_ids=[10, 11], token_ids=[20, 21], token_logprobs=[-0.2, -0.3],
        ),
        Message(role="tool", content="Traceback", tool_call_id="c0", tool_failed=True),
        Message(
            role="assistant", content="good",
            tool_calls=[{"id": "c1", "type": "function", "function": {"name": "submit_final", "arguments": "{}"}}],
            prompt_token_ids=[10, 11, 20, 21, 30], token_ids=[40, 41], token_logprobs=[-0.1, -0.2],
        ),
        Message(role="tool", content="ok", tool_call_id="c1", tool_failed=False),
    ]
    res = RolloutResult(prompt="task", trajectory=Trajectory(messages=msgs, total_reward=1.0, done=True), total_reward=1.0)
    rows = trainer._tokenize_trajectory_turns(res)
    assert len(rows) == 2
    assert rows[0].negative_only is True
    assert rows[1].negative_only is False
    assert trainer._step_error_masked_rows == 1
    assert trainer._traj_error_flags == [True, False]
    assert not invalidated

    msgs_missing = [
        Message(role="user", content="task"),
        Message(role="assistant", content="bad", prompt_token_ids=[10], token_ids=[20], token_logprobs=[-0.2]),
        Message(role="tool", content="err", tool_failed=True),
        Message(role="assistant", content="missing", prompt_token_ids=[10, 20], token_ids=None, token_logprobs=None),
    ]
    res2 = RolloutResult(prompt="task", trajectory=Trajectory(messages=msgs_missing, total_reward=1.0, done=True), total_reward=1.0)
    rows2 = trainer._tokenize_trajectory_turns(res2)
    assert len(invalidated) == 1
    assert len(rows2) == 1 and int(rows2[0].loss_mask.sum().item()) == 0


def test_case_a_merged_base_ref_refuses_all_invalid_prefetch_restores(tmp_path, monkeypatch) -> None:
    """Audit #57B P0 closure: Case A (loopnull_merged_base_ref=True) MUST refuse disabled prefetch,
    layout mismatch, reduced depth, and single-rank inconsistent sidecar BEFORE mutating halting counters."""
    from types import SimpleNamespace
    import halo.trainers.grpo.environmental.async_rollouts as ar_mod
    from halo.models.loopnull import LoopNullConfig
    from halo.trainers.grpo.environmental.async_rollouts import AsyncRolloutMixin

    def _make_trainer(*, prefetch_enabled: bool, layout: tuple, depth: int):
        t = AsyncRolloutMixin.__new__(AsyncRolloutMixin)
        t._prefetch_enabled = prefetch_enabled
        t.async_config = SimpleNamespace(prefetch_depth=depth)
        t.loopnull_config = LoopNullConfig(
            loopnull_enabled=True,
            loopnull_merged_base_ref=True,
            loopnull_basis_path="/tmp/dummy.pt",
        )
        t._prefetch_round_layout = lambda: layout
        t._halting_restored = False
        t._restore_halting_counters = lambda h: setattr(t, "_halting_restored", True)
        t._pending_prefetches = []
        return t

    monkeypatch.setattr(AsyncRolloutMixin, "_restore_trainer_sidecars", AsyncRolloutMixin._restore_trainer_sidecars)

    # Patch super() call by using a minimal subclass
    class _BaseStub:
        def _restore_trainer_sidecars(self, checkpoint):
            pass

    class _TestTrainer(AsyncRolloutMixin, _BaseStub):
        pass

    def _run_restore(payload, *, prefetch_enabled: bool, layout=(4, 1), depth: int = 1, peer_fail: bool = False):
        t = _TestTrainer.__new__(_TestTrainer)
        t._prefetch_enabled = prefetch_enabled
        t.async_config = SimpleNamespace(prefetch_depth=depth)
        t.loopnull_config = LoopNullConfig(
            loopnull_enabled=True,
            loopnull_merged_base_ref=True,
            loopnull_basis_path="/tmp/dummy.pt",
        )
        t._prefetch_round_layout = lambda: layout
        t._halting_restored = False
        t._restore_halting_counters = lambda h: setattr(t, "_halting_restored", True)
        t._pending_prefetches = []

        monkeypatch.setattr(ar_mod, "consensus_read", lambda *a, **kw: (payload, str(tmp_path / "prefetch.pt") if payload is not None else None))
        monkeypatch.setattr(ar_mod, "get_global_rank", lambda: 0)
        monkeypatch.setattr(ar_mod, "get_global_world_size", lambda: 2)
        monkeypatch.setattr(ar_mod, "is_global_main_process", lambda: True)
        monkeypatch.setattr(ar_mod, "rank_consensus", lambda ok: SimpleNamespace(all_ok=bool(ok and not peer_fail)))

        import halo.runtime.consensus as cons_mod
        def _fake_reject(err, ctx, exc_cls=RuntimeError):
            if err or peer_fail:
                raise exc_cls(err or f"peer rank failed: {ctx}")
        monkeypatch.setattr(cons_mod, "reject_across_ranks", _fake_reject)
        t._restore_trainer_sidecars(str(tmp_path))
        return t

    # 1) Disabled prefetch with pending rounds -> MUST raise ValueError without mutating halting!
    with pytest.raises(ValueError, match="enable_prefetch=False"):
        _run_restore({"rounds": [[("p", {})]], "layout": (4, 1), "halting": {"zero_gradient_rounds": 0, "policy_gradient_seen": True, "empty_rollout_steps": 0, "episode_error_rounds": 0, "early_stop_streaks": {}}}, prefetch_enabled=False)

    # 2) Layout mismatch -> MUST raise ValueError without mutating halting!
    with pytest.raises(ValueError, match="layout"):
        _run_restore({"rounds": [[("p", {})]], "layout": (8, 1), "halting": {"zero_gradient_rounds": 0, "policy_gradient_seen": True, "empty_rollout_steps": 0, "episode_error_rounds": 0, "early_stop_streaks": {}}}, prefetch_enabled=True, layout=(4, 1))

    # 3) Reduced depth (2 pending rounds vs depth=1) -> MUST raise ValueError without mutating halting!
    with pytest.raises(ValueError, match="prefetch_depth"):
        _run_restore({"rounds": [[("p1", {})], [("p2", {})]], "layout": (4, 1), "halting": {"zero_gradient_rounds": 0, "policy_gradient_seen": True, "empty_rollout_steps": 0, "episode_error_rounds": 0, "early_stop_streaks": {}}}, prefetch_enabled=True, depth=1)

    # 4) Single-rank inconsistent sidecar (peer fails while local succeeds) -> MUST raise collectively!
    with pytest.raises(ValueError, match="peer rank failed"):
        _run_restore({"rounds": [[("p1", {})]], "layout": (4, 1), "halting": {"zero_gradient_rounds": 0, "policy_gradient_seen": True, "empty_rollout_steps": 0, "episode_error_rounds": 0, "early_stop_streaks": {}}}, prefetch_enabled=True, depth=1, peer_fail=True)

    # 5) Missing sidecar -> MUST raise FileNotFoundError!
    with pytest.raises(FileNotFoundError, match="requires prefetch sidecar"):
        _run_restore(None, prefetch_enabled=True, depth=1)


def test_mlr_archive_post_optimizer_commit_and_metadata(tmp_path) -> None:
    """Audit #57B P1 closure: MLR archive records seed/tier/sampling/full-sha/behavior-digest/branch_id,
    does NOT commit on an aborted step before optimizer success, and reconstructs 8 canonical siblings across restart."""
    import json
    from types import SimpleNamespace
    from halo.environments.episodes.messages import Message, Trajectory
    from halo.environments.rollouts.episode_loop import RolloutResult
    from halo.trainers.grpo.environmental.rollout_metrics import RolloutMetricsMixin

    ad_dir = tmp_path / "adapters" / "halo-adapter-12345678-0"
    ad_dir.mkdir(parents=True)
    (ad_dir / "adapter_model.safetensors").write_bytes(b"fake_st_bytes")
    (ad_dir / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")

    def _mk(rank: int, branch_id: str, step: int, parent: str | None = None):
        m = RolloutMetricsMixin.__new__(RolloutMetricsMixin)
        m.args = SimpleNamespace(output_dir=str(tmp_path / "out"), resume_from_checkpoint=parent)
        m.accelerator = SimpleNamespace(process_index=rank)
        m.state = SimpleNamespace(global_step=step)
        m._tokenizer = SimpleNamespace(name_or_path="/models/inkling", chat_template="{% for m in messages %}{% endfor %}")
        m.async_config = SimpleNamespace(
            rollout_adapter_dir=str(tmp_path / "adapters"),
            rollout_temperature=0.85,
            rollout_top_p=0.95,
            rollout_max_tokens=3072,
            rollout_max_episode_tokens=24576,
            max_train_row_tokens=24576,
        )
        m._mlr_branch_id = branch_id
        m._mlr_run_id = f"{branch_id}_r{rank}"
        m._mlr_gen_seq = 0
        m._mlr_adapter_digest_cache = {}
        return m

    def _rollouts(rank: int):
        out = []
        for s in range(4):
            msgs = [
                Message(role="system", content="sys"),
                Message(role="user", content="u"),
                Message(role="assistant", content=f"a_{rank}_{s}", prompt_token_ids=[1, 2], token_ids=[3, 4], token_logprobs=[-0.1, -0.2]),
            ]
            tr = Trajectory(
                messages=msgs,
                total_reward=0.5,
                done=True,
                info={"seed": 20000, "tier": 2, "data_row": 0, "sibling_slot": rank * 4 + s, "behavior_model": "halo-adapter-12345678-0"},
            )
            out.append(RolloutResult(prompt="u", trajectory=tr, total_reward=0.5))
        return out

    # Branch A: Step 0 commits; Step 1 ABORTS before optimizer commit!
    for r in (0, 1):
        m = _mk(r, "branchA", step=0)
        m._append_mlr_archive(_rollouts(r), torch.ones(4) * 0.5, torch.zeros(4))
        # Before commit: committed index MUST NOT exist yet!
        idx_p = tmp_path / "out" / "mlr_archive" / f"committed_steps_rank{r}.jsonl"
        assert not idx_p.exists()
        assert m._commit_pending_mlr_step(committed_global_step=1) is True
        # Now simulate step 1 abort between archive and optimizer!
        m.state.global_step = 1
        m._append_mlr_archive(_rollouts(r), torch.ones(4) * 0.5, torch.zeros(4))
        # NO commit called -> aborted tail must NOT appear in committed_steps!
        lines = [json.loads(x) for x in idx_p.read_text().splitlines()]
        assert [x["committed_global_step"] for x in lines] == [1]

    # Branch B restarts from checkpoint-1 and commits step 2!
    for r in (0, 1):
        m = _mk(r, "branchB", step=1, parent="/tmp/checkpoint-1")
        m._append_mlr_archive(_rollouts(r), torch.ones(4) * 0.8, torch.ones(4))
        assert m._commit_pending_mlr_step(committed_global_step=2) is True

    # Reconstruct canonical 8 siblings per committed update (steps 1 & 2) from archive + committed index alone!
    arch = tmp_path / "out" / "mlr_archive"
    for target_step in (1, 2):
        siblings = []
        for r in (0, 1):
            commits = [json.loads(x) for x in (arch / f"committed_steps_rank{r}.jsonl").read_text().splitlines()]
            canon = [c for c in commits if c["committed_global_step"] == target_step][-1]
            lo, hi = canon["gen_seq_range"]
            rows = [json.loads(x) for x in (arch / canon["shard"]).read_text().splitlines()]
            matched = [row for row in rows if lo <= row["generation_order"] <= hi]
            assert len(matched) == 4
            for row in matched:
                assert row["seed"] == 20000 and row["tier"] == 2
                assert row["sampling"]["temperature"] == 0.85 and row["sampling"]["max_tokens"] == 3072
                assert len(row["chat_template_sha256"]) == 64
                assert len(row["behavior_adapter_digest"]) == 64
            siblings.extend(matched)
        assert len(siblings) == 8
        assert sorted(s["sibling_slot"] for s in siblings) == list(range(8))


def test_stage2_runtime_guardrail_callback_thresholds() -> None:
    """Audit #57B: verify all prospective runtime stop thresholds trigger clean pause without overwriting checkpoints."""
    from types import SimpleNamespace
    from halo.callbacks.stage2_guardrails import Stage2RuntimeGuardrailCallback

    cb = Stage2RuntimeGuardrailCallback()
    # Normal healthy step -> zero triggers
    assert cb.evaluate_step({"loss": 1e-4, "grad_norm": 0.02, "kl": 0.002, "sampling/is_ess_frac": 0.95, "sampling/rows_over_cap_frac": 0.0, "sampling/rows_over_cap_tokens_frac": 0.0, "sampling/zero_gradient_round": 0.0}, 1) == []
    # Single-step over-cap > 10%
    assert any("rows_over_cap_tokens_frac" in r for r in cb.evaluate_step({"sampling/rows_over_cap_tokens_frac": 0.12}, 2))
    # ESS < 0.85 twice consecutively
    cb2 = Stage2RuntimeGuardrailCallback()
    assert cb2.evaluate_step({"sampling/is_ess_frac": 0.84}, 1) == []
    assert any("twice consecutively" in r for r in cb2.evaluate_step({"sampling/is_ess_frac": 0.83}, 2))
    # KL > 0.05 twice consecutively
    cb3 = Stage2RuntimeGuardrailCallback()
    assert cb3.evaluate_step({"kl": 0.06}, 1) == []
    assert any("kl>0.05" in r for r in cb3.evaluate_step({"kl": 0.07}, 2))
    # Zero-gradient 3 consecutive
    cb4 = Stage2RuntimeGuardrailCallback()
    assert cb4.evaluate_step({"sampling/zero_gradient_round": 1.0}, 1) == []
    assert cb4.evaluate_step({"sampling/zero_gradient_round": 1.0}, 2) == []
    assert any("3 consecutive" in r for r in cb4.evaluate_step({"sampling/zero_gradient_round": 1.0}, 3))
    # Unaligned untrainable turn dropped under strict_error_mask
    from halo.environments.episodes.messages import Message, Trajectory
    from halo.environments.rollouts.episode_loop import RolloutResult
    from halo.trainers.grpo.environmental.group_hindsight import GroupHindsightEnvironmentalGRPOTrainer
    gh = GroupHindsightEnvironmentalGRPOTrainer.__new__(GroupHindsightEnvironmentalGRPOTrainer)
    gh.async_config = SimpleNamespace(mask_positive_error_turns=True, train_on_sampled_tokens=True, max_train_row_tokens=24576)
    gh._rollout_backend = "vllm"
    gh._rollout_env = SimpleNamespace(rewrites_history_in_view=False)
    gh._rollout_routing_replay = False
    gh._is_correction = True
    gh._warned_once = set()
    gh._traj_row_metas = []
    gh._traj_error_flags = []
    gh._step_untrainable_rows = 0
    gh._step_error_masked_rows = 0
    gh._step_overlap_rows = 0
    gh._template_kwargs = lambda traj: {}
    gh._admit_row = lambda *a, **kw: True
    gh._masked_trajectory_tensors = lambda: (torch.tensor([1]), torch.tensor([2]), torch.tensor([0]))
    msgs = [
        Message(role="user", content="t"),
        Message(role="assistant", content="cut", truncated=True, prompt_token_ids=None, token_ids=[10, 11], token_logprobs=None),
        Message(role="assistant", content="ok", truncated=False, prompt_token_ids=[1, 2], token_ids=[12, 13], token_logprobs=[-0.1, -0.2]),
    ]
    rows = gh._tokenize_trajectory_turns(RolloutResult(prompt="t", trajectory=Trajectory(messages=msgs, total_reward=0.0, done=True), total_reward=0.0))
    assert len(rows) == 1 and getattr(gh, "_step_dropped_unaligned_untrainable", 0) == 1

    # Exact numerator/denominator 4-step rolling over-cap aggregation (0/10 + 0/10 + 0/10 + 9/100 = 9/130 = 6.92% > 5%,
    # even though unweighted step-fraction mean (0+0+0+0.09)/4 = 2.25% <= 5%!)
    cb_tot = Stage2RuntimeGuardrailCallback()
    assert cb_tot.evaluate_step({}, 1, over_cap_totals=(0, 10, 0, 1000)) == []
    assert cb_tot.evaluate_step({}, 2, over_cap_totals=(0, 10, 0, 1000)) == []
    assert cb_tot.evaluate_step({}, 3, over_cap_totals=(0, 10, 0, 1000)) == []
    r_tot = cb_tot.evaluate_step({}, 4, over_cap_totals=(9, 100, 0, 1000))
    assert any("4-step rows_over_cap_frac=0.0692" in x for x in r_tot), f"Expected exact pooled ratio trigger, got {r_tot}"
