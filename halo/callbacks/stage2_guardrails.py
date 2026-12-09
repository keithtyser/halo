"""Post-optimizer canonical MLR commit & Astra Audit #57B/C rank-global runtime guardrails."""
from __future__ import annotations

import logging
import math
from collections import deque
from typing import Any

import torch
import torch.distributed as dist
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from halo.callbacks.early_stop import StopsTrainingEarly
from halo.runtime.consensus import rank_consensus
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


class MLRCanonicalCommitCallback(TrainerCallback):
    """Writes durable MLR committed_steps_rank{r}.jsonl strictly AFTER an APPLIED optimizer update
    agrees across all ranks (never on a skipped nonfinite/overflow step or missing behavior digest)."""

    def __init__(self, trainer_ref: Any) -> None:
        self._trainer = trainer_ref
        self._last_seen_nonfinite_skipped = int(getattr(trainer_ref, "_nonfinite_steps_skipped", 0))
        self._last_seen_run_skipped = int(getattr(trainer_ref, "_run_steps_skipped", 0))

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any):
        tr = self._trainer
        # Settle any deferred device-side nonfinite verdict (e.g. AdamWBF16 DeviceStepSkipMixin) BEFORE reading counts!
        settle = getattr(tr, "_settle_device_verdict", None)
        if callable(settle):
            settle()
        nf_now = int(getattr(tr, "_nonfinite_steps_skipped", 0))
        run_now = int(getattr(tr, "_run_steps_skipped", 0))
        step_skipped = (nf_now > self._last_seen_nonfinite_skipped) or (run_now > self._last_seen_run_skipped)
        self._last_seen_nonfinite_skipped = nf_now
        self._last_seen_run_skipped = run_now

        fn = getattr(tr, "_commit_pending_mlr_step", None)
        if callable(fn):
            fn(
                committed_global_step=int(state.global_step),
                optimizer_applied=(not step_skipped),
            )
        return control


class Stage2RuntimeGuardrailCallback(StopsTrainingEarly):
    """Enforces Astra Audit #57B/C prospective rank-global pause/abort guardrails on live training metrics.

    Implements Halo's native `StopsTrainingEarly` contract:
      - Sets `self.stopped = True` and identical `self.stop_reason` on EVERY rank so `script.py` raises
        `EarlyStopExit` (nonzero process exit, including if triggered on a scheduled save or the final step!).
      - Suppresses saving and evaluation on the tripping step AND through `on_step_end` / `on_epoch_end`
        so the preceding clean checkpoint is strictly preserved.
      - Inspects raw per-microbatch KL readings captured BEFORE TRL's `nanmean` strips NaNs, while giving
        genuinely empty-mask microbatches their own non-failure status.
      - Serializes/restores all rolling window numerators/denominators and streaks via `state_dict()` /
        `load_state_dict()` inside Halo's halting sidecar across cold restarts.
    """

    def __init__(
        self,
        trainer_ref: Any = None,
        *,
        over_cap_single: float = 0.10,
        over_cap_win4: float = 0.05,
        ess_single: float = 0.75,
        ess_consec2: float = 0.85,
        kl_single: float = 0.10,
        kl_consec2: float = 0.05,
        zero_grad_consec: int = 3,
        zero_grad_win8: int = 4,
    ) -> None:
        self._trainer = trainer_ref
        self.over_cap_single = over_cap_single
        self.over_cap_win4 = over_cap_win4
        self.ess_single = ess_single
        self.ess_consec2 = ess_consec2
        self.kl_single = kl_single
        self.kl_consec2 = kl_consec2
        self.zero_grad_consec = zero_grad_consec
        self.zero_grad_win8 = zero_grad_win8

        self.stopped: bool = False
        self.stop_reason: str | None = None

        self._over_cap_rows_hist: deque[tuple[float, float]] = deque(maxlen=4)
        self._over_cap_toks_hist: deque[tuple[float, float]] = deque(maxlen=4)
        self._zero_grad_hist: deque[int] = deque(maxlen=8)
        self._ess_low_streak = 0
        self._kl_high_streak = 0
        self._zero_grad_streak = 0
        self.triggered_reasons: list[str] = []

    def state_dict(self) -> dict[str, Any]:
        return {
            "over_cap_rows_hist": [[float(n), float(d)] for n, d in self._over_cap_rows_hist],
            "over_cap_toks_hist": [[float(n), float(d)] for n, d in self._over_cap_toks_hist],
            "zero_grad_hist": [int(x) for x in self._zero_grad_hist],
            "ess_low_streak": int(self._ess_low_streak),
            "kl_high_streak": int(self._kl_high_streak),
            "zero_grad_streak": int(self._zero_grad_streak),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise ValueError(f"Invalid stage2_guardrail_state: expected dict, got {type(state).__name__}")
        req = (
            "over_cap_rows_hist",
            "over_cap_toks_hist",
            "zero_grad_hist",
            "ess_low_streak",
            "kl_high_streak",
            "zero_grad_streak",
        )
        missing = [k for k in req if k not in state]
        if missing:
            raise ValueError(f"Incomplete stage2_guardrail_state; missing keys: {missing}")
        self._over_cap_rows_hist = deque(((float(n), float(d)) for n, d in state["over_cap_rows_hist"]), maxlen=4)
        self._over_cap_toks_hist = deque(((float(n), float(d)) for n, d in state["over_cap_toks_hist"]), maxlen=4)
        self._zero_grad_hist = deque((int(x) for x in state["zero_grad_hist"]), maxlen=8)
        self._ess_low_streak = int(state["ess_low_streak"])
        self._kl_high_streak = int(state["kl_high_streak"])
        self._zero_grad_streak = int(state["zero_grad_streak"])

    @staticmethod
    def _num(logs: dict[str, Any], key: str) -> float | None:
        if key not in logs or logs[key] is None:
            return None
        try:
            return float(logs[key])
        except (TypeError, ValueError):
            return None

    def _gather_world_over_cap_totals(self) -> tuple[float, float, float, float] | None:
        local = getattr(self._trainer, "_last_over_cap_local", None) if self._trainer is not None else None
        if local is None:
            return None
        vec = torch.tensor([float(x) for x in local], dtype=torch.float64)
        if dist.is_available() and dist.is_initialized():
            if dist.get_backend() == "nccl" and torch.cuda.is_available():
                vec = vec.to(device=torch.cuda.current_device())
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
            vec = vec.cpu()
        return (float(vec[0].item()), float(vec[1].item()), float(vec[2].item()), float(vec[3].item()))

    def evaluate_step(
        self,
        logs: dict[str, Any],
        step: int,
        *,
        over_cap_totals: tuple[float, float, float, float] | None = None,
        raw_kl_status: dict[str, Any] | None = None,
    ) -> list[str]:
        reasons: list[str] = []

        # 1. Nonfinite raw per-microbatch KL check (BEFORE TRL nanmean could hide [0.02, NaN] -> 0.02 or [NaN] -> None!)
        if isinstance(raw_kl_status, dict) and raw_kl_status.get("nonfinite"):
            reasons.append(
                f"nonfinite raw microbatch kl at step={step} (status={raw_kl_status.get('status')}, "
                f"n_nonfinite={raw_kl_status.get('n_nonfinite')}, n_contributing={raw_kl_status.get('n_contributing')})"
            )

        for k in ("loss", "grad_norm", "kl"):
            v = self._num(logs, k)
            if v is not None and not math.isfinite(v):
                reasons.append(f"nonfinite {k}={v} at step={step}")

        if over_cap_totals is not None:
            r_num, r_den, t_num, t_den = over_cap_totals
            oc_r = (r_num / r_den) if r_den > 0 else 0.0
            oc_t = (t_num / t_den) if t_den > 0 else 0.0
            self._over_cap_rows_hist.append((r_num, r_den))
            self._over_cap_toks_hist.append((t_num, t_den))
            if oc_r > self.over_cap_single:
                reasons.append(f"rows_over_cap_frac={oc_r:.4f} > {self.over_cap_single}")
            elif len(self._over_cap_rows_hist) == 4:
                tot_den = sum(d for _, d in self._over_cap_rows_hist)
                win_r = (sum(n for n, _ in self._over_cap_rows_hist) / tot_den) if tot_den > 0 else 0.0
                if win_r > self.over_cap_win4:
                    reasons.append(f"4-step rows_over_cap_frac={win_r:.4f} > {self.over_cap_win4}")
            if oc_t > self.over_cap_single:
                reasons.append(f"rows_over_cap_tokens_frac={oc_t:.4f} > {self.over_cap_single}")
            elif len(self._over_cap_toks_hist) == 4:
                tot_den = sum(d for _, d in self._over_cap_toks_hist)
                win_t = (sum(n for n, _ in self._over_cap_toks_hist) / tot_den) if tot_den > 0 else 0.0
                if win_t > self.over_cap_win4:
                    reasons.append(f"4-step rows_over_cap_tokens_frac={win_t:.4f} > {self.over_cap_win4}")
        else:
            oc_r = self._num(logs, "sampling/rows_over_cap_frac")
            oc_t = self._num(logs, "sampling/rows_over_cap_tokens_frac")
            if oc_r is not None:
                self._over_cap_rows_hist.append((oc_r, 1.0))
                if oc_r > self.over_cap_single:
                    reasons.append(f"rows_over_cap_frac={oc_r:.4f} > {self.over_cap_single}")
                elif len(self._over_cap_rows_hist) == 4:
                    win_r = sum(n for n, _ in self._over_cap_rows_hist) / sum(d for _, d in self._over_cap_rows_hist)
                    if win_r > self.over_cap_win4:
                        reasons.append(f"4-step rows_over_cap_frac={win_r:.4f} > {self.over_cap_win4}")
            if oc_t is not None:
                self._over_cap_toks_hist.append((oc_t, 1.0))
                if oc_t > self.over_cap_single:
                    reasons.append(f"rows_over_cap_tokens_frac={oc_t:.4f} > {self.over_cap_single}")
                elif len(self._over_cap_toks_hist) == 4:
                    win_t = sum(n for n, _ in self._over_cap_toks_hist) / sum(d for _, d in self._over_cap_toks_hist)
                    if win_t > self.over_cap_win4:
                        reasons.append(f"4-step rows_over_cap_tokens_frac={win_t:.4f} > {self.over_cap_win4}")

        ess = self._num(logs, "sampling/is_ess_frac")
        if ess is not None and math.isfinite(ess):
            if ess < self.ess_single:
                reasons.append(f"is_ess_frac={ess:.4f} < {self.ess_single}")
            if ess < self.ess_consec2:
                self._ess_low_streak += 1
                if self._ess_low_streak >= 2:
                    reasons.append(f"is_ess_frac<{self.ess_consec2} twice consecutively (latest={ess:.4f})")
            else:
                self._ess_low_streak = 0

        kl = self._num(logs, "kl")
        if kl is not None and math.isfinite(kl):
            if kl > self.kl_single:
                reasons.append(f"kl={kl:.5f} > {self.kl_single}")
            if kl > self.kl_consec2:
                self._kl_high_streak += 1
                if self._kl_high_streak >= 2:
                    reasons.append(f"kl>{self.kl_consec2} twice consecutively (latest={kl:.5f})")
            else:
                self._kl_high_streak = 0

        zg = self._num(logs, "sampling/zero_gradient_round")
        if zg is not None:
            is_zg = 1 if zg >= 0.5 else 0
            self._zero_grad_hist.append(is_zg)
            self._zero_grad_streak = (self._zero_grad_streak + 1) if is_zg else 0
            if self._zero_grad_streak >= self.zero_grad_consec:
                reasons.append(f"zero_gradient_round {self._zero_grad_streak} consecutive (>= {self.zero_grad_consec})")
            elif len(self._zero_grad_hist) == 8 and sum(self._zero_grad_hist) >= self.zero_grad_win8:
                reasons.append(f"zero_gradient_round {sum(self._zero_grad_hist)}/8 (>= {self.zero_grad_win8})")

        return reasons

    def _gather_all_reasons(self, local_reasons: list[str]) -> list[str]:
        if dist.is_available() and dist.is_initialized():
            ws = dist.get_world_size()
            gathered: list[Any] = [None] * ws
            dist.all_gather_object(gathered, local_reasons)
            merged: list[str] = []
            for r_idx, r_list in enumerate(gathered):
                for item in (r_list or []):
                    tag = f"[rank{r_idx}] {item}"
                    if tag not in merged:
                        merged.append(tag)
            return merged
        return list(local_reasons)

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ):
        is_train_log = isinstance(logs, dict) and "loss" in logs
        totals = self._gather_world_over_cap_totals() if is_train_log else None
        raw_kl = getattr(self._trainer, "_stage2_last_raw_kl", None) if (self._trainer is not None and is_train_log) else None
        local_reasons = (
            self.evaluate_step(logs or {}, int(state.global_step), over_cap_totals=totals, raw_kl_status=raw_kl)
            if is_train_log
            else []
        )
        ok_all = rank_consensus(len(local_reasons) == 0).all_ok
        if not ok_all:
            merged_reasons = self._gather_all_reasons(local_reasons)
            self.triggered_reasons.extend(merged_reasons)
            self.stopped = True
            self.stop_reason = (
                f"Stage2RuntimeGuardrailCallback stopped training at step {int(state.global_step)}: "
                + "; ".join(merged_reasons or ["triggered on peer rank"])
            )
            if is_global_main_process():
                logger.error(
                    "%s (preserving preceding clean checkpoint; suppressing save and evaluation).",
                    self.stop_reason,
                )
            control.should_training_stop = True
            control.should_epoch_stop = True
            control.should_save = False
            control.should_evaluate = False
        return control

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any):
        if self.stopped:
            control.should_training_stop = True
            control.should_epoch_stop = True
            control.should_save = False
            control.should_evaluate = False
        return control

    def on_epoch_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any):
        if self.stopped:
            control.should_training_stop = True
            control.should_save = False
            control.should_evaluate = False
        return control
