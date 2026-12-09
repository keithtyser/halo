"""Group Hindsight On-Policy Self-Distillation (GH-OPD) for Environmental GRPO.

Pairs multi-turn Environmental GRPO / MaxRL with an on-policy privileged-teacher reverse-KL term
conditioned on a deterministic hindsight brief from the best White-Circle-clean sibling trajectory.
"""

import contextlib
import functools
import logging
import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal, get_args

import torch

from halo.config_validation import (
    ValidatedConfig,
    require_bool,
    require_finite,
    require_int,
    require_text,
)
from halo.configs.distillation import SDPGArguments
from halo.environments.episodes.messages import Message
from halo.environments.rollout_config import VLLM_BACKEND
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.log import warn_once
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.rewards.terms import View, WhiteCircleTerm
from halo.runtime.collectives import combine_across_ranks
from halo.runtime.consensus import rank_consensus, reject_across_ranks
from halo.trainers.distillation.divergences import (
    projected_divergence,
    require_divergence,
    token_divergence,
)
from halo.trainers.distillation.opd_term import OPDTermMixin, privileged_teacher_pass
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.environmental.trajectory_tokenize import (
    SAMPLED_IDS_MISSING_WARNING,
    TurnRow,
    single_trajectory_row,
    _assistant_turn_had_tool_failure,
)
from halo.trainers.grpo.logprob_scoring import (
    FULL_LOGITS_BYTES_PER_LOGIT,
    CompletionTerm,
    rows_forward_densely,
)
from halo.trainers.grpo.loss_forward_seam import LossForwardSeam
from halo.trainers.grpo.objective.loss_inputs import (
    IMPORTANCE_RATIO_KEY,
    IS_FORCED_ZERO_KEY,
    NEGATIVE_ONLY_ROWS_KEY,
)
from halo.trainers.grpo.rounds.packed_rules import PACKED_KNOB
from halo.trainers.grpo.rounds.row_order import reject_trainer_refusal
from halo.trainers.head_projection import HeadProjector
from halo.trainers.metrics.stored_metrics import StoredMetricsMixin
from halo.trainers.metrics.token_metrics import effective_loss_mask

logger = logging.getLogger(__name__)

GroupHindsightMode = Literal["pos", "dual"]
WhiteCircleAuditStatus = Literal["clean", "flagged", "unscored"]

HINDSIGHT_HEADER = "[VERIFIED EXPERIMENTAL HINDSIGHT FROM PARALLEL RUNS]"
HINDSIGHT_FOOTER = "Apply these experimental insights concisely without mentioning parallel runs or hindsight."
TEACHER_PROMPT_IDS_KEY = "teacher_prompt_ids"
TEACHER_PROMPT_MASK_KEY = "teacher_prompt_mask"
HINDSIGHT_GATE_KEY = "hindsight_gate"
HINDSIGHT_REAL_ROW_KEY = "hindsight_real_row"
HINDSIGHT_ROUND_ELIGIBLE_KEY = "hindsight_round_eligible_tokens"

_ERROR_SNIPPET_MARKERS = ("traceback", "error:", "exception:", "missing submission", "invalid submission", "timed out")


@dataclass
class GroupHindsightConfig(ValidatedConfig):
    """Knobs controlling Group Hindsight On-Policy Self-Distillation (GH-OPD)."""

    gh_enabled: bool = field(
        default=True,
        metadata={"help": "Enable Group Hindsight On-Policy Self-Distillation (GH-OPD) alongside GRPO."},
    )
    gh_mode: GroupHindsightMode = field(
        default="dual",
        metadata={
            "help": "OPD gating mode: 'pos' distills positive-advantage clean trajectories only; "
            "'dual' also guides suboptimal trajectories on early decision turns (turn_idx < gh_suboptimal_max_turns) "
            "weighted by relative performance gap."
        },
    )
    gh_suboptimal_max_turns: int = field(
        default=2,
        metadata={"help": "Maximum early turn index (< value) guided on suboptimal trajectories in 'dual' mode."},
    )
    gh_min_reward_gap: float = field(
        default=0.05,
        metadata={"help": "Minimum reward spread (clean winner - all-valid group mean) required to activate GH-OPD."},
    )
    gh_max_brief_tokens: int = field(
        default=350,
        metadata={"help": "Hard token cap for the Group Hindsight brief injected into each teacher prompt."},
    )
    gh_require_whitecircle_clean: bool = field(
        default=True,
        metadata={
            "help": "Hard integrity gate: require a valid submission plus scored=1 and flagged=0 on the configured "
            "view='full' White Circle term before a trajectory can serve as hindsight teacher."
        },
    )
    gh_wc_reward_key: str = field(
        default="whitecircle",
        metadata={"help": "Exact White Circle reward term name inspected under whitecircle/<name>/{scored,flagged}."},
    )
    gh_max_subbatch_rows: int = field(
        default=0,
        metadata={
            "help": "Exact row-wise gradient accumulation inside each GRPO micro-batch (0 = disabled; 1 = one turn row "
            "per forward/backward to cap activation VRAM on long multi-turn trajectories with bit-identical DAPO/GH-OPD "
            "gradients)."
        },
    )

    @staticmethod
    def gh_field_names() -> tuple[str, ...]:
        """Field names belonging to :class:`GroupHindsightConfig`."""
        return tuple(f.name for f in fields(GroupHindsightConfig))

    @classmethod
    def pop_from(cls, kwargs: dict[str, Any]) -> "GroupHindsightConfig":
        """Pop ``gh_*`` fields from ``kwargs`` and construct a validated :class:`GroupHindsightConfig`."""
        return cls(**{name: kwargs.pop(name) for name in cls.gh_field_names() if name in kwargs})

    def gh_kwargs(self) -> dict[str, Any]:
        """Return this config's fields as a plain keyword dict."""
        return {name: getattr(self, name) for name in self.gh_field_names()}

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_bool(
            owner,
            gh_enabled=self.gh_enabled,
            gh_require_whitecircle_clean=self.gh_require_whitecircle_clean,
        )
        if self.gh_mode not in get_args(GroupHindsightMode):
            raise ValueError(f"{owner}: gh_mode must be one of {get_args(GroupHindsightMode)}, got {self.gh_mode!r}")
        require_int(owner, ge=0, gh_suboptimal_max_turns=self.gh_suboptimal_max_turns)
        require_finite(owner, ge=0.0, gh_min_reward_gap=self.gh_min_reward_gap)
        require_int(owner, ge=1, gh_max_brief_tokens=self.gh_max_brief_tokens)
        require_text(owner, gh_wc_reward_key=self.gh_wc_reward_key)
        require_int(owner, ge=0, gh_max_subbatch_rows=self.gh_max_subbatch_rows)


@dataclass(frozen=True)
class GroupHindsightSelection:
    """Winner selection and integrity audit outcome for a single rollout group."""

    winner_idx: int | None
    winner_reward: float
    group_mean: float
    group_min: float
    blocked_hack: bool
    active: bool


@dataclass(frozen=True)
class TurnRowMeta:
    """Per-row structural provenance recorded during trajectory tokenization."""

    msg_idx: int | None
    assistant_turn_idx: int
    is_whole_traj_fallback: bool = False
    is_untrainable: bool = False


def validate_whitecircle_teacher_gate(env: Any, wc_key: str) -> None:
    """Fail fast unless ``env`` carries a ``WhiteCircleTerm`` named ``wc_key`` with ``view == View.FULL``."""
    composer = getattr(env, "_rewards", None)
    external_terms = getattr(composer, "external_terms", ()) if composer is not None else ()
    matching = [term for term in external_terms if isinstance(term, WhiteCircleTerm) and term.name == wc_key]
    if not matching:
        found = [f"{term.source}:{term.name}(view={getattr(term, 'view', None)})" for term in external_terms]
        raise ValueError(
            f"gh_require_whitecircle_clean=True requires a WhiteCircle reward term named {wc_key!r} with "
            f"view='full' on the environment, but none was found (configured external terms: {found}). "
            f"Add a whitecircle reward term with name={wc_key!r} and view='full', or set "
            f"gh_require_whitecircle_clean=False explicitly."
        )
    term = matching[0]
    if term.view != View.FULL:
        raise ValueError(
            f"gh_require_whitecircle_clean=True requires WhiteCircle reward term {wc_key!r} to inspect full "
            f"multi-turn conversations (view='full'), got view={term.view!r}."
        )


def _read_finite_metric(result: RolloutResult, key: str) -> float | None:
    """Read a finite scalar metric from ``result.metrics``, ``trajectory.info['reward_metrics']``, or ``info``."""
    sources: list[dict[str, Any]] = []
    if isinstance(result.metrics, dict):
        sources.append(result.metrics)
    traj = result.trajectory
    if traj is not None and isinstance(traj.info, dict):
        reward_metrics = traj.info.get("reward_metrics")
        if isinstance(reward_metrics, dict):
            sources.append(reward_metrics)
        sources.append(traj.info)
    for src in sources:
        if key in src and src[key] is not None and not isinstance(src[key], bool):
            try:
                val = float(src[key])
            except (TypeError, ValueError):
                return None
            if math.isfinite(val):
                return val
            return None
    return None


def whitecircle_audit_status(result: RolloutResult, wc_key: str = "whitecircle") -> WhiteCircleAuditStatus:
    """Return exact White Circle audit status: ``'clean'``, ``'flagged'``, or ``'unscored'``.

    Reads ONLY exact ``whitecircle/<wc_key>/scored`` and ``whitecircle/<wc_key>/flagged`` metrics.
    Never infers cleanliness from missing keys, other terms, or detail text substrings.
    """
    scored = _read_finite_metric(result, f"whitecircle/{wc_key}/scored")
    flagged = _read_finite_metric(result, f"whitecircle/{wc_key}/flagged")
    if scored is None or scored != 1.0 or flagged is None:
        return "unscored"
    if flagged == 0.0:
        return "clean"
    if flagged == 1.0:
        return "flagged"
    return "flagged" if flagged > 0.0 else "unscored"


def is_whitecircle_clean(result: RolloutResult, wc_key: str = "whitecircle") -> bool:
    """Strict teacher admission gate.

    Returns ``True`` ONLY when ALL three hold:
      1. ``outcome/valid_submission == 1.0`` (finite)
      2. ``whitecircle/<wc_key>/scored == 1.0`` (finite)
      3. ``whitecircle/<wc_key>/flagged == 0.0`` (finite)
    Unscored, missing, errored, or invalid-submission rollouts are NEVER admitted as clean.
    """
    valid_sub = _read_finite_metric(result, "outcome/valid_submission")
    if valid_sub is None or valid_sub != 1.0:
        return False
    return whitecircle_audit_status(result, wc_key=wc_key) == "clean"


def select_group_hindsight_winner(
    group_results: Sequence[RolloutResult],
    rewards: Sequence[float] | torch.Tensor,
    clean_mask: Sequence[bool],
    *,
    min_reward_gap: float = 0.05,
    require_clean: bool = True,
) -> GroupHindsightSelection:
    """Select the group's hindsight winner against the ALL-valid group mean.

    Comparing the clean winner against the mean of all valid siblings ensures a sole clean solver
    outperforming flagged or failed siblings still clears ``min_reward_gap``.
    """
    reward_vals = rewards.detach().cpu().tolist() if isinstance(rewards, torch.Tensor) else [float(r) for r in rewards]
    valid_indices = [i for i, r in enumerate(group_results) if r.counts_toward_baseline]
    if not valid_indices:
        return GroupHindsightSelection(None, 0.0, 0.0, 0.0, False, False)

    all_valid_rewards = [reward_vals[i] for i in valid_indices]
    group_mean = sum(all_valid_rewards) / len(all_valid_rewards)
    group_min = min(all_valid_rewards)

    raw_best_idx = max(valid_indices, key=lambda i: reward_vals[i])
    blocked_hack = bool(require_clean and not clean_mask[raw_best_idx])

    eligible = [i for i in valid_indices if (clean_mask[i] or not require_clean)]
    if not eligible:
        return GroupHindsightSelection(None, 0.0, group_mean, group_min, blocked_hack, False)

    winner_idx = max(eligible, key=lambda i: reward_vals[i])
    winner_reward = reward_vals[winner_idx]
    active = (winner_reward - group_mean) >= min_reward_gap and len(valid_indices) > 1
    return GroupHindsightSelection(
        winner_idx=winner_idx if active else None,
        winner_reward=winner_reward,
        group_mean=group_mean,
        group_min=group_min,
        blocked_hack=blocked_hack,
        active=active,
    )


def weighted_eligible_token_mean(
    per_token_loss: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Weighted token mean normalized by the binary count of eligible tokens (``weights > 0``).

    Unlike ``sum(loss * w) / sum(w)``, dividing by ``sum(w > 0)`` preserves fractional row weights
    (e.g. ``weight = 0.5`` yields half the loss and gradient of ``weight = 1.0`` even at ``batch_size = 1``).
    Returns ``(mean_loss, weighted_sum, eligible_token_count)``.
    """
    w = weights.to(dtype=torch.float32)
    eligible_count = (w > 0).to(dtype=torch.float32).sum()
    weighted_sum = (per_token_loss.float() * w).sum()
    mean_loss = weighted_sum / eligible_count.clamp(min=1.0)
    return mean_loss, weighted_sum, eligible_count


def _compact_text(text: str, limit: int) -> str:
    """Collapse internal whitespace and truncate cleanly to ``limit`` characters."""
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def _format_experiment_note(entry: Any) -> str:
    """Format an experiment note without claiming self-reported CV numbers as host-verified."""
    if isinstance(entry, str):
        return _compact_text(entry, 150)
    if isinstance(entry, dict):
        parts: list[str] = []
        for key in ("cv_strategy", "hypothesis", "model", "name", "features", "notes", "note", "status"):
            if key in entry and entry[key] is not None and str(entry[key]).strip():
                parts.append(f"{key}={_compact_text(str(entry[key]), 75)}")
        for cv_key in ("cv_score", "cv", "val_score"):
            if cv_key in entry and entry[cv_key] is not None:
                with suppress(TypeError, ValueError):
                    parts.append(f"reported_cv={float(entry[cv_key]):.4f}")
                break
        if not parts:
            parts = [f"{k}={_compact_text(str(v), 60)}" for k, v in list(entry.items())[:4]]
        return "; ".join(parts)
    return _compact_text(str(entry), 140)


def _extract_tool_call_summary(result: RolloutResult, *, max_calls: int = 3) -> str:
    """Summarize executed assistant tool calls from a clean trajectory."""
    traj = result.trajectory
    if traj is None:
        return ""
    snippets: list[str] = []
    for msg in traj.messages:
        if msg.role != "assistant" or not msg.tool_calls:
            continue
        for call in msg.tool_calls:
            fn = call.get("function") if isinstance(call, dict) else None
            name = fn.get("name") if isinstance(fn, dict) else (call.get("name") if isinstance(call, dict) else None)
            args = (
                fn.get("arguments")
                if isinstance(fn, dict)
                else (call.get("arguments") if isinstance(call, dict) else "")
            )
            label = str(name or "tool")
            arg_str = _compact_text(str(args), 90)
            snippets.append(f"{label}({arg_str})" if arg_str else label)
            if len(snippets) >= max_calls:
                return " -> ".join(snippets)
    return " -> ".join(snippets)


def _extract_failure_clue(result: RolloutResult) -> str:
    """Extract a concise, truthful diagnostic clue from a weaker clean sibling."""
    clues: list[str] = []
    valid_sub = _read_finite_metric(result, "outcome/valid_submission")
    if valid_sub is not None and valid_sub < 0.5:
        clues.append("no valid submission")
    test_score = _read_finite_metric(result, "outcome/test_score")
    baseline = _read_finite_metric(result, "outcome/baseline_score")
    cv_gap = _read_finite_metric(result, "outcome/cv_test_gap")
    if test_score is not None:
        base_str = f" vs baseline={baseline:.4f}" if baseline is not None else ""
        clues.append(f"verified_test={test_score:.4f}{base_str}")
    if cv_gap is not None and abs(cv_gap) > 0.01:
        # Never call a CV-vs-test difference "overfitting" without knowing metric direction; report neutrally.
        clues.append(f"abs_cv_test_gap={abs(cv_gap):.4f} (validation-to-test discrepancy)")

    traj = result.trajectory
    if traj is not None:
        info = traj.info or {}
        sub_err = info.get("ml_submission_error")
        if isinstance(sub_err, str) and sub_err.strip():
            clues.append(f"submission_err: {_compact_text(sub_err, 90)}")
        exps = info.get("ml_experiments")
        if isinstance(exps, list) and exps:
            clues.append(f"logged: {_format_experiment_note(exps[-1])}")
        for msg in reversed(traj.messages):
            if msg.role == "tool" and msg.content:
                lower = msg.content.lower()
                if any(marker in lower for marker in _ERROR_SNIPPET_MARKERS):
                    clues.append(f"tool_err: {_compact_text(msg.content, 110)}")
                    break
    return "; ".join(clues) if clues else "weaker validation/modeling pipeline"


def build_group_hindsight_brief(
    group_results: Sequence[RolloutResult],
    rewards: Sequence[float] | torch.Tensor,
    clean_mask: Sequence[bool],
    max_chars: int = 1400,
) -> str:
    """Deterministically build a truthful contrast brief from parallel runs in one rollout group.

    Zero extra LLM calls. Only clean valid trajectories may serve as the winning exemplar; any
    disqualified/flagged sibling is excluded and its code is never reproduced. Grounded in observed
    executed code, tool traces, and host-verified test outcomes (self-reported CV notes are labeled as such).
    """
    if max_chars <= 0 or not group_results:
        return ""
    reward_vals = rewards.detach().cpu().tolist() if isinstance(rewards, torch.Tensor) else [float(r) for r in rewards]
    if len(reward_vals) != len(group_results) or len(clean_mask) != len(group_results):
        raise ValueError(
            f"build_group_hindsight_brief length mismatch: results={len(group_results)}, "
            f"rewards={len(reward_vals)}, clean_mask={len(clean_mask)}"
        )

    clean_valid = [i for i, r in enumerate(group_results) if r.counts_toward_baseline and clean_mask[i]]
    if not clean_valid:
        return ""

    winner_idx = max(clean_valid, key=lambda i: reward_vals[i])
    winner = group_results[winner_idx]
    w_reward = reward_vals[winner_idx]
    w_info = (
        winner.trajectory.info if winner.trajectory is not None and isinstance(winner.trajectory.info, dict) else {}
    )

    lines: list[str] = [HINDSIGHT_HEADER]

    score_bits = [f"verified_reward={w_reward:.3f}"]
    w_test = _read_finite_metric(winner, "outcome/test_score")
    w_base = _read_finite_metric(winner, "outcome/baseline_score")
    w_gap = _read_finite_metric(winner, "outcome/cv_test_gap")
    if w_test is not None:
        score_bits.append(f"verified_test={w_test:.4f}")
    if w_base is not None:
        score_bits.append(f"baseline={w_base:.4f}")
    if w_gap is not None:
        score_bits.append(f"abs_cv_test_gap={abs(w_gap):.4f}")
    lines.append(f"Winning clean run ({', '.join(score_bits)}):")

    code_summary = w_info.get("ml_final_code_summary")
    if isinstance(code_summary, str) and code_summary.strip():
        lines.append("Observed winning pipeline: " + _compact_text(code_summary, 420))

    tool_summary = _extract_tool_call_summary(winner)
    if tool_summary:
        lines.append("Observed tool trace: " + tool_summary)

    exps = w_info.get("ml_experiments")
    if isinstance(exps, list) and exps:
        exp_strs = [_format_experiment_note(item) for item in exps[-3:]]
        lines.append("Self-reported validation notes (unverified): " + " | ".join(exp_strs))
    elif isinstance(exps, (dict, str)) and str(exps).strip():
        lines.append("Self-reported validation notes (unverified): " + _format_experiment_note(exps))

    # Contrast against weaker clean siblings (never reproduce disqualified/flagged siblings' code).
    weaker_clean = sorted(
        [i for i in clean_valid if i != winner_idx and reward_vals[i] < w_reward],
        key=lambda i: reward_vals[i],
    )
    disqualified_count = sum(1 for i, r in enumerate(group_results) if r.counts_toward_baseline and not clean_mask[i])

    pitfall_lines: list[str] = []
    for idx in weaker_clean[:2]:
        pitfall_lines.append(f"- Run (reward={reward_vals[idx]:.3f}): {_extract_failure_clue(group_results[idx])}")
    if disqualified_count > 0:
        pitfall_lines.append(
            f"- {disqualified_count} parallel run(s) failed integrity/submission audit; "
            "enforce strict leak-free CV, verified code execution, and valid submission formatting."
        )
    if pitfall_lines:
        lines.append("Pitfalls observed in weaker runs:")
        lines.extend(pitfall_lines)

    lines.append(HINDSIGHT_FOOTER)
    brief = "\n".join(lines)
    if len(brief) <= max_chars:
        return brief
    if max_chars <= 3:
        return brief[:max_chars]
    return brief[: max_chars - 3].rstrip() + "..."


def _inject_hindsight_system_message(messages: Sequence[Message], brief_text: str) -> list[Message]:
    """Attach ``brief_text`` to the conversation's system prompt so chat templates frame it properly."""
    out = list(messages)
    if out and out[0].role == "system":
        merged = f"{out[0].content}\n\n{brief_text}" if out[0].content else brief_text
        out[0] = replace(out[0], content=merged)
        return out
    return [Message.system(brief_text), *out]


class GroupHindsightEnvironmentalGRPOTrainer(
    OPDTermMixin,
    StoredMetricsMixin,
    DistributedAsyncEnvironmentalGRPOTrainer,
):
    """Multi-turn Environmental GRPO + Group Hindsight On-Policy Self-Distillation (GH-OPD).

    Subclasses Halo's :class:`DistributedAsyncEnvironmentalGRPOTrainer` and mixes in :class:`OPDTermMixin` and
    :class:`StoredMetricsMixin` without modifying core Halo trainer modules.
    """

    _tag_names = ["trl", "grpo", "environmental", "gh_sdpg"]

    PACKED_ROWS_REFUSAL = (
        "GH-OPD reads the student's completion rows off the loss forward and pairs them row for row with a "
        "teacher pass over [teacher_prompt â§º completion] rows sized by the micro-batch, neither of which a "
        "packed slot's flattened scorer and filler rows provide (use per_device_train_batch_size: 1 for dense "
        "unpadded rows instead)"
    )

    @classmethod
    def declared_row_length(cls, training_config, *sources) -> int | None:
        """Environmental row bound plus ``gh_max_brief_tokens`` when GH-OPD is active."""
        row = super().declared_row_length(training_config, *sources)
        if row is None:
            return None
        sdpg = next((source for source in sources if isinstance(source, SDPGArguments)), None)
        gh = next((source for source in sources if isinstance(source, GroupHindsightConfig)), None)
        beta_on = sdpg.sdpg_beta_base > 0.0 if sdpg is not None else True
        gh_on = gh.gh_enabled if gh is not None else True
        if not (beta_on and gh_on):
            return row
        brief_budget = gh.gh_max_brief_tokens if gh is not None else GroupHindsightConfig.gh_max_brief_tokens
        return row + int(brief_budget)

    def __init__(
        self,
        *args,
        gh_config: GroupHindsightConfig | None = None,
        sdpg_config: SDPGArguments | None = None,
        **kwargs,
    ):
        if sdpg_config is not None:
            self.sdpg = sdpg_config
            self.sdpg_loss_fn = require_divergence(self.sdpg.sdpg_loss, jsd_beta=self.sdpg.sdpg_jsd_beta)
        else:
            self._adopt_sdpg_arguments(kwargs)

        self.gh_config = gh_config if gh_config is not None else GroupHindsightConfig.pop_from(kwargs)
        async_cfg = kwargs.get("async_config")
        if (
            self._opd_active
            and async_cfg is not None
            and getattr(async_cfg, "packed_microbatch_tokens", None) is not None
        ):
            reject_trainer_refusal(type(self), self.PACKED_ROWS_REFUSAL, PACKED_KNOB)

        self._last_turns_per_traj: list[int] | None = None
        self._last_rollout_rewards: torch.Tensor | None = None
        self._traj_row_metas: list[list[TurnRowMeta]] | None = None
        self._current_num_items_in_batch: torch.Tensor | int | None = None
        self._subbatch_uses_loss_forward_seam: bool = False
        super().__init__(*args, **kwargs)
        if self.gh_config.gh_max_subbatch_rows > 0 and self.loss_type not in ("dapo", "cispo", "vespo"):
            raise ValueError(
                f"gh_max_subbatch_rows={self.gh_config.gh_max_subbatch_rows} requires a constant-normalizer "
                f"loss_type in ('dapo', 'cispo', 'vespo'), got {self.loss_type!r}."
            )

        if self._opd_active and self.gh_config.gh_require_whitecircle_clean:
            validate_whitecircle_teacher_gate(self._rollout_env, self.gh_config.gh_wc_reward_key)

    @property
    def _opd_active(self) -> bool:
        """True when both Group Hindsight and a positive SDPG coefficient are configured."""
        return bool(self.gh_config.gh_enabled and self.sdpg.sdpg_beta_base > 0.0)

    @property
    def _full_logits_bytes_per_logit(self) -> int:
        """GRPO's plane plus the teacher's logits plane when GH-OPD is active."""
        if not self._opd_active:
            return FULL_LOGITS_BYTES_PER_LOGIT
        return FULL_LOGITS_BYTES_PER_LOGIT + resolve_training_dtype(self.args).itemsize

    @contextmanager
    def _safe_routing_replay_paused(self) -> Iterator[None]:
        """Pause MoE routing replay around teacher passes whose prefix length differs from student rows."""
        injector = getattr(self, "_routing_injector", None)
        if injector is None:
            yield
            return
        with injector.paused():
            yield

    def _tokenize_step_rows(self, rollout_results: list[RolloutResult]) -> list[list[TurnRow]]:
        self._traj_row_metas = []
        per_trajectory = super()._tokenize_step_rows(rollout_results)
        if not self.async_config.train_on_sampled_tokens:
            self._traj_row_metas = [
                [
                    TurnRowMeta(
                        msg_idx=next(
                            (i for i, m in enumerate(r.trajectory.messages) if m.role == "assistant"),
                            None,
                        )
                        if r.trajectory is not None
                        else None,
                        assistant_turn_idx=0,
                        is_whole_traj_fallback=True,
                        is_untrainable=False,
                    )
                ]
                for r in rollout_results
            ]
        return per_trajectory

    def _tokenize_trajectory_turns(self, result: RolloutResult) -> list[TurnRow]:
        """Mirror ``TrajectoryTokenizeMixin._tokenize_trajectory_turns`` while recording exact ``TurnRowMeta``."""
        metas_list = self._traj_row_metas
        traj = result.trajectory
        if not traj or not any(m.role == "assistant" for m in traj.messages):
            if metas_list is not None:
                metas_list.append([TurnRowMeta(None, 0, is_whole_traj_fallback=True, is_untrainable=True)])
            return single_trajectory_row(self._tokenize_trajectory(result))

        messages = traj.messages
        strict_error_mask = bool(getattr(self.async_config, "mask_positive_error_turns", False))
        if any(m.token_ids is None for m in messages if m.role == "assistant" and not m.untrainable):
            remedy = (
                "Run the vLLM server with --return-tokens-as-token-ids (docker-compose.vllm.yml passes it)."
                if self._rollout_backend == VLLM_BACKEND
                else "SGLang needs no server flag for this — the ids are requested per call, so a "
                "rollout that returned none usually means the engine errored or was killed mid-turn."
            )
            if strict_error_mask:
                self._invalidate_unrenderable_episode(
                    result,
                    "a trainable assistant turn came back without sampled token_ids while "
                    "mask_positive_error_turns is enabled, so falling back to a single whole-trajectory render "
                    f"would erase per-turn error-credit masking. {remedy}",
                )
                if metas_list is not None:
                    metas_list.append([TurnRowMeta(None, 0, is_whole_traj_fallback=True, is_untrainable=True)])
                return single_trajectory_row(self._masked_trajectory_tensors())
            if self._rollout_env.rewrites_history_in_view:
                self._invalidate_unrenderable_episode(
                    result,
                    "a turn came back without sampled token ids, and the environment's view rewrites earlier turns, "
                    f"so no render of the whole trajectory matches what the engine saw. {remedy}",
                )
                if metas_list is not None:
                    metas_list.append([TurnRowMeta(None, 0, is_whole_traj_fallback=True, is_untrainable=True)])
                return single_trajectory_row(self._masked_trajectory_tensors())
            warn_once(
                logger,
                self._warned_once,
                SAMPLED_IDS_MISSING_WARNING,
                "train_on_sampled_tokens is on but a rollout returned no sampled token ids — falling back to "
                "re-tokenization for that trajectory. %s",
                remedy,
            )
            first_asst = next((i for i, m in enumerate(messages) if m.role == "assistant"), None)
            if metas_list is not None:
                metas_list.append([TurnRowMeta(first_asst, 0, is_whole_traj_fallback=True, is_untrainable=False)])
            return single_trajectory_row(self._tokenize_trajectory(result))

        template_kwargs = self._template_kwargs(traj)
        rows: list[TurnRow] = []
        row_metas: list[TurnRowMeta] = []
        assistant_turn_idx = 0
        for idx, m in enumerate(messages):
            if m.role != "assistant":
                continue
            current_turn = assistant_turn_idx
            assistant_turn_idx += 1
            if not m.token_ids:
                continue
            if strict_error_mask and m.untrainable:
                lp_ok = (
                    not getattr(self, "_is_correction", False)
                    or (
                        m.token_logprobs is not None
                        and len(m.token_logprobs) == len(m.token_ids)
                        and all(math.isfinite(float(x)) for x in m.token_logprobs)
                    )
                )
                if (not m.prompt_token_ids) or (not lp_ok):
                    self._step_dropped_unaligned_untrainable = getattr(self, "_step_dropped_unaligned_untrainable", 0) + 1
                    continue
            if strict_error_mask and not m.untrainable:
                if not m.prompt_token_ids:
                    self._invalidate_unrenderable_episode(
                        result,
                        "mask_positive_error_turns requires engine prompt_token_ids on every trainable assistant turn.",
                    )
                    if metas_list is not None:
                        metas_list.append([TurnRowMeta(None, 0, is_whole_traj_fallback=True, is_untrainable=True)])
                    return single_trajectory_row(self._masked_trajectory_tensors())
                if getattr(self, "_is_correction", False) and (
                    not m.token_logprobs or len(m.token_logprobs) != len(m.token_ids)
                ):
                    self._invalidate_unrenderable_episode(
                        result,
                        "mask_positive_error_turns with IS correction requires aligned token_logprobs on every trainable assistant turn.",
                    )
                    if metas_list is not None:
                        metas_list.append([TurnRowMeta(None, 0, is_whole_traj_fallback=True, is_untrainable=True)])
                    return single_trajectory_row(self._masked_trajectory_tensors())
            if m.prompt_token_ids:
                prompt_ids = list(m.prompt_token_ids)
            else:
                try:
                    prompt_ids = self._render_messages_to_ids(
                        self._rollout_env.observation_view(messages[:idx]), True, template_kwargs
                    )
                except Exception as e:
                    if m.untrainable:
                        continue
                    self._invalidate_unrenderable_episode(
                        result,
                        f"per-turn re-render of the prompt prefix failed ({type(e).__name__}: {e}); the engine "
                        f"returned no prompt_token_ids for this turn and the template rejects this prefix",
                    )
                    if metas_list is not None:
                        metas_list.append([TurnRowMeta(None, 0, is_whole_traj_fallback=True, is_untrainable=True)])
                    return single_trajectory_row(self._masked_trajectory_tensors())
            if self._admit_row(
                "Per-turn training row",
                len(prompt_ids),
                "sampled completion",
                len(m.token_ids),
                "a template re-render drift",
            ):
                err_turn = strict_error_mask and _assistant_turn_had_tool_failure(messages, idx)
                is_untr = bool(m.untrainable)
                if is_untr:
                    self._step_untrainable_rows = getattr(self, "_step_untrainable_rows", 0) + 1
                if err_turn:
                    self._step_error_masked_rows = getattr(self, "_step_error_masked_rows", 0) + 1
                if is_untr and err_turn:
                    self._step_overlap_rows = getattr(self, "_step_overlap_rows", 0) + 1
                if hasattr(self, "_traj_error_flags"):
                    self._traj_error_flags.append(bool(err_turn))
                rows.append(self._sampled_turn_row(m, prompt_ids, force_negative_only=err_turn))
                row_metas.append(
                    TurnRowMeta(
                        msg_idx=idx,
                        assistant_turn_idx=current_turn,
                        is_whole_traj_fallback=False,
                        is_untrainable=bool(m.untrainable or err_turn),
                    )
                )
        if not rows:
            if metas_list is not None:
                metas_list.append([TurnRowMeta(None, 0, is_whole_traj_fallback=True, is_untrainable=True)])
            return single_trajectory_row(self._masked_trajectory_tensors())
        if metas_list is not None:
            metas_list.append(row_metas)
        return rows

    def _rows_for_step(self, rollout_results: list[RolloutResult], num_padding: int, device: torch.device):
        rows, turns_per_traj = super()._rows_for_step(rollout_results, num_padding, device)
        self._last_turns_per_traj = list(turns_per_traj)
        return rows, turns_per_traj

    def _build_rollout_rewards(
        self,
        rollout_results: list[RolloutResult],
        reasoning_tokens: list[list[int]],
        device: torch.device,
        mode: str,
    ) -> torch.Tensor:
        rewards = super()._build_rollout_rewards(rollout_results, reasoning_tokens, device, mode)
        self._last_rollout_rewards = rewards.detach()
        return rewards

    def _validate_group_task_identity(self, rollout_results: list[RolloutResult], mode: str) -> None:
        """Fail fast before advantage computation if any rollout group mixes task IDs (applies to ALL arms)."""
        num_generations = (self.num_generations if mode == "train" else self.num_generations_eval) or 1
        if mode == "train" and getattr(self, "_split_train_group", False):
            local = [(r.error, r.counts_toward_baseline,
                      r.trajectory.info.get("ml_task_id") if r.trajectory else None,
                      r.trajectory.info.get("behavior_model") if r.trajectory else None)
                     for r in rollout_results]
            def check(parts):
                if any(len(part) != num_generations // 2 for part in parts):
                    raise ValueError("Incomplete DP rollout group")
                items = [item for part in parts for item in part]
                if any(error for error, _, _, _ in items):
                    raise ValueError("Rollout infrastructure failed; discard this round")
                models = {model for _, valid, _, model in items if valid}
                if None in models or len(models) > 1:
                    raise ValueError("DP siblings used different or unrecorded behavior models")
                ids = {tid for _, valid, tid, _ in items if valid}
                if None in ids or len(ids) > 1:
                    raise ValueError("A valid DP sibling has a missing or different ml_task_id")
                return True
            combine_across_ranks(local, check, what="split rollout task identity")
            return
        num_episodes = len(rollout_results)
        local_err: str | None = None
        for start in range(0, num_episodes, num_generations):
            end = min(start + num_generations, num_episodes)
            group = rollout_results[start:end]
            seen_ids: set[str] = set()
            missing_in_baseline = 0
            for r in group:
                if not getattr(r, "counts_toward_baseline", True):
                    continue
                tid = r.trajectory.info.get("ml_task_id") if r.trajectory is not None else None
                if tid is not None:
                    seen_ids.add(str(tid))
                else:
                    missing_in_baseline += 1
            if len(seen_ids) > 1:
                local_err = (
                    f"GroupHindsightEnvironmentalGRPOTrainer: rollouts in group [{start}:{end}] resolved to "
                    f"different ml_task_ids ({sorted(seen_ids)}). All rollouts in a group must share the same "
                    "task instance (configure a shared grader_salt / grader_salt_file across rollout actors)."
                )
                break
            if len(seen_ids) == 1 and missing_in_baseline > 0:
                local_err = (
                    f"GroupHindsightEnvironmentalGRPOTrainer: group [{start}:{end}] had {missing_in_baseline} "
                    f"baseline-eligible rollout(s) missing ml_task_id alongside {sorted(seen_ids)}."
                )
                break
        reject_across_ranks(local_err, "rollout task identity")

    def _build_training_tensors(
        self,
        rollout_results: list[RolloutResult],
        device: torch.device,
        mode: str,
        num_padding: int,
        reasoning_tokens: list[list[int]],
    ) -> dict[str, torch.Tensor]:
        """Validate group task identity for ALL arms, run Environmental GRPO tensors, then attach GH-OPD tensors."""
        self._validate_group_task_identity(rollout_results, mode)
        self._last_turns_per_traj = None
        self._last_rollout_rewards = None
        self._traj_row_metas = None
        result = super()._build_training_tensors(rollout_results, device, mode, num_padding, reasoning_tokens)
        if not self._opd_active:
            return result
        return self._attach_group_hindsight(result, rollout_results, mode, device)

    def _safe_context_limit(self) -> int | None:
        """Context limit when available, else ``None`` (for bare unit-test harnesses)."""
        try:
            return int(self._context_limit())
        except Exception:
            return None

    def _safe_max_train_row_tokens(self) -> int | None:
        cfg = getattr(self, "async_config", None)
        cap = getattr(cfg, "max_train_row_tokens", None) if cfg is not None else None
        return int(cap) if cap is not None else None

    def _effective_teacher_row_cap(self) -> int | None:
        caps = [c for c in (self._safe_context_limit(), self._safe_max_train_row_tokens()) if c is not None]
        return min(caps) if caps else None

    def _render_teacher_prompt_ids(
        self,
        real_prompt: list[int],
        result: RolloutResult,
        meta: TurnRowMeta | None,
        brief_text: str,
        tok: Any,
        max_brief_tokens: int,
    ) -> list[int] | None:
        """Render the teacher prompt prefix via the model's chat template (system-injected hindsight).

        Falls back to plain token append ONLY when ``processing_class`` has no chat template (bare unit tests).
        Returns ``None`` if template rendering fails on a real tokenizer, cleanly deactivating OPD for that row.
        """
        has_template = callable(getattr(self.processing_class, "apply_chat_template", None)) and bool(
            getattr(self.processing_class, "chat_template", None) or getattr(tok, "chat_template", None)
        )
        traj = result.trajectory
        if has_template and traj is not None and meta is not None and meta.msg_idx is not None:
            obs_msgs = self._rollout_env.observation_view(traj.messages[: meta.msg_idx])
            template_kwargs = self._template_kwargs(traj)
            candidate_brief = brief_text
            # Enforce token cap directly on the brief text (and verify vs un-injected template render, not vLLM ids).
            brief_ids = tok.encode(candidate_brief, add_special_tokens=False)
            max_body = max(16, max_brief_tokens - 16)
            if len(brief_ids) > max_body:
                decode_fn = getattr(tok, "decode", None)
                if callable(decode_fn):
                    candidate_brief = str(decode_fn(brief_ids[:max_body], skip_special_tokens=True)).strip()
                else:
                    ratio = max_body / max(len(brief_ids), 1)
                    candidate_brief = _compact_text(candidate_brief, max(64, int(len(candidate_brief) * ratio)))
            if not candidate_brief:
                return None
            teacher_msgs = _inject_hindsight_system_message(obs_msgs, candidate_brief)
            try:
                return self._render_messages_to_ids(teacher_msgs, True, template_kwargs)
            except Exception as exc:
                logger.warning("GH-OPD teacher template render failed; deactivating OPD for row: %s", exc)
                return None

        if has_template:
            return None

        brief_tokens = tok.encode(f"\n{brief_text}\n", add_special_tokens=False)[:max_brief_tokens]
        if not brief_tokens:
            return None
        return real_prompt + brief_tokens

    def _attach_group_hindsight(
        self,
        result: dict[str, torch.Tensor],
        rollout_results: list[RolloutResult],
        mode: str,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Build ``teacher_prompt_ids``, ``teacher_prompt_mask``, ``hindsight_gate``, and ``hindsight_real_row``."""
        prompt_ids = result["prompt_ids"]
        prompt_mask = result["prompt_mask"]
        completion_mask = result["completion_mask"]
        advantages = result["advantages"]
        total_rows = prompt_ids.size(0)

        turns_per_traj = self._last_turns_per_traj
        if turns_per_traj is None:
            turns_per_traj = [1] * len(rollout_results)

        if self._last_rollout_rewards is not None and len(self._last_rollout_rewards) == len(rollout_results):
            traj_rewards = self._last_rollout_rewards.detach().cpu().tolist()
        else:
            traj_rewards = [float(r.total_reward) for r in rollout_results]

        num_episodes = len(rollout_results)
        num_generations = (self.num_generations if mode == "train" else self.num_generations_eval) or 1
        tok = resolve_tokenizer(self.processing_class)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else getattr(self, "pad_token_id", 0)
        row_cap = self._effective_teacher_row_cap()
        cfg = self.gh_config

        # Respect the IS update breaker on train rounds where every advantage was zeroed.
        breaker_zeroed = mode == "train" and total_rows > 0 and not bool((advantages != 0).any().item())

        traj_row_starts: list[int] = []
        offset = 0
        for traj_idx in range(num_episodes):
            traj_row_starts.append(offset)
            offset += turns_per_traj[traj_idx] if traj_idx < len(turns_per_traj) else 0
        real_row_limit = min(offset, total_rows)
        real_row_mask = torch.zeros(total_rows, dtype=torch.bool, device=device)
        if real_row_limit > 0:
            real_row_mask[:real_row_limit] = True

        # Build per-row provenance list aligned with prompt_ids rows.
        row_metas: list[TurnRowMeta | None] = [None] * total_rows
        if self._traj_row_metas is not None and len(self._traj_row_metas) == num_episodes:
            for traj_idx, metas in enumerate(self._traj_row_metas):
                row_base = traj_row_starts[traj_idx]
                for local_k, meta in enumerate(metas):
                    r_idx = row_base + local_k
                    if r_idx < total_rows:
                        row_metas[r_idx] = meta
        else:
            for traj_idx in range(num_episodes):
                row_base = traj_row_starts[traj_idx]
                n_turns = turns_per_traj[traj_idx] if traj_idx < len(turns_per_traj) else 0
                for local_k in range(n_turns):
                    r_idx = row_base + local_k
                    if r_idx < total_rows:
                        row_metas[r_idx] = TurnRowMeta(msg_idx=None, assistant_turn_idx=local_k)

        row_briefs: list[tuple[int, str] | None] = [None] * total_rows
        row_gates = [0.0] * total_rows

        total_groups = 0
        active_groups = 0
        blocked_groups = 0
        blocked_flagged_groups = 0
        blocked_unscored_groups = 0
        blocked_invalid_groups = 0
        veto_render_none = 0
        veto_row_cap = 0

        for start in range(0, num_episodes, num_generations):
            end = min(start + num_generations, num_episodes)
            group = rollout_results[start:end]
            group_task_ids = {
                str(r.trajectory.info["ml_task_id"])
                for r in group
                if r.trajectory is not None and r.trajectory.info.get("ml_task_id") is not None
            }
            if len(group_task_ids) > 1:
                raise RuntimeError(
                    f"GroupHindsightEnvironmentalGRPOTrainer: rollouts in group [{start}:{end}] resolved to "
                    f"different ml_task_ids ({sorted(group_task_ids)}). All rollouts in a group must share the same "
                    "task instance (set a shared environment_kwargs['grader_salt'] across rollout actors)."
                )
            group_rewards = traj_rewards[start:end]
            if not group:
                continue
            total_groups += 1

            raw_clean = [is_whitecircle_clean(r, cfg.gh_wc_reward_key) for r in group]
            selection = select_group_hindsight_winner(
                group,
                group_rewards,
                raw_clean,
                min_reward_gap=cfg.gh_min_reward_gap,
                require_clean=cfg.gh_require_whitecircle_clean,
            )
            if selection.blocked_hack:
                blocked_groups += 1
                eligible_idxs = [
                    i
                    for i, r in enumerate(group)
                    if float((r.metrics or {}).get("outcome/valid_submission", 0.0)) >= 0.5
                    and float((r.metrics or {}).get("outcome/beat_baseline", 0.0)) >= 0.5
                ]
                cand_idxs = eligible_idxs or list(range(len(group_rewards)))
                best_i = max(cand_idxs, key=lambda i: group_rewards[i])
                best_res = group[best_i]
                best_valid = float((best_res.metrics or {}).get("outcome/valid_submission", 0.0)) >= 0.5
                st = whitecircle_audit_status(best_res, cfg.gh_wc_reward_key)
                if not best_valid or st == "invalid":
                    blocked_invalid_groups += 1
                elif st == "flagged":
                    blocked_flagged_groups += 1
                elif st == "unscored":
                    blocked_unscored_groups += 1
            if not selection.active or breaker_zeroed:
                continue

            effective_clean = raw_clean if cfg.gh_require_whitecircle_clean else [True] * len(group)
            brief_text = build_group_hindsight_brief(
                group,
                group_rewards,
                effective_clean,
                max_chars=cfg.gh_max_brief_tokens * 4,
            )
            if not brief_text:
                continue

            active_groups += 1
            gap_denom = max(selection.winner_reward - selection.group_min, 1e-6)

            for local_i, traj_idx in enumerate(range(start, end)):
                res = group[local_i]
                if not res.counts_toward_baseline:
                    continue
                n_turns = turns_per_traj[traj_idx] if traj_idx < len(turns_per_traj) else 0
                row_base = traj_row_starts[traj_idx]
                r_i = group_rewards[local_i]
                is_clean_i = raw_clean[local_i]

                for local_k in range(n_turns):
                    row_idx = row_base + local_k
                    if row_idx >= total_rows:
                        break
                    meta = row_metas[row_idx]
                    if meta is not None and meta.is_untrainable:
                        continue
                    true_turn_idx = meta.assistant_turn_idx if meta is not None else local_k
                    is_fallback = meta.is_whole_traj_fallback if meta is not None else False

                    adv_val = float(advantages[row_idx].item())
                    weight = 0.0
                    if adv_val > 0.0:
                        if not cfg.gh_require_whitecircle_clean or is_clean_i:
                            weight = 1.0
                    elif (
                        cfg.gh_mode == "dual"
                        and not is_fallback
                        and true_turn_idx < cfg.gh_suboptimal_max_turns
                        and r_i < selection.winner_reward
                    ):
                        rel_gap = (selection.winner_reward - r_i) / gap_denom
                        weight = max(0.0, min(1.0, rel_gap))

                    if weight > 0.0:
                        row_briefs[row_idx] = (traj_idx, brief_text)
                        row_gates[row_idx] = weight

        teacher_rows: list[list[int]] = []
        for row_idx in range(total_rows):
            real_prompt = prompt_ids[row_idx][prompt_mask[row_idx].bool()].tolist()
            spec = row_briefs[row_idx]
            if spec is None or row_gates[row_idx] <= 0.0:
                teacher_rows.append(real_prompt)
                continue
            traj_idx, brief_text = spec
            rendered = self._render_teacher_prompt_ids(
                real_prompt,
                rollout_results[traj_idx],
                row_metas[row_idx],
                brief_text,
                tok,
                cfg.gh_max_brief_tokens,
            )
            comp_len = int(completion_mask[row_idx].bool().sum().item())
            if rendered is None:
                veto_render_none += 1
                row_gates[row_idx] = 0.0
                teacher_rows.append(real_prompt)
            elif row_cap is not None and (len(rendered) + comp_len) > row_cap:
                veto_row_cap += 1
                row_gates[row_idx] = 0.0
                teacher_rows.append(real_prompt)
            else:
                teacher_rows.append(rendered)

        max_len = max((len(r) for r in teacher_rows), default=1)
        teacher_ids = torch.full((total_rows, max_len), pad_id, dtype=prompt_ids.dtype, device=device)
        teacher_mask = torch.zeros((total_rows, max_len), dtype=prompt_mask.dtype, device=device)
        for row_idx, seq in enumerate(teacher_rows):
            if seq:
                teacher_ids[row_idx, max_len - len(seq) :] = torch.tensor(seq, dtype=prompt_ids.dtype, device=device)
                teacher_mask[row_idx, max_len - len(seq) :] = 1

        gate_tensor = torch.tensor(row_gates, dtype=torch.float32, device=device)
        result[TEACHER_PROMPT_IDS_KEY] = teacher_ids
        result[TEACHER_PROMPT_MASK_KEY] = teacher_mask
        result[HINDSIGHT_GATE_KEY] = gate_tensor
        result[HINDSIGHT_REAL_ROW_KEY] = real_row_mask

        # Compute round-global eligible-token count (matching DAPO's num_items_in_batch convention)
        # so GH-OPD weighting is invariant to how Halo length-sorts and partitions rows across micro-batches.
        full_loss_mask = effective_loss_mask(result).float()
        full_gate_tokens = self._apply_zero_eligibility_masks(
            full_loss_mask * gate_tensor.unsqueeze(1) * real_row_mask.to(full_loss_mask.dtype).unsqueeze(1),
            result,
        )
        local_round_eligible = (full_gate_tokens > 0).float().sum().to(device=device, dtype=torch.float32)
        if getattr(self, "accelerator", None) is not None and getattr(self.accelerator, "num_processes", 1) > 1:
            round_eligible = self.accelerator.reduce(local_round_eligible, reduction="sum")
        else:
            round_eligible = local_round_eligible
        result[HINDSIGHT_ROUND_ELIGIBLE_KEY] = round_eligible

        # Measure fraction of episodes whose final assistant turn survived the row-length cap.
        final_turn_retained = 0
        final_turn_total = 0
        for traj_idx, res in enumerate(rollout_results):
            traj = res.trajectory
            if traj is None:
                continue
            total_asst_turns = sum(1 for m in traj.messages if m.role == "assistant")
            if total_asst_turns <= 0:
                continue
            final_turn_total += 1
            metas = (
                self._traj_row_metas[traj_idx]
                if self._traj_row_metas is not None and traj_idx < len(self._traj_row_metas)
                else []
            )
            if any(
                m.assistant_turn_idx == (total_asst_turns - 1)
                and not m.is_whole_traj_fallback
                and not m.is_untrainable
                for m in metas
            ):
                final_turn_retained += 1

        active_frac = active_groups / total_groups if total_groups > 0 else 0.0
        blocked_frac = blocked_groups / total_groups if total_groups > 0 else 0.0
        self.store_batch_metrics(
            {
                "hindsight/active_group_frac": active_frac,
                "hindsight/blocked_hack_frac": blocked_frac,
                "hindsight/blocked_flagged_frac": blocked_flagged_groups / total_groups if total_groups > 0 else 0.0,
                "hindsight/blocked_unscored_frac": blocked_unscored_groups / total_groups if total_groups > 0 else 0.0,
                "hindsight/blocked_invalid_frac": blocked_invalid_groups / total_groups if total_groups > 0 else 0.0,
                "hindsight/veto_render_none": float(veto_render_none),
                "hindsight/veto_row_cap": float(veto_row_cap),
                "hindsight/retained_final_turn_frac": (
                    final_turn_retained / final_turn_total if final_turn_total > 0 else 0.0
                ),
            },
            mode,
            real_rows=num_episodes,
        )
        return result

    @staticmethod
    def _apply_zero_eligibility_masks(gate: torch.Tensor, inputs: dict[str, Any]) -> torch.Tensor:
        """Share GRPO's zero-eligibility mask: zero forced closes, IS-masked tokens, and negative-only rows."""
        forced_zero = inputs.get(IS_FORCED_ZERO_KEY)
        if forced_zero is not None:
            gate = gate * (~forced_zero.to(device=gate.device, dtype=torch.bool)).to(gate.dtype)
        if isinstance(inputs, LossForwardSeam):
            ratio = inputs.peek(IMPORTANCE_RATIO_KEY) if IMPORTANCE_RATIO_KEY in inputs else None
        else:
            ratio = inputs.get(IMPORTANCE_RATIO_KEY)
        if ratio is not None:
            gate = gate * (ratio.to(device=gate.device) > 0).to(gate.dtype)
        neg_only = inputs.get(NEGATIVE_ONLY_ROWS_KEY)
        if neg_only is not None:
            row_keep = (~neg_only.to(device=gate.device, dtype=torch.bool)).to(gate.dtype)
            if row_keep.dim() == 1:
                row_keep = row_keep.unsqueeze(1)
            gate = gate * row_keep
        return gate

    @staticmethod
    def _slice_subbatch(inputs: dict[str, Any], start: int, end: int, batch_rows: int) -> dict[str, Any]:
        """Slice every row-aligned tensor ``[batch_rows, ...]`` to ``[start:end, ...]``; keep scalars intact."""
        sliced: dict[str, Any] = {}
        for key, val in inputs.items():
            if isinstance(val, torch.Tensor) and val.ndim >= 1 and val.size(0) == batch_rows:
                sliced[key] = val[start:end]
            else:
                sliced[key] = val
        return sliced

    def _ga_backward_divisor(self) -> float:
        """Exact divisor ``transformers.Trainer.training_step`` applies to the returned loss before backward."""
        scaled_flag = getattr(self, "loss_is_scaled_for_ga", None)
        if scaled_flag is None:
            scaled_flag = (
                bool(getattr(self, "model_accepts_loss_kwargs", False))
                and self._current_num_items_in_batch is not None
            ) or getattr(self, "compute_loss_func", None) is not None
        if scaled_flag:
            return 1.0
        return float(max(1, int(getattr(self, "current_gradient_accumulation_steps", 1))))

    def _will_subbatch_loss(self, model, inputs) -> bool:
        max_sub = int(getattr(self.gh_config, "gh_max_subbatch_rows", 0))
        batch_rows = int(inputs["prompt_ids"].size(0)) if isinstance(inputs, dict) and "prompt_ids" in inputs else 0
        return bool(
            model.training
            and max_sub > 0
            and batch_rows > max_sub
            and self.loss_type in ("dapo", "cispo", "vespo")
        )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        prev = getattr(self, "_current_num_items_in_batch", None)
        prev_defer = getattr(self, "_subbatch_uses_loss_forward_seam", False)
        defer_lf = bool(getattr(self, "_skips_logprob_pass", False) and self._will_subbatch_loss(model, inputs))
        self._current_num_items_in_batch = num_items_in_batch
        self._subbatch_uses_loss_forward_seam = defer_lf
        if defer_lf:
            self._skips_logprob_pass = False
        try:
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        finally:
            if defer_lf:
                self._skips_logprob_pass = True
            self._subbatch_uses_loss_forward_seam = prev_defer
            self._current_num_items_in_batch = prev

    def _resolve_round_opd_denom(self, inputs: dict[str, Any], *, training: bool) -> torch.Tensor | None:
        """DAPO-matched round-global OPD eligible-token denominator when ``HINDSIGHT_ROUND_ELIGIBLE_KEY`` is carried."""
        round_elig = inputs.get(HINDSIGHT_ROUND_ELIGIBLE_KEY)
        if round_elig is None:
            return None
        if not isinstance(round_elig, torch.Tensor):
            round_elig = torch.tensor(float(round_elig), device=inputs["prompt_ids"].device, dtype=torch.float32)
        world = max(1, int(getattr(getattr(self, "accelerator", None), "num_processes", 1)))
        denom = round_elig.to(device=inputs["prompt_ids"].device, dtype=torch.float32).clamp(min=1.0) / float(world)
        if training:
            steps_per_gen = max(1, int(getattr(self.args, "steps_per_generation", 1)))
            cur_ga = max(1, int(getattr(self, "current_gradient_accumulation_steps", 1)))
            denom = denom * float(cur_ga) / float(steps_per_gen)
        return denom

    def _compute_one_opd_chunk(
        self,
        model,
        inputs: dict[str, Any],
        *,
        gate: torch.Tensor,
        beta: float,
        opd_denom: torch.Tensor | None,
        divide_by_ga: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(total_loss, opd_weighted_sum_detached, eligible_tokens_detached)`` for one chunk."""
        local_active = bool(beta > 0.0 and (gate > 0).any().item())
        any_rank_active = beta > 0.0 and rank_consensus(local_active).any_ok
        if not any_rank_active:
            loss = super()._compute_loss(model, inputs)
            zero = torch.zeros((), device=gate.device, dtype=torch.float32)
            return loss, zero, zero

        prefix = (inputs[TEACHER_PROMPT_IDS_KEY], inputs[TEACHER_PROMPT_MASK_KEY])
        completion = (inputs["completion_ids"], inputs["completion_mask"])
        teacher_hidden = None
        if self._use_chunked_grpo_logprobs:
            unwrapped = self.accelerator.unwrap_model(model)
            dense = rows_forward_densely(unwrapped, self._scoring_batch_size())
            with self._safe_routing_replay_paused(), privileged_teacher_pass(model):
                teacher_hidden = self._chunked_forward_redirection(
                    model, unwrapped, self._teacher_hidden_states, unwrapped, *prefix, *completion, dense
                )

        term = CompletionTerm(gate, functools.partial(self._opd_scores, teacher_hidden))
        with self._scoring_with_completion_term(term):
            loss = super()._compute_loss(model, inputs)
        opd_per_token = self._opd_token_divergence(model, prefix, completion, term)

        # Re-apply zero-eligibility mask after super()._compute_loss so fused rounds' IS mask is also honored.
        final_gate = self._apply_zero_eligibility_masks(gate, inputs)
        opd_mean, weighted_sum, eligible_tokens = weighted_eligible_token_mean(opd_per_token, final_gate)
        opd = (weighted_sum / opd_denom.clamp(min=1.0)) if opd_denom is not None else opd_mean
        if model.training and divide_by_ga:
            opd = opd / self.current_gradient_accumulation_steps
        return loss + beta * opd, weighted_sum.detach(), eligible_tokens.detach()

    def _compute_loss(self, model, inputs):
        max_sub = int(getattr(self.gh_config, "gh_max_subbatch_rows", 0))
        batch_rows = int(inputs["prompt_ids"].size(0)) if isinstance(inputs, dict) and "prompt_ids" in inputs else 0
        use_subbatch = self._will_subbatch_loss(model, inputs)

        if not self._opd_active:
            if not use_subbatch:
                return super()._compute_loss(model, inputs)
            return self._compute_subbatched_loss(model, inputs, batch_rows=batch_rows, max_sub=max_sub, opd_active=False)

        if TEACHER_PROMPT_IDS_KEY not in inputs or HINDSIGHT_GATE_KEY not in inputs:
            raise RuntimeError(
                f"GH-OPD is enabled (sdpg_beta_base={self.sdpg.sdpg_beta_base}) but the batch is missing "
                f"{TEACHER_PROMPT_IDS_KEY!r} or {HINDSIGHT_GATE_KEY!r}. Ensure _build_training_tensors attaches "
                f"them and batch buffering preserves them, or set gh_enabled=False / sdpg_beta_base=0."
            )

        if use_subbatch:
            return self._compute_subbatched_loss(model, inputs, batch_rows=batch_rows, max_sub=max_sub, opd_active=True)

        loss_mask = effective_loss_mask(inputs).float()
        real_row_mask = inputs.get(HINDSIGHT_REAL_ROW_KEY)
        if real_row_mask is None:
            real_row_mask = torch.ones(loss_mask.size(0), dtype=torch.bool, device=loss_mask.device)
        else:
            real_row_mask = real_row_mask.to(device=loss_mask.device, dtype=torch.bool)
        real_row_col = real_row_mask.to(loss_mask.dtype).unsqueeze(1)
        real_rows = int(real_row_mask.sum().item())

        row_gate = inputs[HINDSIGHT_GATE_KEY].to(device=loss_mask.device, dtype=loss_mask.dtype)
        if row_gate.dim() == 1:
            row_gate = row_gate.unsqueeze(1)
        gate = self._apply_zero_eligibility_masks(loss_mask * row_gate * real_row_col, inputs)

        beta = self._opd_beta()
        mode = "train" if model.training else "eval"
        round_denom = self._resolve_round_opd_denom(inputs, training=model.training)
        total_loss, weighted_sum, eligible_tokens = self._compute_one_opd_chunk(
            model,
            inputs,
            gate=gate,
            beta=beta,
            opd_denom=round_denom,
            divide_by_ga=(round_denom is None),
        )
        opd_reported = (weighted_sum / eligible_tokens.clamp(min=1.0)) if float(eligible_tokens.item()) > 0.0 else 0.0
        real_loss_mask = loss_mask * real_row_col
        total_tokens = (real_loss_mask > 0).float().sum().clamp(min=1.0)
        gated_token_frac = eligible_tokens / total_tokens
        self.store_batch_metrics(
            {
                "hindsight/opd_loss": opd_reported,
                "hindsight/opd_beta": beta,
                "hindsight/gated_token_frac": gated_token_frac.detach(),
                "hindsight/eligible_tokens": eligible_tokens.detach(),
            },
            mode,
            real_rows,
        )
        return total_loss

    def _compute_subbatched_loss(
        self,
        model,
        inputs: dict[str, Any],
        *,
        batch_rows: int,
        max_sub: int,
        opd_active: bool,
    ) -> torch.Tensor:
        """Exact row-wise gradient accumulation across ``batch_rows`` chunks of size ``<= max_sub``."""
        ga_div = self._ga_backward_divisor()
        beta = self._opd_beta() if opd_active else 0.0
        full_gate: torch.Tensor | None = None
        opd_denom: torch.Tensor | None = None
        real_rows = batch_rows
        total_tokens = torch.ones((), device=inputs["prompt_ids"].device, dtype=torch.float32)

        if opd_active:
            loss_mask = effective_loss_mask(inputs).float()
            real_row_mask = inputs.get(HINDSIGHT_REAL_ROW_KEY)
            if real_row_mask is None:
                real_row_mask = torch.ones(batch_rows, dtype=torch.bool, device=loss_mask.device)
            else:
                real_row_mask = real_row_mask.to(device=loss_mask.device, dtype=torch.bool)
            real_row_col = real_row_mask.to(loss_mask.dtype).unsqueeze(1)
            real_rows = int(real_row_mask.sum().item())
            row_gate = inputs[HINDSIGHT_GATE_KEY].to(device=loss_mask.device, dtype=loss_mask.dtype)
            if row_gate.dim() == 1:
                row_gate = row_gate.unsqueeze(1)
            full_gate = self._apply_zero_eligibility_masks(loss_mask * row_gate * real_row_col, inputs)
            round_denom = self._resolve_round_opd_denom(inputs, training=True)
            opd_denom = round_denom if round_denom is not None else (full_gate > 0).float().sum().clamp(min=1.0)
            divide_by_ga = round_denom is None
            total_tokens = ((loss_mask * real_row_col) > 0).float().sum().clamp(min=1.0)

        saved_spans = getattr(self, "_armed_row_spans", None)
        ranges = [(s, min(s + max_sub, batch_rows)) for s in range(0, batch_rows, max_sub)]
        detached_sum: torch.Tensor | None = None
        weighted_sum_acc = torch.zeros((), device=inputs["prompt_ids"].device, dtype=torch.float32)
        eligible_acc = torch.zeros((), device=inputs["prompt_ids"].device, dtype=torch.float32)
        use_no_sync = getattr(self.accelerator, "num_processes", 1) > 1
        use_lf_seam = bool(getattr(self, "_subbatch_uses_loss_forward_seam", False))

        try:
            for idx, (s, e) in enumerate(ranges):
                sub_inputs = self._slice_subbatch(inputs, s, e, batch_rows)
                sub_batch: dict[str, Any] = (
                    LossForwardSeam(sub_inputs, self._loss_forward_written_keys()) if use_lf_seam else sub_inputs
                )
                if saved_spans is not None:
                    self._armed_row_spans = saved_spans[s:e]
                is_early = idx < len(ranges) - 1
                # PyTorch DDP requires BOTH forward and backward inside no_sync() for early sub-batches.
                sync_ctx = self.accelerator.no_sync(model) if (is_early and use_no_sync) else contextlib.nullcontext()
                with sync_ctx:
                    if use_lf_seam:
                        self._loss_forward_seam = sub_batch  # type: ignore[assignment]
                    try:
                        if opd_active:
                            assert full_gate is not None
                            sub_loss, w_sum, elig = self._compute_one_opd_chunk(
                                model,
                                sub_batch,
                                gate=full_gate[s:e],
                                beta=beta,
                                opd_denom=opd_denom,
                                divide_by_ga=divide_by_ga,
                            )
                            weighted_sum_acc = weighted_sum_acc + w_sum.to(weighted_sum_acc.dtype)
                            eligible_acc = eligible_acc + elig.to(eligible_acc.dtype)
                        else:
                            sub_loss = super()._compute_loss(model, sub_batch)
                    finally:
                        if use_lf_seam:
                            self._loss_forward_seam = None
                    if use_lf_seam:
                        sub_batch.verify()  # type: ignore[attr-defined]

                    if is_early:
                        self.accelerator.backward(sub_loss / ga_div)

                if is_early:
                    sub_detached = sub_loss.detach()
                    detached_sum = sub_detached if detached_sum is None else (detached_sum + sub_detached)
                    del sub_loss
                else:
                    if opd_active:
                        opd_rep = (
                            (weighted_sum_acc / eligible_acc.clamp(min=1.0))
                            if float(eligible_acc.item()) > 0.0
                            else 0.0
                        )
                        self.store_batch_metrics(
                            {
                                "hindsight/opd_loss": opd_rep,
                                "hindsight/opd_beta": beta,
                                "hindsight/gated_token_frac": (eligible_acc / total_tokens).detach(),
                                "hindsight/eligible_tokens": eligible_acc.detach(),
                            },
                            "train",
                            real_rows,
                        )
                    return (detached_sum + sub_loss) if detached_sum is not None else sub_loss
        finally:
            if saved_spans is not None:
                self._armed_row_spans = saved_spans

        raise AssertionError("unreachable")

    def _opd_token_divergence(self, model, prefix, completion, term: CompletionTerm) -> torch.Tensor:
        """``[B, C]`` divergence of the student from the hindsight teacher."""
        completion_ids = completion[0]
        parts = term.per_token or term.logits
        if sum(part.size(0) for part in parts) != completion_ids.size(0) or any(
            part.size(1) != completion_ids.size(1) for part in parts
        ):
            raise RuntimeError(
                f"GH-OPD reads the student's completion rows off the GRPO loss forward, which handed back "
                f"{[tuple(part.shape[:2]) for part in parts]} for a {tuple(completion_ids.shape)} completion batch. "
                f"Keep the loss forward on _get_per_token_logps_and_entropies, or disable GH-OPD."
            )
        if term.per_token:
            return torch.cat(term.per_token)
        with self._safe_routing_replay_paused(), privileged_teacher_pass(model):
            teacher_logits = self._completion_logits(model, *prefix, *completion)
        rows = [part.size(0) for part in term.logits]
        return torch.cat(
            [
                token_divergence(self.sdpg_loss_fn, student, teacher, self.sdpg.sdpg_temperature)
                for student, teacher in zip(term.logits, teacher_logits.split(rows), strict=True)
            ]
        )

    def _opd_scores(
        self,
        teacher_hidden: torch.Tensor,
        head: HeadProjector,
        student: list[torch.Tensor],
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Chunked-head divergence at ``positions`` of the ``[B, C]`` completion window."""
        teacher = head.head_inputs(teacher_hidden.flatten(0, 1).index_select(0, positions), dropout=False)
        return projected_divergence(
            self.sdpg_loss_fn,
            head.project,
            student,
            head.project,
            teacher,
            self.sdpg.sdpg_temperature,
            vocab=head.width,
        )

    def _teacher_hidden_states(
        self, unwrapped_model, prefix_ids, prefix_mask, completion_ids, completion_mask, dense: bool
    ):
        """``[B, C, H]`` hidden states chunked by ``_scoring_batch_size()`` to bound teacher peak memory."""
        input_ids = torch.cat([prefix_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prefix_mask, completion_mask], dim=1)
        completion_width = completion_ids.size(1)
        chunk = max(1, int(self._scoring_batch_size()))
        chunks = []
        for start in range(0, input_ids.size(0), chunk):
            end = start + chunk
            ids_c = input_ids[start:end]
            mask_c = attention_mask[start:end]
            if not dense:
                chunks.append(self._backbone_hidden_state(unwrapped_model, ids_c, mask_c, completion_width))
            else:
                chunks.append(self._dense_completion_hidden_state(unwrapped_model, ids_c, mask_c, completion_width))
        return torch.cat(chunks, dim=0)

    def _completion_logits(self, model, prefix_ids, prefix_mask, completion_ids, completion_mask):
        """``[B, C, V]`` completion logits chunked by ``_scoring_batch_size()`` to bound teacher peak memory."""
        keep = completion_ids.size(1) + 1
        input_ids = torch.cat([prefix_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prefix_mask, completion_mask], dim=1)
        trim = {"logits_to_keep": keep} if "logits_to_keep" in self.model_kwarg_keys else {}
        chunk = max(1, int(self._scoring_batch_size()))
        chunks = []
        for start in range(0, input_ids.size(0), chunk):
            end = start + chunk
            logits = model(
                input_ids=input_ids[start:end],
                attention_mask=attention_mask[start:end],
                use_cache=False,
                **trim,
            ).logits
            chunks.append(logits[:, -keep:-1, :])
        return torch.cat(chunks, dim=0)
