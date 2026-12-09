import math
"""Environmental GRPO rollouts as training rows: one whole-trajectory render with the assistant spans located in
it, or under ``train_on_sampled_tokens`` one row per assistant turn over the engine's own ids."""

import logging
from collections.abc import Sequence
from functools import cached_property
from typing import NamedTuple

import torch

from halo.data.chat_render import resolve_template_conversation
from halo.environments.episodes.candidate_logprobs import CandidateLogprobs
from halo.environments.episodes.episode_keys import (
    CONTEXT_OVERFLOW_KEY,
    EPISODE_INVALID_KEY,
    EPISODE_INVALID_REASON_KEY,
)
from halo.environments.registry import build_environment
from halo.environments.rollout_config import VLLM_BACKEND
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.log import warn_once
from halo.models.introspection.context_window import (
    UNSET_MODEL_MAX_LENGTH,
    is_bounded_length,
    resolve_model_context_window,
)
from halo.trainers.grpo.environmental.trajectory_spans import TemplateSpanError, locate_assistant_spans

logger = logging.getLogger(__name__)

# Untrainable turns (``Message.untrainable``) that became no negative-only row, over all of them.
UNTRAINABLE_TURNS_ROWLESS_FRAC_KEY = "sampling/untrainable_turns_rowless_frac"
SAMPLED_IDS_MISSING_WARNING = "sampled_ids_missing"


# Engine MoE routing for one turn: decoded mask + the prompt-token count it is aligned on.
TurnRouting = tuple[torch.Tensor, int | None]


class TurnRow(NamedTuple):
    """One training row; ``negative_only`` tags an untrainable turn's row, kept in the loss only under a negative
    advantage so the turn takes the failure signal and is never rewarded."""

    prompt_ids: torch.Tensor
    completion_ids: torch.Tensor
    loss_mask: torch.Tensor
    sampling_logps: torch.Tensor | None
    turn_routing: TurnRouting | None
    negative_only: bool = False
    candidates: CandidateLogprobs | None = None


def single_trajectory_row(tokenized: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> list[TurnRow]:
    return [TurnRow(*tokenized, None, None)]


def rollout_template_kwargs(rollout_kwargs: dict, reasoning_effort: str | None) -> dict:
    """The run's template variables plus the episode's ``reasoning_effort``, so a trainer-side render reproduces the
    engine's effort line."""
    kwargs = dict(rollout_kwargs)
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    return kwargs


class TrajectoryTokenizeMixin:
    """A fatal row failure is recorded on the ``_batch_errors`` fence, never raised on one rank."""

    @cached_property
    def _rollout_env(self):
        """A throwaway instance, which the trainer's renders read the engine's context off (tool schema, carried
        reasoning)."""
        return build_environment(self._environment_spec, self._env_config_dict)

    def _context_limit(self) -> int:
        """The tokenizer's window where the training script pins it, else the model config's, which raises rather than
        fall back to a size that would disable the overflow check."""
        limit = self._tokenizer.model_max_length
        if is_bounded_length(limit) and limit < UNSET_MODEL_MAX_LENGTH:
            return int(limit)
        return resolve_model_context_window(self.model, self._tokenizer)

    def _warn_if_no_reasoning_captured(
        self, rollout_results: list[RolloutResult], *, price_on: bool, floor_on: bool
    ) -> None:
        """Warn once on a step whose assistant turns carry no reasoning while a knob reads it, the sign of a server
        without a reasoning parser; a step with no assistant turn is no evidence."""
        turns = [m for r in rollout_results if r.trajectory for m in r.trajectory.messages if m.role == "assistant"]
        if not turns or any(m.thinking for m in turns):
            return
        consumers = [
            name
            for name, on in (
                ("reasoning_price", price_on),
                ("reasoning_floor", floor_on),
                ("carry_reasoning", self._carry_reasoning),
            )
            if on
        ]
        warn_once(
            logger,
            self._warned_once,
            "no_reasoning_captured",
            "No assistant turn in this step carried reasoning, and the run reads it (%s): the rollout server is most "
            "likely running without a reasoning parser (or the model emits none). The reasoning floor then "
            "scores every episode it charges as maximal under-use, the reasoning price charges nothing, and a carried "
            "thought is never sent. Serve with the family's reasoning parser, or turn off what reads it.",
            " and ".join(consumers),
        )

    @cached_property
    def _carry_reasoning(self) -> bool:
        return self._rollout_env.carry_reasoning

    def _tokenize_step_rows(self, rollout_results: list[RolloutResult]) -> list[list[TurnRow]]:
        self._rows_over_cap = 0
        self._tokens_over_cap = 0
        self._step_untrainable_rows = 0
        self._step_error_masked_rows = 0
        self._step_overlap_rows = 0
        self._step_error_flags: list[list[bool]] = []
        per_trajectory: list[list[TurnRow]] = []
        for result in rollout_results:
            self._traj_error_flags: list[bool] = []
            if self.async_config.train_on_sampled_tokens:
                rows_i = self._tokenize_trajectory_turns(result)
            else:
                rows_i = single_trajectory_row(self._tokenize_trajectory(result))
            flags_i = self._traj_error_flags if len(self._traj_error_flags) == len(rows_i) else [False] * len(rows_i)
            per_trajectory.append(rows_i)
            self._step_error_flags.append(flags_i)
        untrainable_turns = sum(
            m.role == "assistant" and m.untrainable
            for r in rollout_results
            if r.trajectory
            for m in r.trajectory.messages
        )
        untrainable_rows = self._step_untrainable_rows
        error_masked_rows = self._step_error_masked_rows
        overlap_rows = self._step_overlap_rows
        all_rows = sum(len(rows) for rows in per_trajectory)
        self._world_metrics.fraction(
            UNTRAINABLE_TURNS_ROWLESS_FRAC_KEY, max(0, untrainable_turns - untrainable_rows), untrainable_turns
        )
        self._world_metrics.fraction("sampling/error_masked_rows_frac", error_masked_rows, all_rows)
        self._world_metrics.fraction("sampling/error_masked_untrainable_overlap_frac", overlap_rows, error_masked_rows)
        if self.async_config.max_train_row_tokens is not None:
            trainable_rows = sum(bool(row.loss_mask.any()) for rows in per_trajectory for row in rows)
            trainable_tokens = sum(int(row.loss_mask.sum().item()) for rows in per_trajectory for row in rows)
            self._world_metrics.fraction(
                "sampling/rows_over_cap_frac", self._rows_over_cap, self._rows_over_cap + trainable_rows
            )
            self._world_metrics.fraction(
                "sampling/rows_over_cap_tokens_frac", self._tokens_over_cap, self._tokens_over_cap + trainable_tokens
            )
            self._last_over_cap_local = (
                int(self._rows_over_cap),
                int(self._rows_over_cap + trainable_rows),
                int(self._tokens_over_cap),
                int(self._tokens_over_cap + trainable_tokens),
            )
        return per_trajectory

    def _tokenize_trajectory_turns(self, result: RolloutResult) -> list[TurnRow]:
        """Falls back to the re-tokenized row when ids are missing (drops the episode where the view rewrites earlier
        turns) and to one masked row when no turn yields a row. Per turn since a template may drop prior-turn CoT, and
        a spliced later turn would be scored under a context it never saw."""
        traj = result.trajectory
        if not traj or not any(m.role == "assistant" for m in traj.messages):
            return single_trajectory_row(self._tokenize_trajectory(result))
        messages = traj.messages
        strict_error_mask = bool(getattr(self.async_config, "mask_positive_error_turns", False))
        # One always-trained turn without captured ids falls the whole trajectory back rather than silently
        # dropping it (an empty capture is a zero-token turn, not a missing one), unless the view rewrites earlier
        # turns, where no whole-trajectory render is what the engine saw.
        if any(m.token_ids is None for m in messages if m.role == "assistant" and not m.untrainable):
            remedy = (
                "Run the vLLM server with --return-tokens-as-token-ids (docker-compose.vllm.yml passes it)."
                if self._rollout_backend == VLLM_BACKEND
                else "SGLang needs no server flag for this — the ids are requested per call, so a "
                "rollout that returned none usually means the engine errored or was killed mid-turn."
            )
            if self._rollout_env.rewrites_history_in_view or strict_error_mask:
                why = (
                    "mask_positive_error_turns is enabled, so falling back to a single whole-trajectory render "
                    "would drop per-turn negative_only masking and reward failed tool turns"
                    if strict_error_mask
                    else "the environment's view rewrites earlier turns, so no render of the whole trajectory matches what the engine saw"
                )
                self._invalidate_unrenderable_episode(
                    result,
                    f"a turn came back without sampled token ids, and {why}. {remedy}",
                )
                return single_trajectory_row(self._masked_trajectory_tensors())
            warn_once(
                logger,
                self._warned_once,
                SAMPLED_IDS_MISSING_WARNING,
                "train_on_sampled_tokens is on but a rollout returned no sampled token ids — falling back to "
                "re-tokenization for that trajectory. %s",
                remedy,
            )
            return single_trajectory_row(self._tokenize_trajectory(result))

        template_kwargs = self._template_kwargs(traj)
        rows: list[TurnRow] = []
        for idx, m in enumerate(messages):
            # A zero-token turn has nothing to train: its render would weight scaffolding the engine never emitted.
            if m.role != "assistant" or not m.token_ids:
                continue
            # Engine prompt ids first: a client re-render drifts on effort steering, tool schemas and channels.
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
                    return single_trajectory_row(self._masked_trajectory_tensors())
                if getattr(self, "_is_correction", False) and (
                    not m.token_logprobs or len(m.token_logprobs) != len(m.token_ids)
                ):
                    self._invalidate_unrenderable_episode(
                        result,
                        "mask_positive_error_turns with IS correction requires aligned token_logprobs on every trainable assistant turn.",
                    )
                    return single_trajectory_row(self._masked_trajectory_tensors())
            if m.prompt_token_ids:
                prompt_ids = list(m.prompt_token_ids)
            else:
                # A template that rejects this prefix fails on one rank only: the episode is dropped, never raised.
                try:
                    prompt_ids = self._render_messages_to_ids(
                        self._rollout_env.observation_view(messages[:idx]), True, template_kwargs
                    )
                except Exception as e:
                    if m.untrainable:  # its row only ever adds a penalty; losing it costs no other turn
                        continue
                    self._invalidate_unrenderable_episode(
                        result,
                        f"per-turn re-render of the prompt prefix failed ({type(e).__name__}: {e}); the engine "
                        f"returned no prompt_token_ids for this turn and the template rejects this prefix",
                    )
                    return single_trajectory_row(self._masked_trajectory_tensors())
            # Over the row cap this turn leaves the batch; the episode's other turns stay.
            if self._admit_row(
                "Per-turn training row",
                len(prompt_ids),
                "sampled completion",
                len(m.token_ids),
                "a template re-render drift",
            ):
                err_turn = (
                    bool(getattr(self.async_config, "mask_positive_error_turns", False))
                    and _assistant_turn_had_tool_failure(messages, idx)
                )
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
        return rows or single_trajectory_row(self._masked_trajectory_tensors())

    def _sampled_turn_row(self, message, prompt_ids: list[int], *, force_negative_only: bool = False) -> TurnRow:
        """All ids trained, with sampling log-probs where the engine returned one per id and routing under
        ``routing_replay='rollout'`` (a malformed payload recorded, so the raise stays rank-uniform)."""
        completion = list(message.token_ids)
        logprobs = message.token_logprobs
        turn_routing = None
        if self._rollout_routing_replay and message.routing_mask:
            try:
                turn_routing = (
                    self._routing_injector.decode_engine_mask(message.routing_mask),
                    message.routing_prompt_tokens,
                )
            except ValueError as e:
                self._batch_errors.record(f"routing_replay='rollout': malformed routed_experts payload: {e}")
        return TurnRow(
            prompt_ids=torch.tensor(prompt_ids, dtype=torch.long),
            completion_ids=torch.tensor(completion, dtype=torch.long),
            loss_mask=torch.ones(len(completion), dtype=torch.long),
            sampling_logps=(
                torch.tensor(logprobs, dtype=torch.float32) if logprobs and len(logprobs) == len(completion) else None
            ),
            turn_routing=turn_routing,
            negative_only=bool(message.untrainable or force_negative_only),
            candidates=message.candidates,
        )

    def _tokenize_trajectory(self, result: RolloutResult) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The mask is 0 on env-injected tokens and untrainable turns, whose re-render is not what the engine emitted
        (a cut turn comes back closed by template tokens)."""
        messages = result.trajectory.messages if result.trajectory else []
        first_assistant_idx = next((i for i, m in enumerate(messages) if m.role == "assistant"), None)
        if first_assistant_idx is None:
            return self._masked_trajectory_tensors()
        template_kwargs = self._template_kwargs(result.trajectory)

        def _render(msgs: Sequence, add_generation_prompt: bool, include_thinking: bool) -> list[int]:
            return self._render_messages_to_ids(msgs, add_generation_prompt, template_kwargs, include_thinking)

        try:
            spans = locate_assistant_spans(_render, messages, first_assistant_idx)
            turn_spans = list(zip((m for m in messages if m.role == "assistant"), spans.turn_spans, strict=True))
        except (TemplateSpanError, ValueError) as e:
            # Never raised per rank, and not fatal: independently rendered per-turn prefixes would splice in tokens the
            # serving template never emits, so the episode is dropped rather than trained on a guessed render.
            self._invalidate_unrenderable_episode(
                result,
                f"cannot locate the trained turn spans of {self._tokenizer.name_or_path} inside its own "
                f"chat-template render ({e}); serve with --return-tokens-as-token-ids and "
                f"train_on_sampled_tokens: true to train the engine's sampled ids directly",
            )
            return self._masked_trajectory_tensors()

        prompt_token_ids = spans.full_ids[: spans.prompt_len]
        completion_ids = spans.full_ids[spans.prompt_len :]
        if result.trajectory.info.get(CONTEXT_OVERFLOW_KEY) and len(spans.full_ids) > self._context_limit():
            # Its render ends on the tool result the window refused, a length no engine served, so no config is wrong.
            self._invalidate_unrenderable_episode(
                result, f"it outgrew the served window, and its {len(spans.full_ids)}-token render cannot train whole"
            )
            return self._masked_trajectory_tensors()
        loss_mask = [0] * len(completion_ids)
        for turn, (start, end) in turn_spans:
            if not turn.untrainable:
                loss_mask[start - spans.prompt_len : end - spans.prompt_len] = [1] * (end - start)
        admitted = self._admit_row(
            "Trajectory", len(prompt_token_ids), "completion", len(completion_ids), "the prompt length"
        )
        # Nothing trainable left (an empty completion, or every assistant turn excluded): the one-token masked
        # row keeps the rank-uniform row count without padding the round's batch to this trajectory's width.
        if not admitted or not any(loss_mask):
            return self._masked_trajectory_tensors()
        return (
            torch.tensor(prompt_token_ids, dtype=torch.long),
            torch.tensor(completion_ids, dtype=torch.long),
            torch.tensor(loss_mask, dtype=torch.long),
        )

    def _template_kwargs(self, trajectory) -> dict:
        return rollout_template_kwargs(self.async_config.rollout_chat_template_kwargs, trajectory.reasoning_effort)

    def _render_messages_to_ids(
        self,
        msgs: Sequence,
        add_generation_prompt: bool,
        template_kwargs: dict,
        include_thinking: bool = True,
    ) -> list[int]:
        """``include_thinking=False`` emits no reasoning, the probe for a template that hides prior-turn CoT. A stored
        call's wire-form arguments reach a template that renders the mapping parsed, as the engine hands them over."""
        conversation = [m.to_dict(include_thinking=include_thinking) for m in msgs]
        text = self.processing_class.apply_chat_template(
            resolve_template_conversation(
                self.processing_class, conversation, with_tools=self._tools_schema is not None
            ),
            tools=self._tools_schema,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **template_kwargs,
        )
        # _tokenizer, not processing_class: a VLM processor's __call__ takes images positionally.
        return self._tokenizer(text, add_special_tokens=False)["input_ids"]

    @cached_property
    def _tools_schema(self) -> list[dict] | None:
        """The OpenAI tool schema the rollout passes the engine, rendered into the trainer's prompts too."""
        if self._rollout_env.TOOLS_ARRIVE_ON_RESET:
            raise RuntimeError("Dynamic tool schema has not been discovered at rollout startup")
        return self._rollout_env.get_tools_schema()

    def _admit_row(self, row: str, prompt_len: int, completion_label: str, completion_len: int, suspect: str) -> bool:
        """Counts a row ``max_train_row_tokens`` leaves out. A row past the context window is first recorded on the
        fence, never truncated: the overflow is a config error."""
        limit = self._context_limit()
        row_len = prompt_len + completion_len
        if row_len > limit:
            self._batch_errors.record(
                f"{row} of {prompt_len + completion_len} tokens (prompt {prompt_len} + {completion_label} "
                f"{completion_len}) exceeds the model context window {limit}. Rollouts are context-bounded by the "
                f"rollout engine, so this points to a mismatch between the served context length (vLLM "
                f"max_model_len / SGLang context-length), the trainer context, or {suspect} — trajectories are "
                f"trained in full, never truncated."
            )
        cap = self.async_config.max_train_row_tokens
        if cap is not None and row_len > cap:
            self._rows_over_cap += 1
            self._tokens_over_cap = getattr(self, "_tokens_over_cap", 0) + completion_len
            return False
        return True

    def _invalidate_unrenderable_episode(self, result: RolloutResult, reason: str) -> None:
        """It leaves the group baseline instead of failing the run; a systematic cause still surfaces through the
        all-invalid step halt."""
        logger.warning("Dropping an episode the chat template cannot re-render for training: %s", reason)
        if result.trajectory is not None:
            result.trajectory.info[EPISODE_INVALID_KEY] = True
            result.trajectory.info[EPISODE_INVALID_REASON_KEY] = reason

    def _masked_trajectory_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One attended prompt token, zero loss weight, for a trajectory with nothing to train, which a weighted row
        would reinforce at its advantage."""
        completion_token = self.eos_token_id if self.eos_token_id is not None else self.pad_token_id
        return (
            torch.tensor([self.pad_token_id], dtype=torch.long),
            torch.tensor([completion_token], dtype=torch.long),
            torch.tensor([0], dtype=torch.long),
        )


def _assistant_turn_had_tool_failure(messages: Sequence, asst_idx: int) -> bool:
    """True iff any executed tool observation matched to this assistant turn carries tool_failed=True.
    Joins by tool_call_id when the assistant turn recorded tool_calls; falls back to positional scan otherwise."""
    asst_msg = messages[asst_idx]
    call_ids: set[str] = set()
    for tc in getattr(asst_msg, "tool_calls", None) or ():
        if isinstance(tc, dict) and tc.get("id"):
            call_ids.add(str(tc["id"]))
        elif hasattr(tc, "id") and getattr(tc, "id"):
            call_ids.add(str(getattr(tc, "id")))
    for nxt in messages[asst_idx + 1 :]:
        if nxt.role == "assistant":
            break
        if nxt.role != "tool":
            continue
        if call_ids:
            tid = getattr(nxt, "tool_call_id", None)
            if tid is not None and str(tid) not in call_ids:
                continue
        if bool(getattr(nxt, "tool_failed", False)):
            return True
    return False
