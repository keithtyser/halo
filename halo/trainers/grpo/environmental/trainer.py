import os
"""Async environmental GRPO trainer: multi-turn rollouts from Ray actors over vLLM or SGLang, weights synced
back over NCCL. No CP (``logits_to_keep`` and global log-prob sums)."""

from typing import Any

import torch
from trl import GRPOTrainer
from trl.extras.profiling import profiling_context

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.diagnostics.phase_timers import Phase
from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.messages import task_prompt
from halo.environments.episodes.reasoning_effort import resolve_reasoning_effort, stable_reasoning_effort
from halo.environments.rollout_config import RANDOM_REASONING_EFFORT, resolve_rollout_stop_token_ids
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.introspection.context_window import is_bounded_length
from halo.models.introspection.unwrapping import unwrap_framework_wrappers
from halo.models.loopnull import LoopNullConfig, initialize_loopnull_on_peft_model, verify_loopnull_post_setup
from halo.trainers.construction.training_args_overrides import keep_all_dataset_columns
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.full_logits_memory import LogitsWidth
from halo.trainers.grpo.environmental.async_rollouts import AsyncRolloutMixin
from halo.trainers.grpo.environmental.environmental_rules import (
    reject_answerless_datasets,
    reject_inert_reasoning_terms,
    reject_negative_reward_terms_under_maxrl,
    reject_off_policy_mask_threshold,
    reject_open_ended_tool_turns,
    reject_straddling_eval_groups,
    reject_straddling_train_groups,
    reject_unread_grpo_knobs,
    reject_unresolved_forced_closes,
    reject_unsupported_score_centering,
    reject_unverified_carried_reasoning,
    reject_vespo_loss,
    reject_whole_trajectory_render_of_rewritten_view,
)
from halo.trainers.grpo.environmental.loss.centered_scoring import ScoreCenteringMixin
from halo.trainers.grpo.environmental.loss.importance_sampling import ImportanceSamplingMixin
from halo.trainers.grpo.environmental.loss.loss_forward_weights import LossForwardImportanceMixin
from halo.trainers.grpo.environmental.packed_rounds import PackedMicrobatchMixin
from halo.trainers.grpo.environmental.reasoning import ReasoningBudgetMixin, reasoning_token_counts
from halo.trainers.grpo.environmental.rollout_metrics import RolloutMetricsMixin
from halo.trainers.grpo.environmental.routing_replay import RoutingReplayMixin
from halo.trainers.grpo.environmental.row_order import LengthOrderedRowsMixin
from halo.trainers.grpo.environmental.step_batch import BatchBuildFence, StepBatchMixin
from halo.trainers.grpo.environmental.tool_call_watch import ToolCallParserWatch, build_tool_call_watch
from halo.trainers.grpo.environmental.trajectory_tokenize import TrajectoryTokenizeMixin
from halo.trainers.grpo.grpo_rules import (
    reject_conflicting_maxrl,
    reject_inert_std_floor,
    reject_unbalanceable_token_mass,
)
from halo.trainers.grpo.logprob_scoring import ChunkedGRPOLogprobsMixin, ProtectedTokenEntropyMixin
from halo.trainers.grpo.on_policy import GenerationRoundMixin, OnPolicyGRPOInitMixin
from halo.trainers.grpo.phase_timing import PhaseTimedMixin
from halo.trainers.grpo.rollout.completions_logging import DecoupledCompletionsLogMixin, unbounded_completion_logs
from halo.trainers.grpo.row_span_stash import RowSpanStashMixin
from halo.trainers.metrics.world_metrics import WorldMetrics


def _resolve_environment_spec(environment_config, environment_cls, environment_kwargs) -> tuple[Any, dict]:
    if environment_config is not None:
        return environment_config.environment_type, environment_config.to_env_config()
    if environment_cls is not None:
        if not (isinstance(environment_cls, type) and issubclass(environment_cls, EnvironmentBase)):
            raise TypeError(
                f"environment_cls must be a subclass of EnvironmentBase, got {environment_cls}. "
                "Ensure your environment class inherits from halo.environments.environment_base.EnvironmentBase."
            )
        return (environment_cls, environment_kwargs or {}), {}
    raise ValueError(
        "Either environment_config (EnvironmentConfig from YAML) or "
        "environment_cls (custom EnvironmentBase subclass) is required."
    )


def placeholder_reward_func(prompts, _completions, **_kwargs) -> list[float]:
    """``GRPOTrainer``'s required reward function; the environment's rewards go straight into the batch."""
    return [0.0] * len(prompts)


class DistributedAsyncEnvironmentalGRPOTrainer(
    OnPolicyGRPOInitMixin,
    StepBatchMixin,
    PackedMicrobatchMixin,
    LengthOrderedRowsMixin,
    ImportanceSamplingMixin,
    ReasoningBudgetMixin,
    RoutingReplayMixin,
    AsyncRolloutMixin,
    RolloutMetricsMixin,
    TrajectoryTokenizeMixin,
    GenerationRoundMixin,
    LossForwardImportanceMixin,
    ScoreCenteringMixin,
    PhaseTimedMixin,
    ProtectedTokenEntropyMixin,
    ChunkedGRPOLogprobsMixin,
    RowSpanStashMixin,
    DecoupledCompletionsLogMixin,
    DistributedTrainerMixin,
    GRPOTrainer,
):
    """Its environment is given as ``environment_config`` or ``environment_cls`` + ``environment_kwargs``."""

    # The batches are built text-only: the build assembles a fixed set of text tensors.
    _SCORED_BATCHES_CARRY_IMAGES = False

    PP_REFUSAL = (
        "inherits online GRPO's cross-stage engine weight-sync and rollout-phase forward blockers, and "
        "adds Ray-driven multi-turn async rollouts whose generation lengths vary per turn — the "
        "pipeline freezes its boundary activation shape on the first step"
    )
    # Declared so a trainer built without __init__ still reads a value on the tokenize and arm paths.
    _split_train_group = False
    _rollout_backend: str | None = None
    _rollout_routing_replay = False
    _replay_row_spans = False
    _tool_call_watch: ToolCallParserWatch | None = None

    def __init__(self, *args, **kwargs):
        self.async_config = kwargs.pop("async_config", None) or AsyncRolloutConfig()
        self.loopnull_config: LoopNullConfig | None = kwargs.pop("loopnull_config", None)
        self._use_chunked_grpo_logprobs = self.async_config.use_chunked_grpo_logprobs
        self._log_phase_times = self.async_config.log_phase_times
        _, kwargs = self._begin_on_policy_init(args, kwargs)
        self._environment_spec, self._env_config_dict = _resolve_environment_spec(
            kwargs.pop("environment_config", None),
            kwargs.pop("environment_cls", None),
            kwargs.pop("environment_kwargs", None),
        )
        # Read off the env instance, not the config dict: the class owns its defaults and validation.
        self._group_random_effort = self._rollout_env.reasoning_effort == RANDOM_REASONING_EFFORT
        reject_unverified_carried_reasoning(self._rollout_env, self.async_config.rollout_backend)
        if not self.async_config.rollout_thinking:
            self._rollout_env.reject_settings_without_thinking()
        reject_whole_trajectory_render_of_rewritten_view(self._rollout_env, self.async_config.train_on_sampled_tokens)
        kwargs.setdefault("reward_funcs", placeholder_reward_func)
        with self._supplying_kl_reference():
            super().__init__(*args, **kwargs)

        # TRL exposes no self.{pad,eos}_token_id, and a VLM processing_class nests the real tokenizer;
        # TRL's __init__ has already set a missing pad token to eos on it.
        self._tokenizer = resolve_tokenizer(self.processing_class)
        self.pad_token_id = self._tokenizer.pad_token_id
        self.eos_token_id = self._tokenizer.eos_token_id
        self._batch_errors = BatchBuildFence()
        # Fail at construction, not mid-training: the tokenize-time overflow check needs a real limit.
        self._context_limit()
        local = self.args.per_device_train_batch_size * self.args.steps_per_generation
        self._split_train_group = (
            local % self.num_generations != 0
            and self.accelerator.num_processes == self.parallelism_config.data_parallel_size == 2
            and not self._dataset_presharded
            and local * 2 == self.num_generations
            and self.num_iterations == 1
            and self.args.gradient_accumulation_steps == self.args.steps_per_generation
            and not self._group_random_effort
            and not self._reasoning_price_on and self.async_config.reasoning_floor == 0
            and not getattr(self, "_opd_active", False)
            and self._environment_spec == "ml_scientist"
        )
        if not self._split_train_group:
            reject_straddling_train_groups(
                self.args.per_device_train_batch_size, self.args.steps_per_generation, self.num_generations
            )
        elif self.async_config.prefetch_active() and self.async_config.prefetch_depth != 1:
            raise ValueError("Split-group prefetch requires depth 1")
        reject_straddling_eval_groups(self.args, self.async_config, self.num_generations_eval)
        # The rollout context IS the row minus ``prompt``: pruning would drop ``answer`` and the context fields.
        keep_all_dataset_columns(
            self.args,
            "Environmental GRPO requires remove_unused_columns=False (the rollout context is the row's "
            "non-prompt columns, which pruning would strip); forcing it off. Set it explicitly in your GRPOConfig.",
        )
        reject_answerless_datasets(self._rollout_env, self.train_dataset, self.eval_dataset)
        reject_inert_reasoning_terms(self.async_config, self._rollout_env, self._level_reasoning_terms)
        self._configure_rollout_state()
        self._configure_importance_sampling()
        reject_unread_grpo_knobs(self.args)
        self._init_async_state()
        self._loopnull_init_summary = None
        if self.loopnull_config is not None and self.loopnull_config.loopnull_enabled:
            self._loopnull_init_summary = initialize_loopnull_on_peft_model(self.model, self.loopnull_config)
        self._finish_on_policy_init()
        if (
            self.loopnull_config is not None
            and self.loopnull_config.loopnull_enabled
            and self.loopnull_config.loopnull_sft_init_path
        ):
            verify_loopnull_post_setup(self.model, self._loopnull_init_summary)
        self._configure_phase_timers()
        self._configure_row_span_stash()
        self._install_adapter_sync()
        # After _configure_distributed_modes (needs the EP layers); eager, so an unsupported setup fails now.
        self._routing_injector = self._build_routing_replay_injector(self.async_config.routing_replay)
        # After the model is placed: the deal reads its attention implementation.
        self._resolve_length_ordered_rows()
        self._configure_packed_microbatches()
        self._configure_score_centering()
        self._configure_loss_forward_weights()
        from halo.callbacks.stage2_guardrails import MLRCanonicalCommitCallback, Stage2RuntimeGuardrailCallback
        if getattr(self, "_save_completions", False):
            self.add_callback(MLRCanonicalCommitCallback(self))
        if os.environ.get("HALO_STAGE2_GUARDRAILS", "0") == "1":
            self.add_callback(Stage2RuntimeGuardrailCallback(self))

    @classmethod
    def declared_row_length(cls, training_config, *sources) -> int | None:
        """``max_train_row_tokens``: a row over it leaves the batch. The turn and episode budgets bound only what the
        model samples, and the tool and observation tokens of a multi-turn row ride beside it."""
        return next(
            (
                int(cap)
                for source in sources
                if is_bounded_length(cap := getattr(source, "max_train_row_tokens", None))
            ),
            None,
        )

    def _configure_rollout_state(self) -> None:
        cfg = self.async_config
        if cfg.use_maxrl or cfg.use_tailrl:
            # First, since a floor beside MaxRL/TailRL would also trip the inert-floor check, with a less direct message.
            reject_conflicting_maxrl(self.args.scale_rewards, cfg.scale_rewards_std_floor)
            reject_negative_reward_terms_under_maxrl(cfg, price_on=self._reasoning_price_on)
        if cfg.mask_positive_error_turns and not cfg.train_on_sampled_tokens:
            raise ValueError("mask_positive_error_turns requires train_on_sampled_tokens: true (one row per assistant turn).")
        self._rollout_backend = cfg.rollout_backend
        self._rollout_weight_precision = cfg.rollout_weight_precision
        self._rollout_adapter_sync = cfg.rollout_adapter_sync
        self._rollout_stop_token_ids = resolve_rollout_stop_token_ids(self._tokenizer, cfg.rollout_stop_tokens)
        reject_open_ended_tool_turns(
            self._rollout_env, unwrap_framework_wrappers(self.model), self._tokenizer, self._rollout_stop_token_ids
        )
        self._reasoning_end_ids = self._resolve_reasoning_end_ids()
        self._forced_close_ids = self._resolve_forced_close_ids(self._reasoning_end_ids)
        reject_unresolved_forced_closes(
            self._any_episode_capped, self._reasoning_end_ids, cfg.rollout_backend, cfg.rollout_reasoning_end_token
        )
        self._rows_over_cap = 0
        self._logs = unbounded_completion_logs()
        self._world_metrics = WorldMetrics()
        reject_inert_std_floor(self.args.scale_rewards, cfg.scale_rewards_std_floor)
        reject_unsupported_score_centering(cfg)
        # Ahead of the balance gate, which refuses both beside it: here each is refused on its own.
        reject_off_policy_mask_threshold(self.args)
        reject_vespo_loss(self.args)
        if cfg.balance_token_mass:
            reject_unbalanceable_token_mass(self.args)
        self._arm_update_breaker()
        self._warned_once: set[str] = set()
        self._isr_mask_config = cfg.build_isr_mask_config()
        self._tool_call_watch = build_tool_call_watch(
            self._rollout_env, self._tokenizer, cfg.rollout_chat_template_kwargs or {}, cfg.tool_parser_watch_rounds
        )

    def train(self, *args, **kwargs):
        resume_arg = kwargs.get("resume_from_checkpoint") if "resume_from_checkpoint" in kwargs else (args[0] if args else None)
        if resume_arg is True:
            from transformers.trainer_utils import get_last_checkpoint
            out_dir = getattr(getattr(self, "args", None), "output_dir", None)
            self._resolved_resume_checkpoint = get_last_checkpoint(out_dir) if out_dir else None
        elif isinstance(resume_arg, (str, os.PathLike)) and str(resume_arg):
            self._resolved_resume_checkpoint = str(resume_arg)
        else:
            self._resolved_resume_checkpoint = None
        try:
            self._init_async_components()
            if getattr(self, "_rollout_manager", None) is not None and getattr(self, "_adapter_sync", None) is not None:
                self._rollout_manager._adapter_digests = self._adapter_sync.adapter_digests
            return super().train(*args, **kwargs)
        finally:
            self._cleanup_async_components()

    def training_step(self, model, inputs, num_items_in_batch=None):
        # Gated on the attempt stamp, not the synced one: the cadence gate declines most steps, and
        # re-entering the path on every microbatch of a declined step costs a collective and a barrier.
        if (
            not self.async_config.time_share_rollout_engines
            and self.state.global_step > 0
            and self.state.global_step != self._last_sync_attempt_step
        ):
            self._last_sync_attempt_step = self.state.global_step
            self._sync_weights_to_engine_fenced()
        if self._routing_injector is None:
            return super().training_step(model, inputs, num_items_in_batch)
        try:
            return super().training_step(model, inputs, num_items_in_batch)
        finally:
            # Disarm only after backward (the reentrant-GC recompute reads the armed mask during it).
            self._routing_injector.disarm()

    def _generate_and_score_completions(
        self, inputs: list[dict[str, torch.Tensor | Any]]
    ) -> dict[str, torch.Tensor | Any]:
        """The TP/ETP leader's batch on every group rank: ranks sample apart, and compute_loss expects
        DTensor-consistent inputs."""
        return self._with_row_spans(self._broadcast_tensors_from_tp_leader(self._collect_and_score_rollouts(inputs)))

    def _collect_and_score_rollouts(
        self, inputs: list[dict[str, torch.Tensor | Any]]
    ) -> dict[str, torch.Tensor | Any]:
        device = self.accelerator.device
        mode = "eval" if not self.model.training else "train"
        # Rows past the split's own are never rolled out: they enter the batch as inert padding.
        episodes = self.eval_split_rows(len(inputs))
        # One rollout per row: TRL's RepeatSampler already expanded each prompt num_generations times.
        expanded_prompts, expanded_contexts = self._extract_prompts_and_contexts(inputs[:episodes])
        next_round = None
        if getattr(self, "_split_train_group", False) and mode == "train" and self._prefetch_enabled:
            if not hasattr(self, "_split_order"):
                self._split_order = list(dict.fromkeys(self._get_train_sampler(self.train_dataset)))
            i = self.state.global_step
            if self.args.max_steps > len(self._split_order) or not 0 <= i < len(self._split_order):
                self._batch_errors.record("Split-group lookahead requires a single sampler epoch")
            else:
                def planned(step):
                    row = self.train_dataset[self._split_order[step]]
                    return self._extract_prompts_and_contexts([row] * episodes)
                current = (expanded_prompts, expanded_contexts)
                if current != planned(i) or (self._prefetch_pending and self._prefetch_pending[0] != current):
                    self._batch_errors.record("Sampler or prefetched task does not match this step")
                if i + 1 < self.args.max_steps:
                    next_round = planned(i + 1)
        # Before the rollout: an unusable prompt would cost a full round and fail first inside a Ray actor.
        self._batch_errors.reject()

        # A TP/ETP follower takes the leader's rollouts below, so it neither collects nor prefetches, but joins every
        # fence the leader joins.
        collects = not self._is_tp_follower()
        prefetches = collects and self._prefetch_enabled and mode == "train"

        with profiling_context(self, "rollout_acquire"), self._phase_timers.span(Phase.ROLLOUT, "host"):
            rollout_results = None
            if prefetches:
                had_pending = bool(self._prefetch_pending)
                rollout_results = self._acquire_prefetched_round()
                if self._split_train_group and had_pending and rollout_results is None:
                    self._batch_errors.record("Failed prefetched group; cannot mix behavior policies")

            # A wedged prefetch is fenced before the synchronous fallback: peers that hit are already
            # waiting here, and a full fallback round can outlast DIST_NCCL_TIMEOUT_MINUTES.
            self._batch_errors.reject()
            if self.async_config.time_share_rollout_engines and rollout_results is None:
                from halo.models.introspection.unwrapping import unwrap_framework_wrappers as _unwrap_fw
                from halo.trainers.grpo.rollout.time_share import (
                    offload_trainer_to_cpu,
                    reload_trainer_to_cuda,
                    sleep_vllm_servers,
                    wake_vllm_servers,
                )
                ts_urls = self.async_config.get_server_urls()
                staged_adapter = None
                needs_sync = (
                    self._adapter_sync is not None
                    and (
                        self._last_pushed_step != self.state.global_step
                        or self._adapter_sync.versions.current is None
                    )
                )
                if needs_sync:
                    staged_adapter = self._adapter_sync.stage_adapter(_unwrap_fw(self.model))
                offload_state = offload_trainer_to_cpu(self.model, getattr(self, "optimizer", None), device)
                vllm_woken = False
                try:
                    wake_vllm_servers(ts_urls, timeout=self.async_config.rollout_connection_timeout)
                    vllm_woken = True
                    if staged_adapter is not None:
                        self._adapter_sync.publish_staged(staged_adapter)
                        self._last_sync_attempt_step = self.state.global_step
                        self._last_pushed_step = self.state.global_step
                    if collects:
                        rollout_results = self._loop.run_until_complete(
                            self._rollout_manager.collect_rollouts(expanded_prompts, expanded_contexts)
                        )
                finally:
                    if vllm_woken:
                        sleep_vllm_servers(
                            ts_urls,
                            level=self.async_config.time_share_sleep_level,
                            timeout=self.async_config.rollout_connection_timeout,
                        )
                    reload_trainer_to_cuda(self.model, getattr(self, "optimizer", None), offload_state)
            elif collects and rollout_results is None:
                rollout_results = self._loop.run_until_complete(
                    self._rollout_manager.collect_rollouts(expanded_prompts, expanded_contexts)
                )

        # Popped prefetch_depth steps later, that many steps stale (the IS ratio corrects it); a cold round
        # rolls out twice.
        if prefetches:
            if not self._split_train_group:
                self._submit_for_prefetch(expanded_prompts, expanded_contexts)
            elif next_round is not None:
                self._submit_for_prefetch(*next_round)
                self._batch_errors.reject()

        # Every TP/ETP group rank tokenizes the leader's rollouts (a follower passes ``None``), or the in-forward
        # collectives deadlock.
        rollout_results = self._broadcast_object_from_tp_leader(rollout_results)
        if getattr(self, "_split_train_group", False) and mode == "train" and self._prefetch_enabled:
            for slot, result in enumerate(rollout_results):
                if result.trajectory is not None:
                    result.trajectory.info.update(
                        study_step=self.state.global_step, data_row=self._split_order[self.state.global_step],
                        sibling_slot=self.accelerator.process_index * episodes + slot,
                    )
        if self._tool_call_watch is not None and self._tool_call_watch.armed:
            self._tool_call_watch.observe(rollout_results)
        # Counted once: the reasoning terms price these and the rollout metrics slice them.
        reasoning_tokens = [reasoning_token_counts(self._tokenizer, r.trajectory) for r in rollout_results]

        with profiling_context(self, "build_training_tensors"), self._phase_timers.span(Phase.BUILD, "host"):
            result = self._build_training_tensors(
                rollout_results, device, mode, len(inputs) - episodes, reasoning_tokens
            )
        self._log_rollout_metrics(rollout_results, mode, reasoning_tokens)
        return result

    def _extract_prompts_and_contexts(self, inputs: list[dict]) -> tuple[list[str], list[dict | None]]:
        """The task text for the environment, which builds the messages, and the other columns as rollout context; an
        unusable prompt is recorded for the caller's fence."""
        prompts = []
        contexts = []
        for inp in inputs:
            try:
                prompt_text = task_prompt(inp["prompt"])
            except ValueError as exc:
                self._batch_errors.record(f"Environmental GRPO row: {exc}")
                prompt_text = ""
            prompts.append(prompt_text)
            ctx = {k: v for k, v in inp.items() if k != "prompt"}
            contexts.append(ctx if ctx else None)
        if self._group_random_effort:
            self._stamp_group_efforts(prompts, contexts)
        return prompts, contexts

    def _stamp_group_efforts(self, prompts: list[str], contexts: list[dict | None]) -> None:
        """One draw per generation group, since a per-episode draw would enter the advantage, which compares siblings
        under one conditioning. Evaluation draws a group's level from its problem."""
        group = (self.num_generations if self.model.training else self.num_generations_eval) or 1
        if len(contexts) % group != 0:
            self._batch_errors.record(
                f"rollout context count ({len(contexts)}) is not a multiple of the group size "
                f"({group}); group-level reasoning-effort draws require whole groups per rank. "
                f"In eval this means the eval round (eval_rollout_batch_size, else the eval batch) "
                f"does not divide by num_generations_eval."
            )
            return
        for start in range(0, len(contexts), group):
            level = (
                resolve_reasoning_effort(RANDOM_REASONING_EFFORT)
                if self.model.training
                else stable_reasoning_effort(prompts[start])
            )
            for i in range(start, start + group):
                ctx = contexts[i] or {}
                ctx["reasoning_effort"] = level
                contexts[i] = ctx

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """The routing mask stays armed through the backward, whose reentrant-GC recompute reads it;
        :meth:`training_step` disarms. A no-op slot of a packed window returns before arming, as the mask it would arm
        has no forward to consume it."""
        if self._is_noop_slot(model, inputs):
            return self._noop_loss()
        if self._routing_injector is not None and model.training and isinstance(inputs, dict):
            self._arm_loss_forward_replay(inputs)
        track_kl = bool(model.training and hasattr(self, "_metrics") and isinstance(self._metrics.get("train"), dict))
        kl_before = len(self._metrics["train"].get("kl", ())) if track_kl else 0
        has_active = True
        if track_kl and isinstance(inputs, dict):
            cmask = inputs.get("completion_mask")
            if isinstance(cmask, torch.Tensor):
                has_active = bool(cmask.any().item())
        out = super().compute_loss(
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
        )
        if track_kl:
            kl_list = self._metrics["train"].get("kl", ())
            if len(kl_list) > kl_before:
                statuses = getattr(self, "_stage2_kl_statuses", None)
                if statuses is None:
                    statuses = []
                    self._stage2_kl_statuses = statuses
                import math as _math
                for v in kl_list[kl_before:]:
                    if not has_active:
                        statuses.append(("empty", v))
                    elif v is None or not _math.isfinite(float(v)):
                        statuses.append(("nonfinite", v))
                    else:
                        statuses.append(("finite", float(v)))
        return out

    def _snapshot_stage2_raw_kl(self) -> dict[str, Any]:
        """Inspect raw per-microbatch KL values BEFORE TRL's nanmean strips NaNs and clears _metrics['train']."""
        import math as _math
        raw_vals = list(self._metrics.get("train", {}).get("kl", ())) if hasattr(self, "_metrics") else []
        statuses = list(getattr(self, "_stage2_kl_statuses", []) or [])
        self._stage2_kl_statuses = []
        if len(raw_vals) > len(statuses):
            for v in raw_vals[len(statuses):]:
                if v is None or not _math.isfinite(float(v)):
                    statuses.append(("nonfinite", v))
                else:
                    statuses.append(("finite", float(v)))
        n_nonfinite = sum(1 for tag, _ in statuses if tag == "nonfinite")
        n_finite = sum(1 for tag, _ in statuses if tag == "finite")
        n_empty = sum(1 for tag, _ in statuses if tag == "empty")
        n_contributing = n_nonfinite + n_finite
        if n_nonfinite > 0:
            status = "nonfinite"
        elif n_contributing > 0:
            status = "finite"
        elif n_empty > 0:
            status = "empty_contribution"
        else:
            status = "absent"
        return {
            "status": status,
            "nonfinite": n_nonfinite > 0,
            "n_nonfinite": n_nonfinite,
            "n_finite": n_finite,
            "n_empty": n_empty,
            "n_contributing": n_contributing,
        }

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        mode = "eval" if not self.model.training else "train"
        if mode == "train":
            self._stage2_last_raw_kl = self._snapshot_stage2_raw_kl()
        # World reductions, gated on the config and the mode alone.
        if self._routing_injector is not None and mode == "train":
            flip = self._routing_injector.drain_flip_rate()
            if flip is not None:
                logs["routing/replay_flip_rate"] = flip
        logs.update(self.cumulative_rollout_metrics())
        if self._prefetch_enabled:
            logs.update(self.prefetch_metrics())
        super().log(logs, start_time)

    def _loss_logits_width(self) -> LogitsWidth:
        """A per-turn row completes within one turn's cap, a whole-trajectory row runs to the row cap; one logit past
        the completion is kept for the shift. Per turn this is no bound, as a trajectory that lost its ids falls back
        to one whole row."""
        cfg = self.async_config
        if cfg.train_on_sampled_tokens:
            return LogitsWidth(cfg.rollout_max_tokens + 1, "rollout_max_tokens")
        if cfg.max_train_row_tokens is not None:
            return LogitsWidth(cfg.max_train_row_tokens + 1, "max_train_row_tokens")
        context = self._context_limit()
        return LogitsWidth(context + 1, f"max_train_row_tokens (unset: the {context}-token context window)")

    def _eval_loader_batch_size(self) -> int:
        """``eval_rollout_batch_size`` sizes an eval round, one synchronous rollout as slow as its slowest
        episode; the loss forward still chunks by ``per_device_eval_batch_size``."""
        return self.async_config.eval_rollout_batch_size or super()._eval_loader_batch_size()
