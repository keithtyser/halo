#!/usr/bin/env python
"""Environmental GRPO + Group Hindsight On-Policy Self-Distillation (GH-OPD).

Clean entrypoint cloning ``scripts/training/grpo/environmental.py``'s YAML/CLI contract while adding
``SDPGArguments`` and ``GroupHindsightConfig`` and instantiating :class:`GroupHindsightEnvironmentalGRPOTrainer`.

Usage:
    torchrun --nproc_per_node=1 \\
        scripts/training/grpo_environmental_gh_sdpg.py \\
        configs/ml_scientist_gh_sdpg.yaml
"""

import asyncio
import hashlib
import logging
import os
import secrets
from collections.abc import Sequence
from pathlib import Path

import torch
from trl import GRPOConfig

from halo.config_validation import reject_unsupported_args
from halo.configs.distillation import SDPGArguments
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import DEFAULT_ANSWER_FIELD, ModelArguments
from halo.data.chat_render import render_generation_prompt
from halo.data.conversation import as_conversation, template_column_kwargs
from halo.data.pipeline.coordinated_map import coordinated_map_and_filter
from halo.data.pipeline.rejected_rows import blank_conversation
from halo.data.render_columns import (
    missing_render_column_splits,
    reject_missing_render_column,
    render_column_checks_across_ranks,
)
from halo.data.vlm_detection import reject_image_columns
from halo.entrypoints.data_setup import load_script_datasets, log_script_dataset_examples
from halo.entrypoints.model_setup import (
    apply_tokenizer_window,
    grpo_row_attn_implementation,
    load_export_processor,
    load_model_and_tokenizer,
    log_model_info,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    verify_backend_on_rank0,
    with_distributed_teardown,
)
from halo.env import env_str
from halo.environments.episodes.episode_keys import ANSWER_KEY
from halo.environments.episodes.reasoning_effort import (
    bind_episode_effort,
    drawable_levels,
    efforts_by_level,
    has_thinking_cap,
    require_row_reasoning_effort,
)
from halo.environments.registry import build_environment
from halo.environments.rollout_config import (
    PRESERVE_THINKING,
    VLLM_BACKEND,
    verify_template_carries_reasoning,
    verify_template_closes_thinking,
    verify_template_reads_preserve_thinking,
    verify_template_states_effort,
)
from halo.model_loading.parallel.frozen_models import (
    load_reference_model_for_on_policy_grpo,
    reject_unfit_on_policy_reference,
)
from halo.model_loading.parallel.model_source import probe_checkpoint
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.models.introspection.config_access import config_model_types
from halo.models.introspection.context_window import resolve_model_context_window
from halo.models.loopnull import LoopNullConfig
from halo.models.moe.config_fields import has_routed_experts
from halo.models.moe.family_specs import llama_4_query_scale_start
from halo.runtime.collectives import barrier, combine_across_ranks
from halo.runtime.consensus import rank0_verdict
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.environmental.environmental_rules import (
    reject_unsupported_score_centering,
    reject_whole_trajectory_render_of_rewritten_view,
)
from halo.trainers.grpo.environmental.group_hindsight import (
    GroupHindsightConfig,
    GroupHindsightEnvironmentalGRPOTrainer,
    validate_whitecircle_teacher_gate,
)
from halo.trainers.grpo.environmental.trajectory_tokenize import rollout_template_kwargs
from halo.trainers.grpo.rollout.engine_preflight import (
    ServerRequirements,
    verify_context_window,
    verify_engine_prompt_logprobs,
    verify_group_servers,
    verify_sampler_logprob_reference,
    verify_server_chat_template,
    verify_server_flags,
    verify_turn_deadline,
)
from halo.trainers.grpo.rollout.weight_push import pushes_base, reject_unsyncable_config
from halo.trainers.grpo.rounds.packed_rules import PACKED_KNOB
from halo.trainers.grpo.rounds.row_order import reject_trainer_refusal
from halo.weight_sync.registry import resolve_weight_sync_client

logger = logging.getLogger(__name__)


def measure_env_prompt_overhead(environment, tokenizer, template_kwargs: dict) -> int:
    """Token count of the environment's preamble (system prompt + tool schema)."""
    messages = ([{"role": "system", "content": environment.system_prompt}] if environment.system_prompt else []) + [
        {"role": "user", "content": ""}
    ]
    if environment.TOOLS_ARRIVE_ON_RESET:
        tools = rank0_verdict(
            lambda: asyncio.run(environment.discover_tools_schema()), "Environment prompt overhead tool discovery"
        )
    else:
        tools = environment.get_tools_schema()
    rendered = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True, **template_kwargs
    )
    overhead = len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
    if is_global_main_process():
        logger.info(f"Environment prompt overhead (system prompt + tool schema): {overhead} tokens")
    return overhead


def probe_template_kwargs(async_config: AsyncRolloutConfig, environment) -> dict:
    """Resolve rollout template kwargs for the first drawable reasoning effort level."""
    effort = bind_episode_effort(
        {"reasoning_effort": drawable_levels(environment)[0]},
        environment,
        max_tokens=async_config.rollout_max_tokens,
        max_thinking_tokens=async_config.rollout_max_thinking_tokens,
        max_episode_tokens=async_config.rollout_max_episode_tokens,
        max_answer_tokens=async_config.rollout_max_answer_tokens,
    )
    return rollout_template_kwargs(async_config.rollout_chat_template_kwargs, effort.level)


def gather_dataset_reasoning_efforts(args: EnvironmentalGRPOScriptArguments, ds) -> tuple[str, ...]:
    """Collect distinct ``reasoning_effort`` values across ranks when listed in ``context_fields``."""
    if "reasoning_effort" not in (args.context_fields or []):
        return ()
    cells = {
        cell
        for split in ds.values()
        if "reasoning_effort" in split.column_names
        for cell in split.unique("reasoning_effort")
        if cell is not None
    }
    every_rank = combine_across_ranks(
        cells, lambda per_rank: sorted(set().union(*per_rank), key=repr), what="the rows' reasoning_effort cells"
    )
    return tuple(require_row_reasoning_effort({"reasoning_effort": cell}) for cell in every_rank)


def verify_rollout_template(
    async_config: AsyncRolloutConfig, environment, tokenizer, row_levels: Sequence[str] = ()
) -> None:
    """Validate chat template compatibility with thinking, effort, and carried reasoning flags."""
    template_kwargs = probe_template_kwargs(async_config, environment)
    if not async_config.rollout_thinking:
        verify_template_closes_thinking(tokenizer, template_kwargs)
    verify_template_states_effort(tokenizer, template_kwargs, drawable_levels(environment), row_levels)
    if environment.carry_reasoning:
        verify_template_carries_reasoning(tokenizer, template_kwargs)
    if PRESERVE_THINKING in template_kwargs:
        verify_template_reads_preserve_thinking(tokenizer, template_kwargs)


def server_requirements(async_config: AsyncRolloutConfig, environment, model) -> ServerRequirements:
    """Build rollout-server launch flag requirements for preflight verification."""
    efforts = efforts_by_level(
        environment,
        max_tokens=async_config.rollout_max_tokens,
        max_thinking_tokens=async_config.rollout_max_thinking_tokens,
        max_answer_tokens=async_config.rollout_max_answer_tokens,
        max_episode_tokens=async_config.rollout_max_episode_tokens,
    )
    capped = async_config.rollout_backend == VLLM_BACKEND and has_thinking_cap(efforts)
    prices_reasoning = any(environment.reasoning_terms_for_effort(level)[1] > 0 for level in efforts)
    consumers = (
        ("reasoning_price", prices_reasoning),
        ("reasoning_floor", async_config.reasoning_floor > 0),
        ("carry_reasoning", environment.carry_reasoning),
        ("a thinking cap", capped),
    )
    required_patches = resolve_weight_sync_client(async_config.rollout_backend).REQUIRED_PATCHES
    return ServerRequirements(
        is_moe=has_routed_experts(model.config),
        sends_tools=bool(environment.get_tools_schema()) or environment.TOOLS_ARRIVE_ON_RESET,
        captures_routing=async_config.routing_replay == "rollout",
        reasoning_consumers=tuple(name for name, on in consumers if on),
        sampled_token_ids=async_config.train_on_sampled_tokens,
        weight_precision=async_config.rollout_weight_precision,
        candidate_logprobs=async_config.score_centering_top_k or 0,
        pushes_base=pushes_base(model, adapter_sync=async_config.rollout_adapter_sync),
        model_types=config_model_types(model.config),
        patches=frozenset(required_patches[t] for t in config_model_types(model.config) if t in required_patches),
        llama_4_scale_start=llama_4_query_scale_start(model.config),
    )


def verify_served_template(async_config: AsyncRolloutConfig, environment, tokenizer) -> None:
    """Verify the served chat template matches trainer-side tokenization."""
    levels = list(
        efforts_by_level(
            environment,
            max_tokens=async_config.rollout_max_tokens,
            max_thinking_tokens=async_config.rollout_max_thinking_tokens,
            max_answer_tokens=async_config.rollout_max_answer_tokens,
            max_episode_tokens=async_config.rollout_max_episode_tokens,
        ).values()
    )[:2]
    efforts = levels if len(levels) == 2 or levels[0].level is None else [levels[0], None]
    system = [{"role": "system", "content": environment.system_prompt}] if environment.system_prompt else []
    messages = [*system, {"role": "user", "content": "Probe."}]

    def trainer_prompt_ids(effort) -> list[int]:
        kwargs = rollout_template_kwargs(async_config.rollout_chat_template_kwargs, effort.level if effort else None)
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    verify_server_chat_template(
        async_config.get_server_urls(),
        trainer_prompt_ids,
        messages,
        efforts,
        async_config.get_rollout_config(),
        connection_timeout=async_config.rollout_connection_timeout,
    )


def worst_case_generation(async_config: AsyncRolloutConfig, max_turns: int) -> int:
    """Upper bound on generated tokens across ``max_turns``."""
    generated = max_turns * async_config.rollout_max_tokens
    if async_config.rollout_max_episode_tokens is not None:
        generated = min(generated, async_config.rollout_max_episode_tokens)
    return generated


def rollout_start_log(
    env_settings: dict,
    async_config: AsyncRolloutConfig,
    sdpg_config: SDPGArguments,
    gh_config: GroupHindsightConfig,
) -> list[str]:
    """Startup log lines covering environment, rollout servers, and GH-OPD settings."""
    if async_config.rollout_server_configs:
        servers = [
            f"rollout_server_{i}: {cfg['url']} (port {cfg.get('group_port', 'auto')})"
            for i, cfg in enumerate(async_config.rollout_server_configs)
        ]
    else:
        servers = [f"rollout_server: {async_config.rollout_server_url}"]
    return [
        *(
            f"{key}: sha256:{hashlib.sha256(str(value).encode()).hexdigest()[:12]}"
            if key == "grader_salt" and value
            else f"{key}: {value}"
            for key, value in env_settings.items()
        ),
        f"max_train_row_tokens: {async_config.max_train_row_tokens}",
        f"gh_max_subbatch_rows: {gh_config.gh_max_subbatch_rows}",
        f"rollout_backend: {async_config.rollout_backend}",
        f"rollout_actor_budget: {async_config.rollout_actor_budget}",
        f"max_concurrent: {async_config.max_concurrent_rollouts or 'auto'}",
        *servers,
        f"weight_sync: every {async_config.sync_weights_every_n_steps} steps",
        f"prefetch: {f'depth {async_config.prefetch_depth}' if async_config.prefetch_active() else 'disabled'}",
        f"model: {async_config.model_name}",
        f"gh_enabled: {gh_config.gh_enabled}",
        f"gh_mode: {gh_config.gh_mode} (suboptimal_max_turns={gh_config.gh_suboptimal_max_turns})",
        f"gh_min_reward_gap: {gh_config.gh_min_reward_gap}",
        f"gh_max_brief_tokens: {gh_config.gh_max_brief_tokens}",
        f"gh_require_whitecircle_clean: {gh_config.gh_require_whitecircle_clean} (key={gh_config.gh_wc_reward_key})",
        f"sdpg_loss: {sdpg_config.sdpg_loss} (beta_base={sdpg_config.sdpg_beta_base}, T={sdpg_config.sdpg_temperature})",
    ]


def reject_missing_carried_columns(args: EnvironmentalGRPOScriptArguments, ds, *, sharded: bool) -> None:
    """Refuse missing ``answer_field`` or ``context_fields`` columns across ranks."""
    with render_column_checks_across_ranks(str(args.dataset), sharded=sharded):
        if args.answer_field:
            if args.answer_field != DEFAULT_ANSWER_FIELD:
                reject_missing_render_column(ds, str(args.dataset), "answer_field", args.answer_field)
            elif missing_render_column_splits(ds, args.answer_field) and is_global_main_process():
                logger.warning(
                    f"No '{args.answer_field}' column in {args.dataset}: rows carry no answer. An "
                    f"environment that grades against one refuses this dataset at trainer construction; "
                    f"one that grades against an answer only where a row has one pays every episode for "
                    f"completing the task instead."
                )
        for column in args.context_fields or []:
            if column:
                reject_missing_render_column(ds, str(args.dataset), "context_fields", column)


def process_dataset(args: EnvironmentalGRPOScriptArguments, tokenizer, ds):
    """Normalize prompt/answer/context columns and filter over-length prompts."""

    def carried_columns(row):
        result = {}
        if args.answer_field and args.answer_field in row:
            result[ANSWER_KEY] = row[args.answer_field]
        for field in args.context_fields or []:
            if field in row:
                result[field] = row[field]
        return result

    def rejected_row(row, messages=None):
        return {"prompt": blank_conversation(messages), **carried_columns(row)}

    def process_for_grpo(row):
        messages = as_conversation(row.get(args.prompt_field))
        if not isinstance(messages, list):
            return rejected_row(row)
        if render_generation_prompt(tokenizer, messages, max_prompt_length=args.max_prompt_length) is None:
            return rejected_row(row, messages)
        return {"prompt": messages, **carried_columns(row)}

    original_columns = list(ds["train"].column_names)
    keep_columns = {"prompt", ANSWER_KEY} | set(args.context_fields or [])
    columns_to_remove = [col for col in original_columns if col not in keep_columns]

    return coordinated_map_and_filter(
        ds,
        process_for_grpo,
        filter_field="prompt",
        remove_columns=columns_to_remove,
        desc="Processing dataset for Environmental GRPO + GH-OPD",
        cache_key_extras={
            "prompt_field": args.prompt_field,
            "max_prompt_length": args.max_prompt_length,
            "answer_field": args.answer_field,
            "context_fields": args.context_fields,
        },
    )


def main():
    """Parse YAML/CLI configs, run preflight checks, and launch GH-OPD Environmental GRPO training."""
    (
        args,
        env_config,
        async_config,
        sdpg_config,
        gh_config,
        grpo_config,
        model_config,
        dist_args,
        loopnull_config,
    ) = parse_script_args(
        EnvironmentalGRPOScriptArguments,
        EnvironmentConfig,
        AsyncRolloutConfig,
        SDPGArguments,
        GroupHindsightConfig,
        GRPOConfig,
        ModelArguments,
        ParallelismArguments,
        LoopNullConfig,
    )

    reject_unsupported_args(
        "Environmental GRPO GH-OPD (the environment renders every episode with its own tools; a row's own level "
        "reaches it as a reasoning_effort column named in context_fields)",
        **template_column_kwargs(args),
    )
    reject_unsupported_args("Environmental GRPO GH-OPD", text_only_model=args.text_only_model)
    if grpo_config.max_completion_length not in (GRPOConfig.max_completion_length, async_config.rollout_max_tokens):
        raise ValueError(
            f"max_completion_length={grpo_config.max_completion_length} is not a knob under Environmental "
            f"GRPO: each turn generates up to rollout_max_tokens ({async_config.rollout_max_tokens}), which "
            f"the script also writes into max_completion_length. Set rollout_max_tokens instead and remove "
            f"max_completion_length."
        )
    if gh_config.gh_enabled and sdpg_config.sdpg_beta_base > 0.0 and async_config.packed_microbatch_tokens is not None:
        reject_trainer_refusal(
            GroupHindsightEnvironmentalGRPOTrainer,
            GroupHindsightEnvironmentalGRPOTrainer.PACKED_ROWS_REFUSAL,
            PACKED_KNOB,
        )
    reject_unsupported_score_centering(async_config)

    context = init_training_script(
        args,
        grpo_config,
        model_config,
        dist_args,
        script_prefix=f"env-grpo-gh-sdpg-{env_config.environment_type}",
        trainer_cls=GroupHindsightEnvironmentalGRPOTrainer,
        row_sources=(async_config, sdpg_config, gh_config),
    )
    parallelism_config = context.parallelism_config

    if env_config.environment_type == "ml_scientist":
        opts = dict(env_config.environment_kwargs or {})

        def resolve_salt():
            explicit = opts.get("grader_salt")
            supplied = env_str("HALO_ML_GRADER_SALT")
            if opts.get("grader_salt_file"):
                salt = Path(opts["grader_salt_file"]).read_text(encoding="utf-8").strip()
                if not salt or any(str(v) != salt for v in (explicit, supplied) if v):
                    raise ValueError("Empty grader salt file or conflicting grader salt override")
                return salt
            return str(explicit or supplied or secrets.token_hex(16))

        opts["grader_salt"] = rank0_verdict(resolve_salt, "Resolving the ml_scientist grader salt")
        env_config.environment_kwargs = opts
        digest = hashlib.sha256(opts["grader_salt"].encode()).hexdigest()
        logger.info("Shared ml_scientist grader salt fingerprint: %s", digest)

    env_settings = env_config.to_env_config()
    probe_env = build_environment(env_config.environment_type, env_settings)
    if not async_config.rollout_thinking:
        probe_env.reject_settings_without_thinking()
    reject_whole_trajectory_render_of_rewritten_view(probe_env, async_config.train_on_sampled_tokens)
    if gh_config.gh_enabled and sdpg_config.sdpg_beta_base > 0.0 and gh_config.gh_require_whitecircle_clean:
        validate_whitecircle_teacher_gate(probe_env, gh_config.gh_wc_reward_key)

    checkpoint_config, _ = probe_checkpoint(
        model_config.model_name_or_path,
        revision=model_config.model_revision,
        trust_remote_code=model_config.trust_remote_code,
    )
    reject_unsyncable_config(
        checkpoint_config,
        async_config.rollout_backend,
        async_config.rollout_weight_precision,
        adapter_sync=async_config.rollout_adapter_sync,
    )

    ds, dataset_presharded = load_script_datasets(
        args,
        parallelism_config,
        conversation_field=args.prompt_field,
        conversation_knob="prompt_field",
    )
    with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
        reject_image_columns(ds, "Environmental GRPO GH-OPD")
    reject_missing_carried_columns(args, ds, sharded=dataset_presharded)

    requested_attn = grpo_row_attn_implementation(
        model_config,
        grpo_config,
        packed_microbatches=async_config.packed_microbatch_tokens is not None,
        sinks_reset=args.reset_sinks,
        checkpoint_config=checkpoint_config,
    )
    reject_unfit_on_policy_reference(model_config, grpo_config, parallelism_config)
    model, tokenizer = load_model_and_tokenizer(context, grpo_config, model_config, args, attn_default=requested_attn)

    grpo_config.max_completion_length = async_config.rollout_max_tokens
    tokenizer = apply_tokenizer_window(args, model, tokenizer, resolve_model_context_window(model, tokenizer))

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    log_model_info(model, tokenizer)

    processed_ds = process_dataset(args, tokenizer, ds)
    train_dataset = processed_ds["train"]
    eval_dataset = processed_ds.get("test")

    log_script_dataset_examples({"train": train_dataset, "test": eval_dataset}, tokenizer, args, grpo_config)

    if async_config.model_name is None:
        async_config.model_name = model_config.model_name_or_path

    max_turns = probe_env.max_turns
    verify_rollout_template(async_config, probe_env, tokenizer, gather_dataset_reasoning_efforts(args, processed_ds))
    template_kwargs = probe_template_kwargs(async_config, probe_env)
    prompt_budget = (args.max_prompt_length or 0) + measure_env_prompt_overhead(probe_env, tokenizer, template_kwargs)
    full_trajectory_tokens = prompt_budget + worst_case_generation(async_config, max_turns)
    _ts_startup_offload = None
    _ts_startup_woken = False
    if async_config.time_share_rollout_engines:
        from halo.trainers.grpo.rollout.time_share import (
            offload_trainer_to_cpu,
            reload_trainer_to_cuda,
            sleep_vllm_servers,
            wake_vllm_servers,
        )
        _ts_dev = next((p.device for p in model.parameters() if p.device.type == "cuda"), torch.device("cpu"))
        _ts_startup_offload = offload_trainer_to_cpu(model, None, _ts_dev)
        wake_vllm_servers(async_config.get_server_urls(), timeout=async_config.rollout_connection_timeout)
        _ts_startup_woken = True
    try:
        verify_context_window(
            async_config.get_server_urls(),
            single_turn_tokens=prompt_budget + async_config.rollout_max_tokens,
            full_trajectory_tokens=full_trajectory_tokens,
            backend=async_config.rollout_backend,
            connection_timeout=async_config.rollout_connection_timeout,
        )
        verify_turn_deadline(
            async_config.get_server_urls(),
            async_config.rollout_max_tokens,
            async_config.request_timeout,
            backend=async_config.rollout_backend,
            connection_timeout=async_config.rollout_connection_timeout,
        )
        verify_server_flags(
            async_config.get_server_urls(),
            server_requirements(async_config, probe_env, model),
            backend=async_config.rollout_backend,
            connection_timeout=async_config.rollout_connection_timeout,
        )
        if async_config.rollout_sync_topology == "single_group":
            verify_group_servers(
                async_config.get_server_urls(),
                backend=async_config.rollout_backend,
                connection_timeout=async_config.rollout_connection_timeout,
            )
        verify_served_template(async_config, probe_env, tokenizer)
        verify_sampler_logprob_reference(
            async_config.get_server_urls(),
            temperature=async_config.rollout_temperature,
            top_p=async_config.rollout_top_p,
            top_k=async_config.rollout_top_k,
            min_p=async_config.rollout_min_p,
            repetition_penalty=async_config.rollout_repetition_penalty,
            sequence_ratio_active=async_config.build_isr_mask_config().sums_sequence_logratio,
            backend=async_config.rollout_backend,
            connection_timeout=async_config.rollout_connection_timeout,
        )
        if async_config.isr_engine_reference:
            verify_engine_prompt_logprobs(
                async_config.get_server_urls(),
                tokenizer,
                backend=async_config.rollout_backend,
                connection_timeout=async_config.rollout_connection_timeout,
            )
    finally:
        if async_config.time_share_rollout_engines:
            if _ts_startup_woken:
                sleep_vllm_servers(
                    async_config.get_server_urls(),
                    level=async_config.time_share_sleep_level,
                    timeout=async_config.rollout_connection_timeout,
                )
            reload_trainer_to_cuda(model, None, _ts_startup_offload)

    verify_backend_on_rank0(
        probe_env.verify_backend, f"Environment backend of environment_type={env_config.environment_type!r}"
    )
    ref_model = load_reference_model_for_on_policy_grpo(
        args,
        model_config,
        grpo_config,
        parallelism_config,
        tokenizer,
        peft_config=peft_config,
        reset_sinks=args.reset_sinks,
        attn_default=requested_attn,
    )

    grpo_config.reward_weights = [1.0]
    barrier()

    callbacks = configure_balancing_and_build_callbacks(
        args,
        grpo_config,
        model,
        context,
        max_seq_len=full_trajectory_tokens,
    )
    export_processor = load_export_processor(model_config, args, tokenizer)
    trainer = GroupHindsightEnvironmentalGRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        ref_model=ref_model,
        callbacks=callbacks,
        async_config=async_config,
        environment_config=env_config,
        sdpg_config=sdpg_config,
        gh_config=gh_config,
        loopnull_config=loopnull_config,
        save_completions=args.save_completions,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )
    trainer.export_processing_class = export_processor
    run_trainer(
        trainer,
        context,
        method_name=f"Environmental GRPO + GH-OPD ({env_config.environment_type})",
        extra_start_log=rollout_start_log(env_settings, async_config, sdpg_config, gh_config),
    )
    if torch.cuda.is_available():
        alloc_gib = torch.cuda.max_memory_allocated() / (1024**3)
        res_gib = torch.cuda.max_memory_reserved() / (1024**3)
        logger.info("Peak GPU memory: allocated=%.2f GiB, reserved=%.2f GiB", alloc_gib, res_gib)


if __name__ == "__main__":
    with_distributed_teardown(main)()
