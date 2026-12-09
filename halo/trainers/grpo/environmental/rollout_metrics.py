"""Rollout diagnostics for environmental GRPO: completion logs and per-episode metrics, every number over the
world's episode population."""

import json
import logging
from collections.abc import Mapping, Sequence

import torch

from halo.environments.episodes.episode_keys import (
    EPISODE_SLICES_KEY,
    REWARD_COMPONENTS_KEY,
    REWARD_DETAILS_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.messages import Trajectory
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.rewards.samples import CUT_CALL_NOTE
from halo.rewards.terms import REWARD_COMPONENT_PREFIX
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.rollout.completions_logging import emit_completion_artifacts
from halo.trainers.metrics.world_metrics import WorldMetrics

logger = logging.getLogger(__name__)


def _episode_info_json(trajectory: Trajectory | None, key: str) -> str:
    """As sorted-key JSON; ``{}`` for an episode that kept none (a lost rollout, an unscored term)."""
    value = trajectory.info.get(key, {}) if trajectory is not None else {}
    return json.dumps(value, sort_keys=True, default=str)


def group_solve_counts(solved: Sequence[bool | None], group_size: int) -> tuple[int, int, int, int]:
    """Each group is judged on the episodes that carry a verdict; a group with none is not counted."""
    groups = all_pass = all_fail = any_pass = 0
    for start in range(0, len(solved), group_size):
        verdicts = [v for v in solved[start : start + group_size] if v is not None]
        if verdicts:
            groups += 1
            all_pass += all(verdicts)
            all_fail += not any(verdicts)
            any_pass += any(verdicts)
    return groups, all_pass, all_fail, any_pass


class RolloutMetricsMixin:
    # Each rank keeps and writes its own rows: the rendered trajectories are the heaviest payload this trainer
    # holds, and gathering them would stage the world's text through a device.
    RANK_LOCAL_COMPLETION_LOGS = True
    # Cumulative totals over the world's population, never this rank's shard; ``+=`` rebinds per instance.
    _total_rollouts = 0
    _total_rollout_latency = 0.0
    _total_generation_tokens = 0
    _completion_logs_mode: str | None = None
    _truncation_alarmed: frozenset[str] = frozenset()
    # Train rounds in a row over episode_error_rate_limit; resumed from the checkpoint's sidecar.
    _episode_error_rounds = 0

    def _populate_completion_logs(
        self,
        rollout_results: list[RolloutResult],
        rewards: torch.Tensor,
        advantages: torch.Tensor,
        mode: str,
    ) -> None:
        """A TP/ETP follower, which holds its leader's rollouts, keeps no rows. Rows of the other mode still waiting
        are written under their own mode first (COLLECTIVE then, a verdict every rank shares)."""
        if not (self._save_completions or self.log_completions):
            return
        if self._completion_logs_mode not in (None, mode):
            emit_completion_artifacts(
                self, console=False, save=self._save_completions, mode=self._completion_logs_mode
            )
        self._completion_logs_mode = mode
        if self._is_tp_follower():
            return
        self._logs["prompt"].extend(r.prompt for r in rollout_results)
        self._logs["completion"].extend(self._render_trajectory_for_log(r.trajectory) for r in rollout_results)
        self._logs["rewards"]["environment_reward"].extend(rewards.tolist())
        self._logs["advantages"].extend(advantages.tolist())
        if getattr(self, "_split_train_group", False) and mode == "train":
            for key in ("study_step", "data_row", "sibling_slot", "ml_task_id", "behavior_model"):
                self._logs["extra"][key].extend(
                    r.trajectory.info.get(key) if r.trajectory is not None else None for r in rollout_results
                )
        self._logs["extra"][REWARD_COMPONENTS_KEY].extend(
            _episode_info_json(r.trajectory, REWARD_COMPONENTS_KEY) for r in rollout_results
        )
        self._logs["extra"][REWARD_DETAILS_KEY].extend(
            _episode_info_json(r.trajectory, REWARD_DETAILS_KEY) for r in rollout_results
        )
        if self._save_completions and mode == "train":
            self._append_mlr_archive(rollout_results, rewards, advantages)

    def _append_mlr_archive(
        self,
        rollout_results: list[RolloutResult],
        rewards: torch.Tensor,
        advantages: torch.Tensor,
    ) -> None:
        """Append-only structured trajectory archive for exact Maximum Likelihood Replay (arXiv:2611.33102).
        Writes one JSONL shard per rank & process branch so retries and cold restarts never overwrite prior attempts.
        Does NOT mark the step committed until `_commit_pending_mlr_step()` is invoked after optimizer success."""
        import hashlib as _hashlib
        import json as _json
        import os as _os
        import time as _time
        import uuid as _uuid

        out_dir = getattr(getattr(self, "args", None), "output_dir", None)
        if not out_dir:
            return
        rank = int(getattr(getattr(self, "accelerator", None), "process_index", 0))
        if not getattr(self, "_mlr_run_id", None):
            # Shared branch ID across ranks (broadcast via torch.distributed if initialized, else local UUID)
            branch_id = _os.environ.get("HALO_MLR_BRANCH_ID")
            if not branch_id:
                cand = f"{int(_time.time())}_{_uuid.uuid4().hex[:8]}"
                try:
                    import torch.distributed as _dist
                    if _dist.is_available() and _dist.is_initialized():
                        box = [cand if rank == 0 else None]
                        _dist.broadcast_object_list(box, src=0)
                        branch_id = str(box[0])
                    else:
                        branch_id = cand
                except Exception:
                    branch_id = cand
            self._mlr_branch_id = branch_id
            self._mlr_run_id = f"{branch_id}_r{rank}"
            self._mlr_gen_seq = 0
            self._mlr_adapter_digest_cache: dict[str, str | None] = {}

        arch_dir = _os.path.join(out_dir, "mlr_archive")
        _os.makedirs(arch_dir, exist_ok=True)
        shard_path = _os.path.join(arch_dir, f"rank{rank}_branch{self._mlr_branch_id}.jsonl")
        step = int(getattr(getattr(self, "state", None), "global_step", 0))
        raw_parent = getattr(self, "_resolved_resume_checkpoint", None)
        if not isinstance(raw_parent, str) or not raw_parent:
            cfg_res = getattr(getattr(self, "args", None), "resume_from_checkpoint", None)
            raw_parent = cfg_res if isinstance(cfg_res, str) and cfg_res else None
        parent_ckpt = raw_parent

        tok = getattr(self, "_tokenizer", None) or getattr(self, "processing_class", None)
        tok_name = str(getattr(tok, "name_or_path", "") or "")
        tmpl = getattr(tok, "chat_template", None)
        tmpl_sha = _hashlib.sha256(str(tmpl).encode("utf-8")).hexdigest() if tmpl else None

        acfg = getattr(self, "async_config", None) or getattr(self, "_async_rollout_config", None)
        adapter_dir = getattr(acfg, "rollout_adapter_dir", None)
        sampling_meta = {
            "temperature": getattr(acfg, "rollout_temperature", None),
            "top_p": getattr(acfg, "rollout_top_p", None),
            "max_tokens": getattr(acfg, "rollout_max_tokens", None),
            "max_episode_tokens": getattr(acfg, "rollout_max_episode_tokens", None),
            "max_train_row_tokens": getattr(acfg, "max_train_row_tokens", None),
        }

        sync_digests = getattr(getattr(self, "_adapter_sync", None), "adapter_digests", None) or {}
        def _behavior_digest(bm: str | None, info_dig: str | None = None) -> str | None:
            if isinstance(info_dig, str) and len(info_dig) == 64:
                if bm:
                    self._mlr_adapter_digest_cache[bm] = info_dig
                return info_dig
            if not bm:
                return None
            cached = self._mlr_adapter_digest_cache.get(bm)
            if isinstance(cached, str) and len(cached) == 64:
                return cached
            if bm in sync_digests and isinstance(sync_digests[bm], str) and len(sync_digests[bm]) == 64:
                self._mlr_adapter_digest_cache[bm] = sync_digests[bm]
                return sync_digests[bm]
            if adapter_dir and str(bm).startswith("halo-adapter-"):
                st_p = _os.path.join(str(adapter_dir), str(bm), "adapter_model.safetensors")
                cfg_p = _os.path.join(str(adapter_dir), str(bm), "adapter_config.json")
                if _os.path.isfile(st_p) and _os.path.isfile(cfg_p):
                    with open(st_p, "rb") as sf, open(cfg_p, "rb") as cf:
                        dig = _hashlib.sha256(_hashlib.sha256(sf.read()).digest() + cf.read()).hexdigest()
                    self._mlr_adapter_digest_cache[bm] = dig
                    return dig
            # NEVER cache failed (None) lookups!
            return None

        rew_list = rewards.detach().float().cpu().tolist()
        adv_list = advantages.detach().float().cpu().tolist()
        seq_start = self._mlr_gen_seq + 1
        data_rows_seen: list[int | None] = []
        sibling_slots_seen: list[int | None] = []
        behavior_models_seen: list[str | None] = []
        behavior_digests_seen: list[str | None] = []
        with open(shard_path, "a", encoding="utf-8") as fh:
            for idx, (r, rew, adv) in enumerate(zip(rollout_results, rew_list, adv_list)):
                self._mlr_gen_seq += 1
                traj = getattr(r, "trajectory", None)
                info = dict(traj.info) if traj is not None and isinstance(getattr(traj, "info", None), dict) else {}
                ctx = getattr(r, "context", None)
                ctx_dict = ctx if isinstance(ctx, dict) else {}
                seed_val = info.get("seed") if info.get("seed") is not None else ctx_dict.get("seed")
                tier_val = info.get("tier") if info.get("tier") is not None else ctx_dict.get("tier")
                bm = info.get("behavior_model")
                bm_dig = _behavior_digest(bm, info.get("behavior_adapter_digest"))
                msgs = []
                if traj is not None:
                    for m in traj.messages:
                        d = m.to_dict(include_thinking=True)
                        d["tool_failed"] = bool(getattr(m, "tool_failed", False))
                        d["untrainable"] = bool(getattr(m, "untrainable", False))
                        if m.prompt_token_ids is not None:
                            d["prompt_token_ids"] = list(m.prompt_token_ids)
                        if m.token_ids is not None:
                            d["token_ids"] = list(m.token_ids)
                        if m.token_logprobs is not None:
                            d["token_logprobs"] = list(m.token_logprobs)
                        msgs.append(d)
                data_rows_seen.append(info.get("data_row"))
                sibling_slots_seen.append(info.get("sibling_slot"))
                behavior_models_seen.append(bm)
                behavior_digests_seen.append(bm_dig)
                rec = {
                    "branch_id": self._mlr_branch_id,
                    "run_id": self._mlr_run_id,
                    "parent_checkpoint": str(parent_ckpt) if parent_ckpt else None,
                    "rank": rank,
                    "step": step,
                    "generation_order": self._mlr_gen_seq,
                    "slot_in_batch": idx,
                    "study_step": info.get("study_step"),
                    "data_row": info.get("data_row"),
                    "sibling_slot": info.get("sibling_slot"),
                    "ml_task_id": info.get("ml_task_id"),
                    "seed": seed_val,
                    "tier": tier_val,
                    "behavior_model": bm,
                    "behavior_adapter_digest": bm_dig,
                    "reward": float(rew),
                    "advantage": float(adv),
                    "reward_components": info.get(REWARD_COMPONENTS_KEY),
                    "reward_details": info.get(REWARD_DETAILS_KEY),
                    "reward_errors": info.get("reward_errors"),
                    "valid": bool(getattr(r, "counts_toward_baseline", True)),
                    "truncated": bool(getattr(traj, "truncated", False)) if traj is not None else False,
                    "error": getattr(r, "error", None),
                    "tokenizer_name": tok_name,
                    "chat_template_sha256": tmpl_sha,
                    "sampling": sampling_meta,
                    "messages": msgs,
                }
                fh.write(_json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            _os.fsync(fh.fileno())

        self._pending_mlr_commit = {
            "branch_id": self._mlr_branch_id,
            "run_id": self._mlr_run_id,
            "parent_checkpoint": str(parent_ckpt) if parent_ckpt else None,
            "rank": rank,
            "prep_step": step,
            "shard": _os.path.basename(shard_path),
            "n_rows": len(rollout_results),
            "gen_seq_range": [seq_start, self._mlr_gen_seq],
            "data_rows": data_rows_seen,
            "sibling_slots": sibling_slots_seen,
            "behavior_models": behavior_models_seen,
            "behavior_adapter_digests": behavior_digests_seen,
        }

    def _commit_pending_mlr_step(
        self,
        *,
        committed_global_step: int | None = None,
        optimizer_applied: bool = True,
    ) -> bool:
        """Persist a durable canonical commit marker ONLY AFTER an APPLIED optimizer update agrees across ranks
        and every served `halo-adapter-*` carries a valid 64-hex bundle digest."""
        import json as _json
        import os as _os
        import re as _re
        import time as _time
        import torch.distributed as _dist
        from halo.runtime.consensus import rank_consensus as _rank_consensus

        pending = getattr(self, "_pending_mlr_commit", None)
        self._pending_mlr_commit = None
        out_dir = getattr(getattr(self, "args", None), "output_dir", None)

        has_pending = isinstance(pending, dict) and bool(out_dir)
        digests_ok = True
        if has_pending:
            bms = pending.get("behavior_models") or []
            digs = pending.get("behavior_adapter_digests") or [None] * len(bms)
            for bm, dig in zip(bms, digs):
                if isinstance(bm, str) and bm.startswith("halo-adapter-"):
                    if not (isinstance(dig, str) and bool(_re.fullmatch(r"[0-9a-f]{64}", dig))):
                        digests_ok = False
                        break

        local_ok = bool(optimizer_applied and has_pending and digests_ok)
        if not _rank_consensus(local_ok).all_ok:
            if has_pending and not digests_ok:
                logger.error(
                    "MLR canonical commit refused at step %s: served halo-adapter missing valid 64-hex digest (%s).",
                    committed_global_step,
                    pending.get("behavior_models"),
                )
            return False

        step_num = (
            int(committed_global_step)
            if committed_global_step is not None
            else int(getattr(getattr(self, "state", None), "global_step", pending["prep_step"] + 1))
        )
        if _dist.is_available() and _dist.is_initialized() and _dist.get_world_size() > 1:
            ws = _dist.get_world_size()
            summary = {
                "branch_id": pending.get("branch_id"),
                "step": step_num,
                "slots": [s for s in (pending.get("sibling_slots") or []) if s is not None],
            }
            gathered: list[Any] = [None] * ws
            _dist.all_gather_object(gathered, summary)
            branches = {g["branch_id"] for g in gathered}
            steps = {g["step"] for g in gathered}
            all_slots = [s for g in gathered for s in g["slots"]]
            expected_group = int(getattr(self, "num_generations", 0) or 0)
            slots_ok = (len(all_slots) == len(set(all_slots))) and (
                expected_group <= 0 or not all_slots or len(all_slots) == expected_group
            )
            if len(branches) != 1 or len(steps) != 1 or not slots_ok:
                logger.error(
                    "MLR canonical commit refused at step %s: cross-rank metadata mismatch (branches=%s, steps=%s, slots=%s).",
                    step_num,
                    branches,
                    steps,
                    all_slots,
                )
                return False

        rank = int(pending["rank"])
        arch_dir = _os.path.join(out_dir, "mlr_archive")
        _os.makedirs(arch_dir, exist_ok=True)
        idx_path = _os.path.join(arch_dir, f"committed_steps_rank{rank}.jsonl")
        rec = dict(pending)
        rec["committed_global_step"] = step_num
        rec["committed_at_ts"] = _time.time()
        with open(idx_path, "a", encoding="utf-8") as ifh:
            ifh.write(_json.dumps(rec, ensure_ascii=False) + "\n")
            ifh.flush()
            _os.fsync(ifh.fileno())
        return True

    @staticmethod
    def _render_trajectory_for_log(trajectory: "Trajectory | None") -> str:
        """A cut turn's unrun calls are marked :data:`~halo.rewards.samples.CUT_CALL_NOTE`."""
        if trajectory is None or not trajectory.messages:
            return "(empty trajectory)"
        parts = []
        for m in trajectory.messages:
            if m.role == "system":
                continue
            seg = f"[{m.role}] {m.content or ''}".rstrip()
            if m.thinking:
                seg += f"\n  <reasoning> {m.thinking}"
            calls = [(tc, "") for tc in m.tool_calls or []] + [
                (tc, f" ({CUT_CALL_NOTE})") for tc in m.cut_tool_calls or []
            ]
            for tc, note in calls:
                fn = tc.get("function", tc)
                seg += f"\n  <tool_call {fn.get('name', '?')}{note}> {fn.get('arguments', '')}"
            parts.append(seg)
        return "\n".join(parts)

    def _log_rollout_metrics(self, results: list[RolloutResult], mode: str, reasoning_tokens: list[list[int]]):
        """COLLECTIVE. World values over every rank's ``results`` in one flush; ``reasoning_tokens`` is each episode's
        per-turn count, taken once for the step."""
        metrics = WorldMetrics()
        for result, tokens in zip(results, reasoning_tokens, strict=True):
            self._record_episode(metrics, result, sum(tokens))
        world = metrics.flush()
        if not world:
            return
        self._total_rollouts += int(world.pop("async/total_rollouts"))
        self._total_rollout_latency += world.pop("async/total_rollout_latency")
        self._total_generation_tokens += int(world.pop("async/total_generation_tokens"))
        self._sound_truncation_alarm(world["episode/truncation_rate"], mode)
        if mode == "train":
            self._track_episode_error_round(world["episode/error_rate"], results)
        for key, value in world.items():
            self._metrics[mode][key].append(value)

    def _record_episode(self, metrics: WorldMetrics, result: RolloutResult, reasoning_tokens: int) -> None:
        truncated = float(bool(result.trajectory and result.trajectory.truncated))
        metrics.sum("async/total_rollouts", 1)
        metrics.sum("async/total_rollout_latency", result.latency)
        metrics.sum("async/total_generation_tokens", result.generation_tokens)
        metrics.mean("async/mean_rollout_latency", result.latency)
        # A count: each one threw away a turn the engine had already started.
        metrics.sum("async/requests_expired_in_sync", result.requests_expired_in_sync)
        metrics.mean("episode/generation_tokens", result.generation_tokens)
        metrics.maximum("episode/generation_tokens_max", result.generation_tokens)
        metrics.percentile("episode/generation_tokens_p90", result.generation_tokens, 90.0)
        metrics.mean("episode/turns", result.episode_length)
        metrics.mean("episode/natural_termination_rate", float(bool(result.terminated_naturally)))
        metrics.mean("episode/truncation_rate", truncated)
        metrics.mean("episode/error_rate", float(bool(result.error)))
        for key, value in result.metrics.items():
            metrics.mean(key, value)
        components = [v for k, v in result.metrics.items() if k.startswith(REWARD_COMPONENT_PREFIX)]
        if components:
            # Components must sum EXACTLY to the reward; a nonzero mean |residue| means a channel bypasses them.
            metrics.mean("reward/composition_residue", abs(result.total_reward - sum(components)))
        for name, value in self._episode_slices(result.trajectory).items():
            prefix = f"{name}/{value}"
            metrics.sum(f"{prefix}/count", 1)
            metrics.mean(f"{prefix}/reward", result.total_reward)
            metrics.mean(f"{prefix}/generation_tokens", result.generation_tokens)
            metrics.mean(f"{prefix}/reasoning_tokens", reasoning_tokens)
            metrics.mean(f"{prefix}/turns", result.episode_length)
            metrics.mean(f"{prefix}/truncation_rate", truncated)
            if SOLVE_RATE_KEY in result.metrics:
                metrics.mean(f"{prefix}/solve_rate", result.metrics[SOLVE_RATE_KEY])
            # The env's episode/* metrics, sliced by the value that conditions them; any environment's keys split
            # automatically.
            for key, value in result.metrics.items():
                if key.startswith("episode/"):
                    metrics.mean(f"{prefix}/{key.removeprefix('episode/')}", value)

    @staticmethod
    def _episode_slices(traj) -> dict[str, str]:
        """Its effort level and the env's string stamps under :data:`EPISODE_SLICES_KEY`."""
        if traj is None:
            return {}
        slices: dict[str, str] = {}
        if traj.reasoning_effort is not None:
            slices["effort"] = str(traj.reasoning_effort)
        stamps = traj.info.get(EPISODE_SLICES_KEY)
        if not isinstance(stamps, Mapping):
            return slices
        for name, value in stamps.items():
            # ``effort`` is the trainer's own slice; an env stamp cannot rename the resolved level.
            if name != "effort" and isinstance(value, str) and value:
                slices[str(name)] = value
        return slices

    def _sound_truncation_alarm(self, truncation_rate: float, mode: str) -> None:
        threshold = self.async_config.truncation_alarm_rate
        if threshold is None:
            return
        alarmed = truncation_rate > threshold
        self._metrics[mode]["episode/truncation_alarm"].append(float(alarmed))
        if alarmed and mode not in self._truncation_alarmed and is_global_main_process():
            in_loss = (
                "mask_truncated_completions drops those episodes from the loss"
                if self.args.mask_truncated_completions
                else "a truncated episode is priced like a failure"
            )
            logger.warning(
                f"{truncation_rate:.0%} of this {mode} round's episodes ended truncated, over "
                f"truncation_alarm_rate={threshold}: the turn cap (max_turns), the episode "
                f"output budget (rollout_max_episode_tokens) or unrecovered cut turns (rollout_max_tokens) bind, and "
                f"{in_loss}. Warned again once "
                f"the rate has dropped back under the threshold."
            )
        self._truncation_alarmed = self._truncation_alarmed | {mode} if alarmed else self._truncation_alarmed - {mode}

    def _track_episode_error_round(self, error_rate: float, results: list[RolloutResult]) -> None:
        """Raise on the ``episode_error_round_limit``-th train round in a row whose world-wide error rate is over
        ``episode_error_rate_limit``. Errored episodes train as masked rows, so a run that times out its slow episodes
        keeps training on the fast ones. Every rank reads the same world value, so all raise together."""
        cfg = self.async_config
        limit = cfg.episode_error_rate_limit
        if limit is None:
            return
        if error_rate <= limit:
            self._episode_error_rounds = 0
            return
        self._episode_error_rounds += 1
        sample = next((r.error for r in results if r.error), "no error on this rank")
        detail = (
            f"{error_rate:.0%} of this train round's episodes errored or timed out, over episode_error_rate_limit="
            f"{limit} for {self._episode_error_rounds} round(s) in a row (an example: {sample})"
        )
        if self._episode_error_rounds >= cfg.episode_error_round_limit:
            raise RuntimeError(
                f"{detail}. The batch is the episodes that finished, biased toward short answers, or the rollout "
                f"path is down. A timeout means a turn outran request_timeout={cfg.request_timeout:g}s at "
                f"rollout_max_tokens={cfg.rollout_max_tokens}: raise request_timeout or lower rollout_max_tokens. "
                f"Raise episode_error_rate_limit or set it to null to train through it."
            )
        if self._episode_error_rounds == 1 and is_global_main_process():
            logger.warning(f"{detail}; halting after {cfg.episode_error_round_limit}.")

    def cumulative_rollout_metrics(self) -> dict[str, float]:
        return {
            "async/total_rollouts": float(self._total_rollouts),
            "async/cumulative_mean_rollout_latency": self._total_rollout_latency / max(1, self._total_rollouts),
            "async/total_generation_tokens": float(self._total_generation_tokens),
        }
