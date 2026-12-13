#!/usr/bin/env python3
"""Post-RL Exact-Context Chronological Maximum Likelihood Replay (MLR) Trainer
(arXiv:2611.33102v2, Astra Audit #60) for Inkling-2-Mini (404.1M Expert+Attn LoRA r=16, EP=1 FSDP2).

Reuses Halo's battle-tested DistributedSFTTrainer, DataCollatorWithPacking, chunked softcapped CE,
chunked EP=1 MoE, exact 93-pack held-out Phase-2 validation, and adds:
1. Verified warm-start from pinned Phase-2 checkpoint-205/adapter_model.safetensors (240 attn + 96 expert tensors)
   with SHA-256 verification, post-load value/scaling verification, and fresh AdamW optimizer/scheduler at step 0.
2. Strict chronological rank-interleaved DataLoader (zero shuffling, zero cross-step BFD) with hard per-microbatch
   assertions on (mlr_step == global_step + 1, mlr_rank == rank, mlr_micro == micro_in_step).
3. Exact per-step global token-weighted loss mixture (e.g. 90% replay / 5% Autofit anchor / 5% Standalone anchor)
   using pre-verified per-pack mlr_loss_scale and zero-loss dummy padding packs for equal FSDP2 microstep counts.
4. Separate Attention vs MoE Expert effective ||Delta(BA)||_F logging + exact router immobility verification.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch.utils.data import DataLoader, Subset
from transformers import TrainerCallback

sys.path.insert(0, "/home/keith/halo-scratch/scripts/stage2_audit14")
import train_expert_attn_sft_ep2 as base_sft

from halo.checkpoint.adapters import is_expert_lora_key
from halo.checkpoint.parallel.adapters import gather_adapter_state, restore_adapters
from halo.distributed.expert_parallel.moe_layer.expert_lora import gather_expert_lora_adapters
from halo.models.introspection.unwrapping import find_peft_model, unwrap_framework_wrappers, unwrap_toolkit_wrappers
from halo.models.moe.expert_lora_spec import expert_lora_delta
Inkling2LoopForConditionalGeneration = base_sft.Inkling2LoopForConditionalGeneration
EPExpertComputeMixin = base_sft.EPExpertComputeMixin
from halo.runtime.ranks import is_global_main_process
from halo.trainers.sft import DistributedSFTTrainer

GROUP_REPLAY = 0
GROUP_ANCHOR_AUTOFIT = 1
GROUP_ANCHOR_STANDALONE = 2
GROUP_DUMMY = 3

MLR_META_COLS = ("mlr_step", "mlr_rank", "mlr_micro", "mlr_group", "mlr_loss_scale")

_GLOBAL_INIT_ADAPTER_DIR: str | None = None
_GLOBAL_EXPECTED_INIT_SHA256: str | None = None
_GLOBAL_CHRONOLOGICAL_STRICT: bool = True
_GLOBAL_STOP_AFTER_STEPS: int | None = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _MLRMetadataCollatorWrapper:
    """Preserves pack_id and MLR chronological metadata through Halo's DataCollatorWithPacking."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name: str):
        return getattr(self.inner, name)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        meta: dict[str, list[Any]] = {}
        cleaned: list[dict[str, Any]] = []
        for ex in features:
            ex_c = dict(ex)
            if "pack_id" in ex_c:
                meta.setdefault("_pack_id", []).append(int(ex_c.pop("pack_id")))
            for col in MLR_META_COLS:
                if col in ex_c:
                    val = ex_c.pop(col)
                    meta.setdefault(f"_{col}", []).append(float(val) if col == "mlr_loss_scale" else int(val))
            cleaned.append(ex_c)
        batch = self.inner(cleaned)
        for k, vals in meta.items():
            dtype = torch.float64 if k == "_mlr_loss_scale" else torch.long
            batch[k] = torch.tensor(vals, dtype=dtype)
        return batch


def _gather_all_lora_cpu(model: torch.nn.Module) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], float, float]:
    """COLLECTIVE. Gather full attention + expert LoRA tensors onto rank 0 CPU, plus scalings."""
    unwrapped = unwrap_framework_wrappers(model)
    peft_model = find_peft_model(unwrapped)
    expert_model = unwrap_toolkit_wrappers(unwrapped)
    retain = is_global_main_process()

    attn_state = gather_adapter_state(peft_model, retain=retain) if peft_model is not None else {}
    exp_state = gather_expert_lora_adapters(expert_model, retain=retain)

    attn_scale = 1.0
    if peft_model is not None:
        cfg = peft_model.peft_config["default"]
        attn_scale = (
            float(cfg.lora_alpha) / math.sqrt(float(cfg.r))
            if getattr(cfg, "use_rslora", False)
            else float(cfg.lora_alpha) / float(cfg.r)
        )
    exp_scale = attn_scale
    from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers

    for _, layer in named_ep_layers(unwrapped):
        if layer.has_expert_lora:
            spec = layer.ep_config.expert_lora
            exp_scale = float(spec.scaling)
            break

    if retain:
        attn_cpu = {k: v.detach().to(dtype=torch.float32, device="cpu") for k, v in attn_state.items()}
        exp_cpu = {k: v.detach().to(dtype=torch.float32, device="cpu") for k, v in exp_state.items()}
        return attn_cpu, exp_cpu, attn_scale, exp_scale
    return {}, {}, attn_scale, exp_scale


def _compute_ba_delta_norms(
    init_attn: dict[str, torch.Tensor],
    curr_attn: dict[str, torch.Tensor],
    attn_scale: float,
    init_exp: dict[str, torch.Tensor],
    curr_exp: dict[str, torch.Tensor],
    exp_scale: float,
) -> dict[str, Any]:
    """Compute exact Frobenius norm ||scale * (B_t A_t - B_0 A_0)||_F separately for Attention and MoE Experts."""
    # Pair attention lora_A / lora_B keys
    attn_pairs: dict[str, dict[str, str]] = {}
    for k in curr_attn:
        if ".lora_A." in k:
            prefix = k.split(".lora_A.", 1)[0]
            attn_pairs.setdefault(prefix, {})["A"] = k
        elif ".lora_B." in k:
            prefix = k.split(".lora_B.", 1)[0]
            attn_pairs.setdefault(prefix, {})["B"] = k

    attn_sq_sum = 0.0
    attn_base_sq_sum = 0.0
    attn_count = 0
    for prefix, pair in sorted(attn_pairs.items()):
        if "A" not in pair or "B" not in pair:
            continue
        ka, kb = pair["A"], pair["B"]
        ba0 = attn_scale * (init_attn[kb] @ init_attn[ka])
        bat = attn_scale * (curr_attn[kb] @ curr_attn[ka])
        diff = bat - ba0
        attn_sq_sum += float((diff * diff).sum().item())
        attn_base_sq_sum += float((ba0 * ba0).sum().item())
        attn_count += 1

    # Pair expert lora_A / lora_B keys
    exp_pairs: dict[str, dict[str, str]] = {}
    for k in curr_exp:
        if k.endswith(".lora_A"):
            exp_pairs.setdefault(k[:-7], {})["A"] = k
        elif k.endswith(".lora_B"):
            exp_pairs.setdefault(k[:-7], {})["B"] = k

    exp_sq_sum = 0.0
    exp_base_sq_sum = 0.0
    exp_count = 0
    for prefix, pair in sorted(exp_pairs.items()):
        if "A" not in pair or "B" not in pair:
            continue
        ka, kb = pair["A"], pair["B"]
        # expert_lora_delta(A, B, scale) -> [E, d_in, d_out]
        ba0 = expert_lora_delta(init_exp[ka], init_exp[kb], exp_scale).float()
        bat = expert_lora_delta(curr_exp[ka], curr_exp[kb], exp_scale).float()
        diff = bat - ba0
        exp_sq_sum += float((diff * diff).sum().item())
        exp_base_sq_sum += float((ba0 * ba0).sum().item())
        exp_count += 1

    attn_delta_fro = math.sqrt(max(0.0, attn_sq_sum))
    attn_base_fro = math.sqrt(max(1e-12, attn_base_sq_sum))
    exp_delta_fro = math.sqrt(max(0.0, exp_sq_sum))
    exp_base_fro = math.sqrt(max(1e-12, exp_base_sq_sum))

    return {
        "attn_modules": attn_count,
        "attn_delta_ba_fro": attn_delta_fro,
        "attn_rel_delta_ba": attn_delta_fro / attn_base_fro,
        "expert_modules": exp_count,
        "expert_delta_ba_fro": exp_delta_fro,
        "expert_rel_delta_ba": exp_delta_fro / exp_base_fro,
    }


class _MLRWarmStartAndAuditCallback(TrainerCallback):
    """Warm-starts Phase-2 adapter weights (with strict SHA-256 + tensor parity check), tracks router immobility,
    and logs separate Attention vs MoE Expert effective ||Delta(BA)||_F norms at saves and train end."""

    def __init__(
        self,
        *,
        init_adapter_dir: str | None,
        expected_init_sha256: str | None,
        stop_after_steps: int | None,
        trainer_ref: Any,
    ):
        self.init_adapter_dir = init_adapter_dir
        self.expected_init_sha256 = expected_init_sha256
        self.stop_after_steps = stop_after_steps
        self.trainer_ref = trainer_ref
        self.initial_router_sha: str | None = None
        self.init_attn: dict[str, torch.Tensor] = {}
        self.init_exp: dict[str, torch.Tensor] = {}
        self.attn_scale: float = 1.0
        self.exp_scale: float = 1.0
        self._warmstart_done: bool = False

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if model is None:
            raise RuntimeError("on_train_begin called without model")

        self.initial_router_sha = base_sft._router_fingerprint(model)
        if is_global_main_process():
            print(f"[MLR AUDIT] Initial router fingerprint: {self.initial_router_sha[:16]}", flush=True)

        if self.init_adapter_dir and not self._warmstart_done:
            ckpt_dir = Path(self.init_adapter_dir).resolve()
            weights_file = ckpt_dir / "adapter_model.safetensors"
            if not weights_file.is_file():
                raise FileNotFoundError(f"Missing init adapter weights: {weights_file}")
            actual_sha = _sha256_file(weights_file)
            if self.expected_init_sha256 and actual_sha != self.expected_init_sha256:
                raise RuntimeError(
                    f"Init adapter SHA-256 mismatch! expected={self.expected_init_sha256} actual={actual_sha}"
                )
            if is_global_main_process():
                print(f"[MLR AUDIT] Verified init adapter SHA-256={actual_sha[:16]} ({weights_file})", flush=True)

            loaded = restore_adapters(str(ckpt_dir), model, is_cp_mode=False)
            if loaded is None:
                raise RuntimeError(f"restore_adapters returned None for {ckpt_dir}")
            self._warmstart_done = True

            # Verify exact post-load 240 attention + 96 expert tensor values & scalings!
            self.init_attn, self.init_exp, self.attn_scale, self.exp_scale = _gather_all_lora_cpu(model)
            if is_global_main_process():
                if len(self.init_attn) != 240 or len(self.init_exp) != 96:
                    raise RuntimeError(
                        f"Expected 240 attn + 96 expert LoRA tensors, got {len(self.init_attn)} + {len(self.init_exp)}"
                    )
                disk_tensors: dict[str, torch.Tensor] = {}
                with safe_open(str(weights_file), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        disk_tensors[k] = f.get_tensor(k).float()

                # Match every gathered tensor against disk file by exact or normalized suffix
                max_attn_diff = 0.0
                for k, v in self.init_attn.items():
                    if k in disk_tensors:
                        ref = disk_tensors[k]
                    else:
                        cands = [dk for dk in disk_tensors if dk.endswith(k.split("base_model.model.", 1)[-1])]
                        if len(cands) != 1:
                            raise RuntimeError(f"Could not uniquely match restored attn key {k} in disk file")
                        ref = disk_tensors[cands[0]]
                    max_attn_diff = max(max_attn_diff, float((v - ref).abs().max().item()))

                max_exp_diff = 0.0
                for k, v in self.init_exp.items():
                    if k in disk_tensors:
                        ref = disk_tensors[k]
                    else:
                        cands = [dk for dk in disk_tensors if dk.endswith(k)]
                        if len(cands) != 1:
                            raise RuntimeError(f"Could not uniquely match restored expert key {k} in disk file")
                        ref = disk_tensors[cands[0]]
                    max_exp_diff = max(max_exp_diff, float((v - ref).abs().max().item()))

                if max_attn_diff > 1e-3 or max_exp_diff > 1e-3:
                    raise RuntimeError(
                        f"Warm-start post-load value mismatch! max_attn_diff={max_attn_diff}, max_exp_diff={max_exp_diff}"
                    )
                print(
                    f"[MLR AUDIT] Warm-start VERIFIED: 240 attn (scale={self.attn_scale}, max_diff={max_attn_diff:.2e}) "
                    f"+ 96 expert (scale={self.exp_scale}, max_diff={max_exp_diff:.2e}); fresh AdamW ready!",
                    flush=True,
                )
            if dist.is_initialized():
                dist.barrier()
        else:
            self.init_attn, self.init_exp, self.attn_scale, self.exp_scale = _gather_all_lora_cpu(model)

    def _log_ba_norms(self, model: torch.nn.Module, step: int, output_dir: str) -> None:
        curr_attn, curr_exp, attn_scale, exp_scale = _gather_all_lora_cpu(model)
        if is_global_main_process() and self.init_attn and self.init_exp:
            norms = _compute_ba_delta_norms(
                self.init_attn, curr_attn, attn_scale, self.init_exp, curr_exp, exp_scale
            )
            norms["step"] = int(step)
            print(f"[MLR AUDIT BA_DELTA step={step}] {json.dumps(norms)}", flush=True)
            out_path = Path(output_dir) / f"ba_delta_step_{step}.json"
            out_path.write_text(json.dumps(norms, indent=2), encoding="utf-8")

    def on_step_end(self, args, state, control, model=None, **kwargs):
        # Emit per-step separated group NLL audit across ranks
        self.trainer_ref._flush_step_group_metrics(state.global_step)

        if torch.cuda.is_available():
            alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
            res_gb = torch.cuda.max_memory_reserved() / (1024**3)
            rank = dist.get_rank() if dist.is_initialized() else 0
            if state.global_step <= 5 or state.global_step % 16 == 0:
                print(
                    f"[MLR AUDIT step={state.global_step} rank={rank}] peak_alloc={alloc_gb:.2f}GiB peak_res={res_gb:.2f}GiB",
                    flush=True,
                )

        if self.stop_after_steps is not None and state.global_step >= self.stop_after_steps:
            control.should_evaluate = True
            control.should_save = True
            control.should_training_stop = True
        return control

    def on_save(self, args, state, control, model=None, **kwargs):
        if model is not None:
            now_sha = base_sft._router_fingerprint(model)
            if self.initial_router_sha is not None and now_sha != self.initial_router_sha:
                raise RuntimeError(f"Router weights mutated at step {state.global_step}!")
            self._log_ba_norms(model, state.global_step, args.output_dir)

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if model is not None:
            now_sha = base_sft._router_fingerprint(model)
            if self.initial_router_sha is not None and now_sha != self.initial_router_sha:
                raise RuntimeError("Router weights mutated during training!")
            if is_global_main_process():
                print(f"[MLR AUDIT] Router immobility VERIFIED: {now_sha[:16]}", flush=True)
            self._log_ba_norms(model, state.global_step, args.output_dir)


class Inkling2ChronologicalMLRTrainer(DistributedSFTTrainer):
    """Exact-context step-boundary chronological MLR trainer over Halo EP=1 FSDP2."""

    def __init__(self, *args, **kwargs):
        eval_ds = kwargs.get("eval_dataset")
        if eval_ds is not None and hasattr(eval_ds, "column_names") and "pack_id" not in eval_ds.column_names:
            kwargs["eval_dataset"] = eval_ds.add_column("pack_id", list(range(len(eval_ds))))
        if "data_collator" in kwargs and kwargs["data_collator"] is not None:
            kwargs["data_collator"] = _MLRMetadataCollatorWrapper(kwargs["data_collator"])

        sft_args = kwargs.get("args")
        if sft_args is not None:
            sft_args.prediction_loss_only = True
            sft_args.remove_unused_columns = False

        super().__init__(*args, **kwargs)
        # Keep HF from dividing loss by gradient_accumulation_steps (we apply exact precomputed global scales!)
        self.model_accepts_loss_kwargs = True
        self._ce_chunk_size = base_sft._GLOBAL_CE_CHUNK_SIZE
        self._eval_pack_records: list[tuple[int, float, int, int]] = []
        self._expected_eval_packs = len(self.eval_dataset) if self.eval_dataset is not None else 0
        self._micro_in_step = 0
        self._step_group_stats: dict[int, list[float]] = {
            GROUP_REPLAY: [0.0, 0.0, 0.0],  # [nll_sum, correct_sum, n_toks]
            GROUP_ANCHOR_AUTOFIT: [0.0, 0.0, 0.0],
            GROUP_ANCHOR_STANDALONE: [0.0, 0.0, 0.0],
        }
        self._seen_steps_order: list[int] = []

        self.add_callback(
            _MLRWarmStartAndAuditCallback(
                init_adapter_dir=_GLOBAL_INIT_ADAPTER_DIR,
                expected_init_sha256=_GLOBAL_EXPECTED_INIT_SHA256,
                stop_after_steps=_GLOBAL_STOP_AFTER_STEPS,
                trainer_ref=self,
            )
        )

    def get_train_dataloader(self) -> DataLoader:
        if not _GLOBAL_CHRONOLOGICAL_STRICT:
            return super().get_train_dataloader()

        if self.train_dataset is None:
            raise ValueError("Training requires train_dataset")
        dp_size, dp_rank = self.dp_shard_geometry()
        total_len = len(self.train_dataset)
        if total_len % dp_size != 0:
            raise RuntimeError(f"Chronological dataset len {total_len} not divisible by dp_size={dp_size}")
        my_indices = list(range(dp_rank, total_len, dp_size))
        subset = Subset(self.train_dataset, my_indices)
        dl = DataLoader(
            subset,
            batch_size=self.args.per_device_train_batch_size,
            shuffle=False,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            drop_last=False,
        )
        # num_processes=1 => accelerate handles device placement ONLY, ZERO re-sharding & ZERO shuffling!
        return self._prepare_dataloader(dl, num_processes=1, process_index=0)

    def _flush_step_group_metrics(self, global_step: int) -> None:
        vec = torch.tensor(
            [
                self._step_group_stats[GROUP_REPLAY][0],
                self._step_group_stats[GROUP_REPLAY][1],
                self._step_group_stats[GROUP_REPLAY][2],
                self._step_group_stats[GROUP_ANCHOR_AUTOFIT][0],
                self._step_group_stats[GROUP_ANCHOR_AUTOFIT][1],
                self._step_group_stats[GROUP_ANCHOR_AUTOFIT][2],
                self._step_group_stats[GROUP_ANCHOR_STANDALONE][0],
                self._step_group_stats[GROUP_ANCHOR_STANDALONE][1],
                self._step_group_stats[GROUP_ANCHOR_STANDALONE][2],
            ],
            dtype=torch.float64,
            device=self.accelerator.device,
        )
        if dist.is_initialized():
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        v = vec.tolist()
        for g in self._step_group_stats:
            self._step_group_stats[g] = [0.0, 0.0, 0.0]

        if is_global_main_process():
            rep_nll = v[0] / max(1.0, v[2])
            rep_acc = v[1] / max(1.0, v[2])
            af_nll = v[3] / max(1.0, v[5]) if v[5] > 0 else float("nan")
            sa_nll = v[6] / max(1.0, v[8]) if v[8] > 0 else float("nan")
            if global_step <= 8 or global_step % 8 == 0:
                print(
                    f"[MLR STEP {global_step:3d}] replay_nll={rep_nll:.4f} (acc={rep_acc:.4f}, toks={int(v[2])}) "
                    f"af_nll={af_nll:.4f} (toks={int(v[5])}) sa_nll={sa_nll:.4f} (toks={int(v[8])})",
                    flush=True,
                )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        pack_ids = inputs.pop("_pack_id", None)
        mlr_step = inputs.pop("_mlr_step", None)
        mlr_rank = inputs.pop("_mlr_rank", None)
        mlr_micro = inputs.pop("_mlr_micro", None)
        mlr_group = inputs.pop("_mlr_group", None)
        mlr_loss_scale = inputs.pop("_mlr_loss_scale", None)

        inputs["use_cache"] = False
        labels = inputs.get("labels")
        if labels is None:
            raise ValueError("Inkling2ChronologicalMLRTrainer requires 'labels' in batch.")

        if model.training and _GLOBAL_CHRONOLOGICAL_STRICT:
            if mlr_step is None or mlr_rank is None or mlr_micro is None or mlr_loss_scale is None:
                raise RuntimeError("Missing required MLR chronological metadata in training batch!")
            my_rank = dist.get_rank() if dist.is_initialized() else 0
            got_step = int(mlr_step.item())
            got_rank = int(mlr_rank.item())
            got_micro = int(mlr_micro.item())
            expected_step = int(self.state.global_step) + 1
            if got_rank != my_rank:
                raise RuntimeError(f"Chronological rank mismatch: expected rank={my_rank}, got {got_rank}")
            if got_step != expected_step:
                raise RuntimeError(
                    f"Chronological step boundary violation! expected step={expected_step}, got step={got_step}"
                )
            if got_micro != self._micro_in_step:
                raise RuntimeError(
                    f"Chronological microbatch mismatch at step {got_step}: expected micro={self._micro_in_step}, got {got_micro}"
                )
            self._micro_in_step = (self._micro_in_step + 1) % int(self.args.gradient_accumulation_steps)
            if num_items_in_batch is None:
                raise RuntimeError("num_items_in_batch is None! HF would divide by gradient_accumulation_steps!")

        ctx = {"chunk_size": self._ce_chunk_size}
        base_sft._CHUNK_CTX.state = ctx
        try:
            outputs = model(**inputs)
        finally:
            base_sft._CHUNK_CTX.state = None

        nll_sum = outputs.loss
        n_valid = int(ctx["n_valid_tokens"])
        correct_sum = int(ctx["correct_sum"])
        nll_det = float(ctx["nll_sum_detached"])

        if model.training:
            world_size = max(1, int(self.args.world_size))
            scale = float(mlr_loss_scale.item())
            grp = int(mlr_group.item()) if mlr_group is not None else GROUP_REPLAY

            if scale == 0.0:
                if n_valid != 0:
                    raise RuntimeError(f"Dummy pack has scale=0.0 but n_valid={n_valid} > 0!")
                loss = nll_sum * 0.0
            else:
                if n_valid <= 0:
                    raise RuntimeError(f"Non-dummy pack (grp={grp}, scale={scale}) has n_valid=0!")
                loss = nll_sum * (float(world_size) * scale)
                if grp in self._step_group_stats:
                    self._step_group_stats[grp][0] += nll_det
                    self._step_group_stats[grp][1] += float(correct_sum)
                    self._step_group_stats[grp][2] += float(n_valid)

            self._loss_metrics["train"].fraction(
                "mean_token_accuracy",
                torch.tensor(correct_sum, device=nll_sum.device),
                torch.tensor(max(1, n_valid), device=nll_sum.device) if n_valid > 0 else torch.tensor(0, device=nll_sum.device),
            )
            self._loss_metrics["train"].sum(
                "attended_tokens", torch.tensor(int(inputs["input_ids"].numel()), device=nll_sum.device)
            )
        else:
            if pack_ids is not None:
                if int(pack_ids.numel()) != 1:
                    raise RuntimeError(f"Expected per_device_eval_batch_size=1, got {pack_ids.shape}")
                pid = int(pack_ids[0].item())
                self._eval_pack_records.append((pid, nll_det, correct_sum, n_valid))
            loss = nll_sum / max(1, n_valid)
            self._loss_metrics["eval"].fraction(
                "mean_token_accuracy",
                torch.tensor(correct_sum, device=nll_sum.device),
                torch.tensor(n_valid, device=nll_sum.device),
            )
            self._loss_metrics["eval"].sum("attended_tokens", torch.zeros((), dtype=torch.long, device=nll_sum.device))

        return (loss, outputs) if return_outputs else loss

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
        self._eval_pack_records = []
        metrics = super().evaluate(
            eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix
        )
        local_records = list(self._eval_pack_records)
        if dist.is_initialized():
            gathered: list[list[tuple[int, float, int, int]]] = [None] * dist.get_world_size()  # type: ignore[list-item]
            dist.all_gather_object(gathered, local_records)
            all_records = [rec for rank_recs in gathered for rec in rank_recs]
        else:
            all_records = local_records

        if self._expected_eval_packs > 0 and all_records:
            exact = base_sft.deduplicate_eval_pack_records(all_records, self._expected_eval_packs)
            metrics[f"{metric_key_prefix}_exact_nll"] = exact["eval_exact_nll"]
            metrics[f"{metric_key_prefix}_exact_token_accuracy"] = exact["eval_exact_token_accuracy"]
            metrics[f"{metric_key_prefix}_unique_packs"] = exact["eval_unique_packs"]
            metrics[f"{metric_key_prefix}_unique_tokens"] = exact["eval_unique_tokens"]
            if is_global_main_process():
                print(f"[MLR EXACT UNIQUE EVAL step={self.state.global_step}] {json.dumps(exact)}", flush=True)
                out_file = Path(self.args.output_dir) / f"eval_exact_step_{self.state.global_step}.json"
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(json.dumps(exact, indent=2), encoding="utf-8")
        return metrics


def main() -> None:
    global _GLOBAL_INIT_ADAPTER_DIR, _GLOBAL_EXPECTED_INIT_SHA256, _GLOBAL_CHRONOLOGICAL_STRICT, _GLOBAL_STOP_AFTER_STEPS

    clean_argv = [sys.argv[0]]
    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg == "--init-adapter-dir":
            _GLOBAL_INIT_ADAPTER_DIR = sys.argv[i + 1]
            i += 2
        elif arg.startswith("--init-adapter-dir="):
            _GLOBAL_INIT_ADAPTER_DIR = arg.split("=", 1)[1]
            i += 1
        elif arg == "--expected-init-adapter-sha256":
            _GLOBAL_EXPECTED_INIT_SHA256 = sys.argv[i + 1]
            i += 2
        elif arg.startswith("--expected-init-adapter-sha256="):
            _GLOBAL_EXPECTED_INIT_SHA256 = arg.split("=", 1)[1]
            i += 1
        elif arg == "--stop-after-steps":
            _GLOBAL_STOP_AFTER_STEPS = int(sys.argv[i + 1])
            i += 2
        elif arg.startswith("--stop-after-steps="):
            _GLOBAL_STOP_AFTER_STEPS = int(arg.split("=", 1)[1])
            i += 1
        elif arg == "--ce-chunk-size":
            base_sft._GLOBAL_CE_CHUNK_SIZE = int(sys.argv[i + 1])
            i += 2
        elif arg.startswith("--ce-chunk-size="):
            base_sft._GLOBAL_CE_CHUNK_SIZE = int(arg.split("=", 1)[1])
            i += 1
        elif arg == "--moe-token-chunk":
            base_sft._GLOBAL_MOE_TOKEN_CHUNK = int(sys.argv[i + 1])
            i += 2
        elif arg.startswith("--moe-token-chunk="):
            base_sft._GLOBAL_MOE_TOKEN_CHUNK = int(arg.split("=", 1)[1])
            i += 1
        elif arg == "--no-chronological-strict":
            _GLOBAL_CHRONOLOGICAL_STRICT = False
            i += 1
        else:
            clean_argv.append(arg)
            i += 1
    sys.argv = clean_argv

    # Install chunked softcapped CE + token-chunked EP=1 MoE hooks and subclass Halo's SFT trainer
    Inkling2LoopForConditionalGeneration.forward = base_sft._patched_inkling2_loop_forward
    EPExpertComputeMixin._compute_experts = base_sft._chunked_compute_experts
    import scripts.training.sft as halo_sft
    from halo.entrypoints.script import with_distributed_teardown

    halo_sft.DistributedSFTTrainer = Inkling2ChronologicalMLRTrainer
    with_distributed_teardown(halo_sft.main)()


if __name__ == "__main__":
    main()
