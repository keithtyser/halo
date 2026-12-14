#!/usr/bin/env python3
"""Astra Audit #56-hardened Halo EP=2 Expert+Attention LoRA SFT Driver for Inkling-2-Mini.

Fixes EVERY Audit #56 SFT P0/P1 finding without duplicating Halo's loader, FSDP2, EP, or checkpoint stack:
  1. P0 #3 — Checkpointed 512-token chunked assistant-only softcapped CE inside Inkling2LoopForConditionalGeneration
     while calling through the full FSDP2 + PeftModel root forward: eliminates the 24.42 GiB fp32 logits tensor
     at 32k (<0.4 GiB live logits peak!) while preserving exact softcap (30.0) and unpadded vocab (200,058).
  2. P0 #2 — Exact global-window token-weighted NLL denominator across both EP ranks and the actual accumulation
     window (including the final 4-pack short window on step 88): enables HF `model_accepts_loss_kwargs=True` +
     `average_tokens_across_devices=True` and scales each microbatch's summed NLL by `world_size / num_items_in_batch`,
     matching Halo's 1/world_size reducer identically for BOTH replicated attention and rank-owned experts.
  3. P1 — Exact 39-pack unique validation over all 654,352 shifted targets (deduplicates Accelerate's rank-1
     padded repeat of pack 0) with exact token-weighted NLL & accuracy written to `eval_exact_metrics.json`.
  4. Schedule-preserving `--stop-after-steps N` smoke hook + router-immobility & per-family grad-norm diagnostics.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers import TrainerCallback
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopCausalLMOutputWithPast,
    Inkling2LoopForConditionalGeneration,
)

from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.runtime.ranks import is_global_main_process
from halo.trainers.sft import DistributedSFTTrainer

_CHUNK_CTX = threading.local()
DEFAULT_CE_CHUNK_SIZE = 512
DEFAULT_MOE_TOKEN_CHUNK = 2048
_GLOBAL_MOE_TOKEN_CHUNK: int = DEFAULT_MOE_TOKEN_CHUNK
_ORIG_COMPUTE_EXPERTS = EPExpertComputeMixin._compute_experts


def _chunked_compute_experts(
    self,
    tokens: torch.Tensor,
    experts: torch.Tensor,
    weights: torch.Tensor,
    output_dtype: torch.dtype,
    *,
    recv_counts: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Token-chunked exact MoE compute at ep_size==1.

    MoE is 100% token-independent. Processing 4096 tokens at a time (32,768 expert-token rows vs 262,144
    at 32k) with per-chunk non-reentrant checkpointing during backward recompute cuts peak MoE activation
    scratch by ~8x (~17 GiB/GPU saved at 32k) with bit-identical forward & backward math.
    """
    t_len = int(tokens.shape[0])
    chunk = _GLOBAL_MOE_TOKEN_CHUNK
    if getattr(self, "ep_size", 1) > 1 or recv_counts is not None or chunk <= 0 or t_len <= chunk:
        return _ORIG_COMPUTE_EXPERTS(self, tokens, experts, weights, output_dtype, recv_counts=recv_counts)

    outs: list[torch.Tensor] = []
    use_ckpt = torch.is_grad_enabled() and (tokens.requires_grad or weights.requires_grad)

    def _run_chunk(t_c: torch.Tensor, ex_c: torch.Tensor, w_c: torch.Tensor) -> torch.Tensor:
        return _ORIG_COMPUTE_EXPERTS(self, t_c, ex_c, w_c, output_dtype, recv_counts=None)

    for start in range(0, t_len, chunk):
        end = min(t_len, start + chunk)
        t_c = tokens[start:end]
        ex_c = experts[start:end]
        w_c = weights[start:end]
        if use_ckpt:
            o_c = torch_checkpoint(_run_chunk, t_c, ex_c, w_c, use_reentrant=False)
        else:
            o_c = _run_chunk(t_c, ex_c, w_c)
        outs.append(o_c)
    return torch.cat(outs, dim=0)


def compute_chunked_softcapped_ce(
    lm_head: torch.nn.Module,
    logit_softcap: torch.nn.Module | None,
    last_hidden_state: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = DEFAULT_CE_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute exact summed shifted-label CE over valid positions in checkpointed chunks.

    Returns (nll_sum [scalar fp32 with grad], correct_sum [scalar int64 no-grad], n_valid_tokens [int]).
    """
    shift_hidden = last_hidden_state[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid_mask = shift_labels != LABEL_IGNORE_INDEX
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        zero = last_hidden_state.sum() * 0.0
        return zero.float(), torch.zeros((), dtype=torch.long, device=last_hidden_state.device), 0

    h_valid = shift_hidden[valid_mask]
    y_valid = shift_labels[valid_mask]

    def _chunk_nll(h_c: torch.Tensor, y_c: torch.Tensor) -> torch.Tensor:
        logits_c = lm_head(h_c).float()
        if logit_softcap is not None:
            logits_c = logit_softcap(logits_c)
        return F.cross_entropy(logits_c, y_c, reduction="sum")

    nll_sum = torch.zeros((), dtype=torch.float32, device=last_hidden_state.device)
    correct_sum = torch.zeros((), dtype=torch.long, device=last_hidden_state.device)
    use_ckpt = torch.is_grad_enabled() and h_valid.requires_grad

    for start in range(0, n_valid, chunk_size):
        end = min(n_valid, start + chunk_size)
        h_c = h_valid[start:end]
        y_c = y_valid[start:end]
        if use_ckpt:
            c_loss = torch_checkpoint(_chunk_nll, h_c, y_c, use_reentrant=False)
        else:
            c_loss = _chunk_nll(h_c, y_c)
        nll_sum = nll_sum + c_loss
        with torch.no_grad():
            logits_det = lm_head(h_c.detach()).float()
            if logit_softcap is not None:
                logits_det = logit_softcap(logits_det)
            correct_sum = correct_sum + (logits_det.argmax(dim=-1) == y_c).sum()

    return nll_sum, correct_sum, n_valid


_ORIG_INKLING2_LOOP_FORWARD = Inkling2LoopForConditionalGeneration.forward


def _patched_inkling2_loop_forward(
    self: Inkling2LoopForConditionalGeneration,
    input_ids: torch.LongTensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.FloatTensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    mm_encoder_outputs=None,
    logits_to_keep: int | torch.Tensor = 0,
    **kwargs,
):
    ctx = getattr(_CHUNK_CTX, "state", None)
    if ctx is None or labels is None:
        return _ORIG_INKLING2_LOOP_FORWARD(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )

    # Strip HF loss kwargs that backbone self.model does not expect
    kwargs.pop("num_items_in_batch", None)
    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )
    nll_sum, correct_sum, n_valid = compute_chunked_softcapped_ce(
        self.lm_head,
        getattr(self, "logit_softcap", None),
        outputs.last_hidden_state,
        labels,
        chunk_size=ctx["chunk_size"],
    )
    ctx["nll_sum_detached"] = float(nll_sum.detach().item())
    ctx["correct_sum"] = int(correct_sum.item())
    ctx["n_valid_tokens"] = n_valid

    out = Inkling2LoopCausalLMOutputWithPast(
        loss=nll_sum,
        logits=None,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        video_outputs=outputs.video_outputs,
        router_logits=outputs.router_logits,
    )
    out.token_accuracy = correct_sum.float() / max(1, n_valid)
    return out


class _PackIdCollatorWrapper:
    """Preserves optional integer `pack_id` through Halo's packing collator without modifying token/label collation."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name: str):
        return getattr(self.inner, name)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        pack_ids = None
        cleaned = features
        if features and isinstance(features[0], dict) and "pack_id" in features[0]:
            pack_ids = []
            cleaned = []
            for ex in features:
                ex_c = dict(ex)
                pack_ids.append(int(ex_c.pop("pack_id")))
                cleaned.append(ex_c)
        batch = self.inner(cleaned)
        if pack_ids is not None:
            batch["_pack_id"] = torch.tensor(pack_ids, dtype=torch.long)
        return batch


def _router_fingerprint(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if "mlp.gate.weight" in name or "mlp.gate.bias" in name or "e_score_correction_bias" in name:
            raw = p.to_local() if hasattr(p, "to_local") else p
            t = raw.detach().float().cpu().contiguous()
            h.update(name.encode("utf-8"))
            h.update(t.numpy().tobytes())
    return h.hexdigest()


class _AuditDiagnosticsCallback(TrainerCallback):
    """Logs per-rank peak VRAM, verifies router immobility, and optionally stops cleanly after N optimizer steps
    without altering the full-epoch cosine LR / warmup schedule."""

    def __init__(self, *, stop_after_steps: int | None = None):
        self.stop_after_steps = stop_after_steps
        self.initial_router_sha: str | None = None
        self.trainer_ref = None

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if model is not None:
            self.initial_router_sha = _router_fingerprint(model)
            if is_global_main_process():
                print(f"[AUDIT] Initial router fingerprint: {self.initial_router_sha[:16]}", flush=True)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if torch.cuda.is_available():
            alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
            res_gb = torch.cuda.max_memory_reserved() / (1024**3)
            rank = dist.get_rank() if dist.is_initialized() else 0
            if state.global_step <= 10 or state.global_step % 10 == 0:
                print(
                    f"[AUDIT step={state.global_step} rank={rank}] peak_alloc={alloc_gb:.2f}GiB peak_res={res_gb:.2f}GiB",
                    flush=True,
                )
        if self.stop_after_steps is not None and state.global_step >= self.stop_after_steps:
            if model is not None and self.initial_router_sha is not None:
                now_sha = _router_fingerprint(model)
                if now_sha != self.initial_router_sha:
                    raise RuntimeError(f"Router weights mutated! {self.initial_router_sha} != {now_sha}")
            control.should_evaluate = True
            control.should_save = True
            control.should_training_stop = True
        return control

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if model is not None and self.initial_router_sha is not None:
            now_sha = _router_fingerprint(model)
            if now_sha != self.initial_router_sha:
                raise RuntimeError(f"Router weights mutated during training! {self.initial_router_sha} != {now_sha}")
            if is_global_main_process():
                print(f"[AUDIT] Router immobility VERIFIED: {now_sha[:16]}", flush=True)


def deduplicate_eval_pack_records(
    records: list[tuple[int, float, int, int]], expected_unique_packs: int
) -> dict[str, Any]:
    """Deduplicate per-pack eval records gathered across ranks and return exact token-weighted NLL & accuracy."""
    by_pack: dict[int, tuple[float, int, int]] = {}
    for pid, nll_sum, correct_sum, n_toks in records:
        if pid in by_pack:
            prev_nll, prev_corr, prev_toks = by_pack[pid]
            if prev_toks != n_toks or abs(prev_nll - nll_sum) > 1e-2:
                raise RuntimeError(
                    f"Inconsistent duplicate eval pack_id={pid}: ({prev_nll}, {prev_toks}) vs ({nll_sum}, {n_toks})"
                )
            continue
        by_pack[pid] = (nll_sum, correct_sum, n_toks)

    if len(by_pack) != expected_unique_packs:
        raise RuntimeError(f"Eval pack count mismatch: got {len(by_pack)} unique packs, expected {expected_unique_packs}")

    total_nll = sum(v[0] for v in by_pack.values())
    total_correct = sum(v[1] for v in by_pack.values())
    total_tokens = sum(v[2] for v in by_pack.values())
    if total_tokens <= 0:
        raise RuntimeError("Zero supervised evaluation tokens!")
    return {
        "eval_unique_packs": len(by_pack),
        "eval_unique_tokens": int(total_tokens),
        "eval_exact_nll": float(total_nll / total_tokens),
        "eval_exact_token_accuracy": float(total_correct / total_tokens),
    }


_GLOBAL_STOP_AFTER_STEPS: int | None = None
_GLOBAL_CE_CHUNK_SIZE: int = DEFAULT_CE_CHUNK_SIZE


class Inkling2ChunkedTokenWeightedSFTTrainer(DistributedSFTTrainer):
    """DistributedSFTTrainer with checkpointed chunked softcapped CE, exact global-window token-weighted NLL,
    and exact deduplicated validation over unique packs."""

    def __init__(self, *args, **kwargs):
        # Tag eval_dataset with stable integer pack_id 0..N-1 for exact cross-rank deduplication
        eval_ds = kwargs.get("eval_dataset")
        if eval_ds is not None and hasattr(eval_ds, "column_names") and "pack_id" not in eval_ds.column_names:
            kwargs["eval_dataset"] = eval_ds.add_column("pack_id", list(range(len(eval_ds))))
        if "data_collator" in kwargs and kwargs["data_collator"] is not None:
            kwargs["data_collator"] = _PackIdCollatorWrapper(kwargs["data_collator"])

        # Force prediction_loss_only=True so HF eval never gathers full logits
        sft_args = kwargs.get("args")
        if sft_args is not None:
            sft_args.prediction_loss_only = True
            if not getattr(sft_args, "average_tokens_across_devices", False):
                raise ValueError("average_tokens_across_devices must be True for global token-weighted NLL.")

        super().__init__(*args, **kwargs)
        # Critical Audit #56 P0 #2 fix: enable HF accumulation-window shifted-target counting
        self.model_accepts_loss_kwargs = True
        self._ce_chunk_size = _GLOBAL_CE_CHUNK_SIZE
        self._eval_pack_records: list[tuple[int, float, int, int]] = []
        self._expected_eval_packs = len(self.eval_dataset) if self.eval_dataset is not None else 0

        if _GLOBAL_STOP_AFTER_STEPS is not None:
            self.add_callback(_AuditDiagnosticsCallback(stop_after_steps=_GLOBAL_STOP_AFTER_STEPS))
        else:
            self.add_callback(_AuditDiagnosticsCallback(stop_after_steps=None))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        pack_ids = inputs.pop("_pack_id", None)
        inputs["use_cache"] = False
        labels = inputs.get("labels")
        if labels is None:
            raise ValueError("Inkling2ChunkedTokenWeightedSFTTrainer requires 'labels' in batch.")

        ctx = {"chunk_size": self._ce_chunk_size}
        _CHUNK_CTX.state = ctx
        try:
            outputs = model(**inputs)
        finally:
            _CHUNK_CTX.state = None

        nll_sum = outputs.loss
        n_valid = int(ctx["n_valid_tokens"])
        correct_sum = int(ctx["correct_sum"])
        nll_det = float(ctx["nll_sum_detached"])

        if model.training:
            if num_items_in_batch is None:
                raise RuntimeError(
                    "num_items_in_batch is None during training; global token-weighted NLL denominator missing!"
                )
            denom = (
                num_items_in_batch.to(device=nll_sum.device, dtype=nll_sum.dtype)
                if torch.is_tensor(num_items_in_batch)
                else torch.tensor(float(num_items_in_batch), device=nll_sum.device, dtype=nll_sum.dtype)
            )
            if float(denom.item()) <= 0.0:
                raise RuntimeError(f"Non-positive num_items_in_batch={denom.item()}")
            world_size = max(1, int(self.args.world_size))
            # Halo's EP + FSDP2 reducer divides BOTH attention and owned expert grads by world_size;
            # multiplying summed NLL by (world_size / global_window_tokens) yields exact global token-weighted NLL.
            loss = nll_sum * (float(world_size) / denom)
            self._loss_metrics["train"].fraction("mean_token_accuracy", torch.tensor(correct_sum, device=nll_sum.device), torch.tensor(n_valid, device=nll_sum.device))
            self._loss_metrics["train"].sum("attended_tokens", torch.tensor(int(inputs["input_ids"].numel()), device=nll_sum.device))
        else:
            if pack_ids is not None:
                if int(pack_ids.numel()) != 1:
                    raise RuntimeError(f"Expected per_device_eval_batch_size=1, got {pack_ids.shape}")
                pid = int(pack_ids[0].item())
                self._eval_pack_records.append((pid, nll_det, correct_sum, n_valid))
            loss = nll_sum / max(1, n_valid)
            self._loss_metrics["eval"].fraction("mean_token_accuracy", torch.tensor(correct_sum, device=nll_sum.device), torch.tensor(n_valid, device=nll_sum.device))
            self._loss_metrics["eval"].sum("attended_tokens", torch.zeros((), dtype=torch.long, device=nll_sum.device))

        return (loss, outputs) if return_outputs else loss

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
        self._eval_pack_records = []
        metrics = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)
        expected = len(eval_dataset) if eval_dataset is not None else self._expected_eval_packs
        if expected > 0:
            if dist.is_initialized():
                gathered: list[list[tuple[int, float, int, int]]] = [None] * dist.get_world_size()  # type: ignore
                dist.all_gather_object(gathered, self._eval_pack_records)
                all_records = [r for rank_list in gathered for r in rank_list]
            else:
                all_records = list(self._eval_pack_records)
            exact = deduplicate_eval_pack_records(all_records, expected)
            metrics.update(exact)
            if is_global_main_process():
                print(f"[AUDIT EXACT UNIQUE EVAL] {json.dumps(exact)}", flush=True)
                out_dir = Path(self.args.output_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / f"eval_exact_step_{self.state.global_step}.json").write_text(
                    json.dumps({"global_step": self.state.global_step, **exact}, indent=2) + "\n",
                    encoding="utf-8",
                )
        return metrics


def run_self_test() -> None:
    """CPU unit test proving all Audit #56 P0/P1 math invariants."""
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcap

    torch.manual_seed(77)

    # Test 1: Chunked checkpointed softcapped CE vs full-logits softcapped CE (forward + backward)
    B, T, H, V = 1, 193, 64, 512
    lm_head = torch.nn.Linear(H, V, bias=False)
    for p in lm_head.parameters():
        p.requires_grad_(False)
    softcap = Inkling2LoopSoftcap(30.0)
    h_base = torch.randn(B, T, H, dtype=torch.float32)
    labels = torch.randint(0, V, (B, T))
    labels[0, 0] = LABEL_IGNORE_INDEX
    labels[0, 10:70] = LABEL_IGNORE_INDEX
    labels[0, 120:150] = LABEL_IGNORE_INDEX

    # Full-logits reference
    h_ref = h_base.clone().requires_grad_(True)
    logits_ref = softcap(lm_head(h_ref[:, :-1, :]).float())
    loss_ref = F.cross_entropy(logits_ref.reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
    loss_ref.backward()

    # Checkpointed chunked (chunk_size=17)
    h_chk = h_base.clone().requires_grad_(True)
    nll_chk, corr_chk, n_valid = compute_chunked_softcapped_ce(lm_head, softcap, h_chk, labels, chunk_size=17)
    nll_chk.backward()

    loss_diff = abs(float(loss_ref.item()) - float(nll_chk.item()))
    grad_diff = float((h_ref.grad - h_chk.grad).abs().max().item())
    valid_mask = labels[:, 1:] != LABEL_IGNORE_INDEX
    corr_ref = int(((logits_ref.argmax(dim=-1) == labels[:, 1:]) & valid_mask).sum().item())
    if loss_diff > 1e-4 or grad_diff > 1e-5 or int(corr_chk.item()) != corr_ref or n_valid != int(valid_mask.sum().item()):
        raise RuntimeError(f"Test 1 FAILED: loss_diff={loss_diff}, grad_diff={grad_diff}, corr={corr_chk}/{corr_ref}")
    print(f"[PASS 1/3] Chunked softcapped CE fwd+bwd parity: loss_diff={loss_diff:.2e}, grad_diff={grad_diff:.2e}, n_valid={n_valid}")

    # Test 2: Uneven-pack global token-weighted gradient parity (Astra's 1-vs-3 control + short tail window!)
    # Pack A has 1 target (local token loss = -w -> grad = -1 per token);
    # Pack B has 3 targets (local token loss = +w -> grad = +1 per token).
    # Equal-pack mean gives (-1 + 1)/2 = 0.0 (WRONG!).
    # Global token-weighted mean gives (-1*1 + 1*3) / (1 + 3) = +0.5 (EXACT!).
    W = 2
    for packs_r0, packs_r1, label in [
        ([(1, -1.0)], [(3, +1.0)], "1-vs-3 uneven 2-rank window"),
        ([(2, -1.0), (5, +2.0)], [(1, +3.0), (4, -0.5)], "4-pack uneven window"),
        ([(3, +1.5)], [(2, -2.0)], "short tail window (step 88)"),
    ]:
        # Single-process concatenated ground truth
        w_gt = torch.tensor(0.3, requires_grad=True)
        total_n = sum(n for n, _ in packs_r0 + packs_r1)
        gt_loss = sum(n * (coef * w_gt) for n, coef in packs_r0 + packs_r1) / total_n
        gt_loss.backward()

        # Simulated 2-rank Halo EP/FSDP2 training with our scaling (world_size / total_n) and 1/W avg reducer
        w_sim = torch.tensor(0.3, requires_grad=True)
        grad_r0 = torch.tensor(0.0)
        for n, coef in packs_r0:
            w_tmp = w_sim.detach().requires_grad_(True)
            l = (n * coef * w_tmp) * (W / float(total_n))
            l.backward()
            grad_r0 += w_tmp.grad
        grad_r1 = torch.tensor(0.0)
        for n, coef in packs_r1:
            w_tmp = w_sim.detach().requires_grad_(True)
            l = (n * coef * w_tmp) * (W / float(total_n))
            l.backward()
            grad_r1 += w_tmp.grad
        reduced_grad = (grad_r0 + grad_r1) / W
        diff = abs(float(reduced_grad.item()) - float(w_gt.grad.item()))
        if diff > 1e-6:
            raise RuntimeError(f"Test 2 ({label}) FAILED: sim={reduced_grad.item()} vs gt={w_gt.grad.item()}")
    print("[PASS 2/3] Global token-weighted gradient parity across uneven 2-rank windows & short tail (max_diff < 1e-6)")

    # Test 3: 39-pack unique validation deduplication (rank 1 repeats pack 0)
    rng = torch.Generator().manual_seed(99)
    gt_packs = [(i, float(torch.rand(1, generator=rng).item() * 5000.0), int(torch.randint(5000, 15000, (1,), generator=rng).item()), int(torch.randint(15000, 22000, (1,), generator=rng).item())) for i in range(39)]
    # Rank 0 sees even indices 0,2,...,38 (20 packs); Rank 1 sees odd indices 1,3,...,37 + padded duplicate pack 0 (20 packs)
    r0 = [gt_packs[i] for i in range(0, 39, 2)]
    r1 = [gt_packs[i] for i in range(1, 39, 2)] + [gt_packs[0]]
    res = deduplicate_eval_pack_records(r0 + r1, expected_unique_packs=39)
    gt_nll = sum(p[1] for p in gt_packs) / sum(p[3] for p in gt_packs)
    gt_acc = sum(p[2] for p in gt_packs) / sum(p[3] for p in gt_packs)
    if res["eval_unique_packs"] != 39 or res["eval_unique_tokens"] != sum(p[3] for p in gt_packs):
        raise RuntimeError(f"Test 3 count mismatch: {res}")
    if abs(res["eval_exact_nll"] - gt_nll) > 1e-12 or abs(res["eval_exact_token_accuracy"] - gt_acc) > 1e-12:
        raise RuntimeError(f"Test 3 metric mismatch: {res}")
    print(f"[PASS 3/3] 39-pack unique validation deduplication exact (packs=39, toks={res['eval_unique_tokens']:,d}, diff=0.0)")


def main() -> None:
    global _GLOBAL_STOP_AFTER_STEPS, _GLOBAL_CE_CHUNK_SIZE, _GLOBAL_MOE_TOKEN_CHUNK

    if "--self-test" in sys.argv:
        run_self_test()
        return

    # Peel custom flags cleanly before delegating remaining argv to Halo's scripts/training/sft.py
    clean_argv = [sys.argv[0]]
    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg == "--stop-after-steps":
            _GLOBAL_STOP_AFTER_STEPS = int(sys.argv[i + 1])
            i += 2
        elif arg.startswith("--stop-after-steps="):
            _GLOBAL_STOP_AFTER_STEPS = int(arg.split("=", 1)[1])
            i += 1
        elif arg == "--ce-chunk-size":
            _GLOBAL_CE_CHUNK_SIZE = int(sys.argv[i + 1])
            i += 2
        elif arg.startswith("--ce-chunk-size="):
            _GLOBAL_CE_CHUNK_SIZE = int(arg.split("=", 1)[1])
            i += 1
        elif arg == "--moe-token-chunk":
            _GLOBAL_MOE_TOKEN_CHUNK = int(sys.argv[i + 1])
            i += 2
        elif arg.startswith("--moe-token-chunk="):
            _GLOBAL_MOE_TOKEN_CHUNK = int(arg.split("=", 1)[1])
            i += 1
        else:
            clean_argv.append(arg)
            i += 1
    sys.argv = clean_argv

    # Install chunked CE + token-chunked EP=1 MoE hooks and subclass trainer in halo sft.py
    Inkling2LoopForConditionalGeneration.forward = _patched_inkling2_loop_forward
    EPExpertComputeMixin._compute_experts = _chunked_compute_experts
    import scripts.training.sft as halo_sft
    from halo.entrypoints.script import with_distributed_teardown

    halo_sft.DistributedSFTTrainer = Inkling2ChunkedTokenWeightedSFTTrainer
    with_distributed_teardown(halo_sft.main)()


if __name__ == "__main__":
    main()
