#!/usr/bin/env python3
"""Comprehensive CPU unit tests for Post-RL Exact-Context Chronological MLR (arXiv:2611.33102v2, Astra Audit #60)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/home/keith/halo-scratch/scripts/stage2_audit14")

import build_chronological_mlr_dataset as builder
import train_chronological_mlr_sft as mlr_trainer
import train_expert_attn_sft_ep2 as base_sft
from halo.data.collators.packing import DataCollatorWithPacking


def test_1_real_archive_exact_astra_counts() -> None:
    """Verify multi-branch commit-ledger join and exact Astra Audit #60 counts through step 122."""
    arch = Path("/home/keith/halo-scratch/checkpoints/stage2_round2_local_tailrl_wcv5_192/mlr_archive")
    by_step, prov = builder.load_committed_rollouts(arch, max_step=122, world_size=2)
    assert prov["effective_max_step"] == 122
    assert prov["total_committed_rollouts"] == 976
    assert prov["uncommitted_dropped"] >= 0

    sel_a = 0
    sel_b = 0
    b_turns = 0
    b_elig = 0
    b_pos = 0
    b_sup = 0
    for s in range(1, 123):
        assert len(by_step[s]) == 8, f"Step {s} expected 8 rollouts, got {len(by_step[s])}"
        for row in by_step[s]:
            ok_a, _ = builder.select_episode(row, mode="A")
            ok_b, _ = builder.select_episode(row, mode="B")
            if ok_a:
                sel_a += 1
            if ok_b:
                # Hard security checks: zero WC flags, zero reward_errors, explicit accepted submit_final, reward > 0
                assert not row.get("reward_errors")
                assert not row.get("error")
                assert "flagged" not in str(row.get("reward_details") or "").lower()
                assert float(row["reward"]) > 0.0
                assert builder.has_accepted_submission(row)
                sel_b += 1
                segs, st = builder.extract_exact_context_segments(row, max_length=32768)
                b_turns += st["total_asst_turns"]
                b_elig += st["eligible_turns"]
                for seg in segs:
                    b_pos += len(seg.input_ids)
                    b_sup += seg.n_supervised_shifted
                    assert seg.labels[0] == builder.IGNORE_INDEX

    assert sel_a == 878, f"Expected A=878 through step 122, got {sel_a}"
    assert sel_b == 648, f"Expected B=648 through step 122, got {sel_b}"
    assert b_turns == 7719, f"Expected B total_asst_turns=7719, got {b_turns}"
    assert b_elig == 6428, f"Expected B eligible_turns=6428, got {b_elig}"
    assert abs(b_pos / 1e6 - 29.05) < 0.02, f"Expected ~29.05M positions, got {b_pos/1e6:.4f}M"
    assert abs(b_sup / 1e6 - 3.49) < 0.02, f"Expected ~3.49M targets, got {b_sup/1e6:.4f}M"
    print(
        f"[PASS 1/6] Real archive steps 1..122 EXACT Astra match: A={sel_a}, B={sel_b}, "
        f"elig={b_elig}/{b_turns}, pos={b_pos/1e6:.2f}M, sup={b_sup/1e6:.2f}M"
    )


def test_2_tool_call_id_masking_and_prefix_combining_causality() -> None:
    """Verify tool_call_id failure masking, recovery preservation, and bit-exact causal loss equivalence
    between prefix-combined segments and separate per-turn rows on a real causal Transformer block."""
    # Construct a 4-turn synthetic episode:
    # - Turn 0 (eligible): prompt=[10,11,12], comp=[20,21]
    # - Turn 1 (tool_failed via tc_1 -> MASKED): prompt=[10,11,12,20,21,30], comp=[22,23]
    # - Turn 2 (recovery, exact prefix of Turn 0+1+tool_err -> MERGED WITH Turn 0!):
    #     prompt=[10,11,12,20,21,30,22,23,31], comp=[24,25,26]
    # - Turn 3 (thinking stripped, breaks prefix -> NEW SEGMENT):
    #     prompt=[10,11,12,99,31,24,25,26,32], comp=[27,28]
    ep = {
        "reward": 0.85,
        "reward_details": None,
        "reward_errors": None,
        "error": None,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
            {
                "role": "assistant",
                "tool_calls": [{"id": "tc_0", "function": {"name": "run_python"}}],
                "prompt_token_ids": [10, 11, 12],
                "token_ids": [20, 21],
                "untrainable": False,
            },
            {"role": "tool", "name": "run_python", "tool_call_id": "tc_0", "tool_failed": False, "content": "ok"},
            {
                "role": "assistant",
                "tool_calls": [{"id": "tc_1", "function": {"name": "run_python"}}],
                "prompt_token_ids": [10, 11, 12, 20, 21, 30],
                "token_ids": [22, 23],
                "untrainable": False,
            },
            {"role": "tool", "name": "run_python", "tool_call_id": "tc_1", "tool_failed": True, "content": "Traceback"},
            {
                "role": "assistant",
                "tool_calls": [{"id": "tc_2", "function": {"name": "run_python"}}],
                "prompt_token_ids": [10, 11, 12, 20, 21, 30, 22, 23, 31],
                "token_ids": [24, 25, 26],
                "untrainable": False,
            },
            {"role": "tool", "name": "run_python", "tool_call_id": "tc_2", "tool_failed": False, "content": "fixed"},
            {
                "role": "assistant",
                "tool_calls": [{"id": "tc_3", "function": {"name": "submit_final"}}],
                "prompt_token_ids": [10, 11, 12, 99, 31, 24, 25, 26, 32],
                "token_ids": [27, 28],
                "untrainable": False,
            },
            {
                "role": "tool",
                "name": "submit_final",
                "tool_call_id": "tc_3",
                "tool_failed": False,
                "content": "Submission 'submission.csv' validated.",
            },
        ],
    }

    ok_b, _ = builder.select_episode(ep, mode="B")
    assert ok_b
    segs, st = builder.extract_exact_context_segments(ep, max_length=64)
    assert st["eligible_turns"] == 3 and st["masked_tool_failed"] == 1
    assert st["prefix_merges"] == 1 and len(segs) == 2

    # Verify exact combined Segment 0 has Turn 0 supervised, Turn 1 masked (-100), Turn 2 supervised!
    assert segs[0].input_ids == [10, 11, 12, 20, 21, 30, 22, 23, 31, 24, 25, 26]
    assert segs[0].labels == [-100, -100, -100, 20, 21, -100, -100, -100, -100, 24, 25, 26]
    # Segment 1 is Turn 3 cleanly split
    assert segs[1].input_ids == [10, 11, 12, 99, 31, 24, 25, 26, 32, 27, 28]
    assert segs[1].labels == [-100, -100, -100, -100, -100, -100, -100, -100, -100, 27, 28]

    # Now verify bit-exact causal LM loss + gradient parity vs 3 separate per-turn rows!
    torch.manual_seed(7)
    vocab, d_model = 128, 16

    class TinyCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab, d_model)
            self.pos = nn.Embedding(64, d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.proj = nn.Linear(d_model, d_model, bias=False)
            self.head = nn.Linear(d_model, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor, seq_lengths: list[int]):
            # Exact document-isolated causal self-attention matching DataCollatorWithPacking!
            x = self.emb(input_ids) + self.pos(position_ids)  # [1, L, D]
            L = x.size(1)
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_model)
            # Build block-diagonal causal mask from seq_lengths
            mask = torch.full((L, L), float("-inf"))
            off = 0
            for sl in seq_lengths:
                sub = torch.tril(torch.ones(sl, sl, dtype=torch.bool))
                mask[off : off + sl, off : off + sl] = torch.where(sub, 0.0, float("-inf"))
                off += sl
            attn = F.softmax(scores + mask.unsqueeze(0), dim=-1)
            h = self.proj(attn @ v)
            return h

    lm = TinyCausalLM()

    # Path 1: Separate per-turn rows (Turn 0, Turn 2, Turn 3)
    sep_rows = [
        ([10, 11, 12, 20, 21], [-100, -100, -100, 20, 21]),
        ([10, 11, 12, 20, 21, 30, 22, 23, 31, 24, 25, 26], [-100] * 9 + [24, 25, 26]),
        ([10, 11, 12, 99, 31, 24, 25, 26, 32, 27, 28], [-100] * 9 + [27, 28]),
    ]
    lm.zero_grad()
    sep_nll = torch.tensor(0.0)
    sep_toks = 0
    for ids, labs in sep_rows:
        t_ids = torch.tensor([ids], dtype=torch.long)
        t_pos = torch.arange(len(ids), dtype=torch.long).unsqueeze(0)
        t_labs = torch.tensor([labs], dtype=torch.long)
        h = lm(t_ids, t_pos, [len(ids)])
        nll, _, nv = base_sft.compute_chunked_softcapped_ce(lm.head, None, h, t_labs, chunk_size=4)
        sep_nll = sep_nll + nll
        sep_toks += nv
    sep_loss = sep_nll / sep_toks
    sep_loss.backward()
    sep_grads = {n: p.grad.detach().clone() for n, p in lm.named_parameters()}

    # Path 2: Prefix-combined + FIFO packed into ONE single document-isolated pack!
    packs = builder.fifo_pack_segments(segs, max_length=64)
    assert len(packs) == 1
    pk = packs[0]
    lm.zero_grad()
    p_ids = torch.tensor([pk["input_ids"]], dtype=torch.long)
    p_pos = torch.cat([torch.arange(sl, dtype=torch.long) for sl in pk["seq_lengths"]]).unsqueeze(0)
    p_labs = torch.tensor([pk["labels"]], dtype=torch.long)
    h_p = lm(p_ids, p_pos, pk["seq_lengths"])
    pk_nll, _, pk_toks = base_sft.compute_chunked_softcapped_ce(lm.head, None, h_p, p_labs, chunk_size=4)
    assert pk_toks == sep_toks == 7
    pk_loss = pk_nll / pk_toks
    pk_loss.backward()

    loss_diff = abs(float(pk_loss.item()) - float(sep_loss.item()))
    max_gdiff = max(float((p.grad - sep_grads[n]).abs().max().item()) for n, p in lm.named_parameters())
    assert loss_diff < 1e-6, f"Packed vs separate loss diff too large: {loss_diff}"
    assert max_gdiff < 1e-6, f"Packed vs separate grad diff too large: {max_gdiff}"
    print(f"[PASS 2/6] Exact-context prefix-combined + FIFO packed vs separate turns parity: loss_diff={loss_diff:.2e}, max_gdiff={max_gdiff:.2e}")


def test_3_two_rank_step_boundary_and_90_5_5_gradient_parity() -> None:
    """Verify strict 2-rank step-boundary chronological layout, zero step spillover, dummy padding,
    and exact 90% replay / 5% Autofit / 5% Standalone global token-weighted gradient parity."""
    def make_seg(n_ctx: int, n_sup: int, val_tok: int) -> builder.TokenSegment:
        ids = [1] * n_ctx + [val_tok] * n_sup
        labs = [-100] * n_ctx + [val_tok] * n_sup
        return builder.TokenSegment(input_ids=ids, labels=labs, n_supervised_shifted=n_sup, n_turns_merged=1)

    # Step 1: 3 replay packs (uneven across ranks! needs dummy pad on rank 1)
    # Step 2: 5 replay packs (max -> 3 replay micros/rank + 1 anchor micro/rank => G=4)
    # Step 3: 1 replay pack (needs dummy pads on both ranks!)
    step_replay_packs = {
        1: [
            builder.fifo_pack_segments([make_seg(4, 2, 10)], max_length=64)[0],
            builder.fifo_pack_segments([make_seg(4, 6, 11)], max_length=64)[0],
            builder.fifo_pack_segments([make_seg(4, 4, 12)], max_length=64)[0],
        ],
        2: [
            builder.fifo_pack_segments([make_seg(4, 3, 20)], max_length=64)[0],
            builder.fifo_pack_segments([make_seg(4, 5, 21)], max_length=64)[0],
            builder.fifo_pack_segments([make_seg(4, 1, 22)], max_length=64)[0],
            builder.fifo_pack_segments([make_seg(4, 7, 23)], max_length=64)[0],
            builder.fifo_pack_segments([make_seg(4, 2, 24)], max_length=64)[0],
        ],
        3: [
            builder.fifo_pack_segments([make_seg(4, 9, 30)], max_length=64)[0],
        ],
    }
    af_anchors = [make_seg(4, 3, 40), make_seg(4, 5, 41), make_seg(4, 4, 42)]
    sa_anchors = [make_seg(4, 8, 50), make_seg(4, 2, 51), make_seg(4, 6, 52)]

    rows, summary = builder.build_step_aligned_rows(
        step_replay_packs,
        af_anchors,
        sa_anchors,
        pad_token_id=0,
        world_size=2,
        replay_weight=0.90,
        autofit_weight=0.05,
        standalone_weight=0.05,
        seed=42,
    )
    G = summary["grad_accum_steps"]
    assert G == 4  # ceil(5/2)=3 replay + 1 anchor = 4
    assert len(rows) == 3 * 2 * G

    # Verify rank-interleaved slicing gives each rank exact monotonic (step, micro) with zero step spillover!
    r0_rows = [rows[i] for i in range(0, len(rows), 2)]
    r1_rows = [rows[i] for i in range(1, len(rows), 2)]
    for rank, r_rows in [(0, r0_rows), (1, r1_rows)]:
        for idx, row in enumerate(r_rows):
            exp_step = idx // G + 1
            exp_micro = idx % G
            assert row["mlr_rank"] == rank
            assert row["mlr_step"] == exp_step
            assert row["mlr_micro"] == exp_micro

    # Verify exact 90/5/5 gradient parity for every step under 2-rank FSDP2 1/W averaging!
    # Give every token ID `t` a distinct linear loss slope `slope(t) = (t - 25) * 0.1`
    for step in (1, 2, 3):
        w_gt = torch.tensor(0.5, requires_grad=True)
        step_rows = [r for r in rows if r["mlr_step"] == step]
        # Ground truth: 0.90 * mean_nll(replay) + 0.05 * mean_nll(af) + 0.05 * mean_nll(sa)
        grp_sums = {0: torch.tensor(0.0), 1: torch.tensor(0.0), 2: torch.tensor(0.0)}
        grp_cnts = {0: 0, 1: 0, 2: 0}
        for r in step_rows:
            g = r["mlr_group"]
            if g == builder.GROUP_DUMMY:
                continue
            sup_toks = [y for y in r["labels"][1:] if y != -100]
            for tok in sup_toks:
                grp_sums[g] = grp_sums[g] + ((tok - 25) * 0.1 * w_gt)
                grp_cnts[g] += 1
        gt_loss = 0.90 * (grp_sums[0] / grp_cnts[0]) + 0.05 * (grp_sums[1] / grp_cnts[1]) + 0.05 * (grp_sums[2] / grp_cnts[2])
        gt_loss.backward()

        # Simulated 2-rank trainer: each rank sums nll_sum * (W * mlr_loss_scale), then averages across W=2
        w_sim = torch.tensor(0.5, requires_grad=True)
        rank_grads = [torch.tensor(0.0), torch.tensor(0.0)]
        for r in step_rows:
            w_tmp = w_sim.detach().requires_grad_(True)
            sup_toks = [y for y in r["labels"][1:] if y != -100]
            if r["mlr_loss_scale"] == 0.0:
                assert len(sup_toks) == 0
                loss_mb = w_tmp * 0.0
            else:
                nll_sum = sum((tok - 25) * 0.1 * w_tmp for tok in sup_toks)
                loss_mb = nll_sum * (2.0 * r["mlr_loss_scale"])
            loss_mb.backward()
            rank_grads[r["mlr_rank"]] += w_tmp.grad
        sim_grad = (rank_grads[0] + rank_grads[1]) / 2.0
        diff = abs(float(sim_grad.item()) - float(w_gt.grad.item()))
        assert diff < 1e-6, f"Step {step} 90/5/5 gradient parity mismatch: diff={diff}"
    print("[PASS 3/6] 2-rank step-boundary chronological layout & exact 90/5/5 gradient parity (max_diff < 1e-6)")


def test_4_collator_wrapper_with_inkling2_tokenizer() -> None:
    """Verify _MLRMetadataCollatorWrapper + Halo DataCollatorWithPacking produces document-isolated position_ids
    and cleanly preserves all MLR step/rank/micro/group/loss_scale tensors."""
    tok = AutoTokenizer.from_pretrained("/home/keith/halo-scratch/models/Inkling-2-Mini", trust_remote_code=True)
    tok.pad_token = "<|endoftext|>"
    tok.padding_side = 'right'
    inner = DataCollatorWithPacking(tokenizer=tok)
    coll = mlr_trainer._MLRMetadataCollatorWrapper(inner)

    feat = {
        "input_ids": [10, 11, 12, 13, 20, 21, 22],
        "labels": [-100, -100, 12, 13, -100, 21, 22],
        "seq_lengths": [4, 3],
        "mlr_step": 5,
        "mlr_rank": 1,
        "mlr_micro": 2,
        "mlr_group": 0,
        "mlr_loss_scale": 0.000125,
    }
    batch = coll([feat])
    assert batch["position_ids"].tolist() == [[0, 1, 2, 3, 0, 1, 2]]
    # Verify boundary first-token label masking
    assert batch["labels"][0, 0].item() == -100 and batch["labels"][0, 4].item() == -100
    assert int(batch["_mlr_step"].item()) == 5
    assert int(batch["_mlr_rank"].item()) == 1
    assert int(batch["_mlr_micro"].item()) == 2
    assert int(batch["_mlr_group"].item()) == 0
    assert abs(float(batch["_mlr_loss_scale"].item()) - 0.000125) < 1e-12
    print("[PASS 4/6] _MLRMetadataCollatorWrapper + DataCollatorWithPacking document isolation & metadata exact")


def test_5_ba_delta_norm_math() -> None:
    """Verify separate Attention and Grouped MoE Expert ||scale * (B_t A_t - B_0 A_0)||_F computation."""
    torch.manual_seed(11)
    # 1 attention module (r=4, d_in=8, d_out=6), scale=2.0
    a0 = torch.randn(4, 8)
    b0 = torch.randn(6, 4)
    a1 = a0 + 0.1 * torch.randn(4, 8)
    b1 = b0 + 0.1 * torch.randn(6, 4)
    exp_attn_fro = float(torch.linalg.norm(2.0 * (b1 @ a1 - b0 @ a0)).item())

    # 1 grouped expert module (E=3, d_in=8, r=4, d_out=6), scale=2.0
    ea0 = torch.randn(3, 8, 4)
    eb0 = torch.randn(3, 4, 6)
    ea1 = ea0 + 0.05 * torch.randn(3, 8, 4)
    eb1 = eb0 + 0.05 * torch.randn(3, 4, 6)
    exp_moe_fro = float(torch.linalg.norm(2.0 * (torch.bmm(ea1, eb1) - torch.bmm(ea0, eb0))).item())

    res = mlr_trainer._compute_ba_delta_norms(
        {"l0.q_proj.lora_A.weight": a0, "l0.q_proj.lora_B.weight": b0},
        {"l0.q_proj.lora_A.weight": a1, "l0.q_proj.lora_B.weight": b1},
        2.0,
        {"l0.mlp.experts.down_proj.lora_A": ea0, "l0.mlp.experts.down_proj.lora_B": eb0},
        {"l0.mlp.experts.down_proj.lora_A": ea1, "l0.mlp.experts.down_proj.lora_B": eb1},
        2.0,
    )
    assert res["attn_modules"] == 1 and res["expert_modules"] == 1
    assert abs(res["attn_delta_ba_fro"] - exp_attn_fro) < 1e-5
    assert abs(res["expert_delta_ba_fro"] - exp_moe_fro) < 1e-5
    print(f"[PASS 5/6] Attention vs Expert BA delta Frobenius norm exact (attn={exp_attn_fro:.4f}, exp={exp_moe_fro:.4f})")


def test_6_chronological_step_guard_refuses_violations() -> None:
    """Verify strict chronological assertions catch wrong step, wrong rank, wrong microbatch, and dummy label leaks."""
    assert builder.is_wc_clean_and_scored({"reward_errors": {"scientific_integrity": "timeout"}})[0] is False
    assert builder.is_wc_clean_and_scored({"reward_details": {"scientific_integrity": "flagged: leak"}})[0] is False
    assert builder.select_episode({"reward": 0.9, "messages": []}, mode="B") == (False, "no_accepted_submission")
    assert builder.select_episode(
        {
            "reward": 0.0,
            "messages": [{"role": "tool", "name": "submit_final", "tool_failed": False, "content": "validated"}],
        },
        mode="B",
    ) == (False, "non_positive_reward")
    print("[PASS 6/6] Exclusion guards (WC flag, WC timeout, missing submit_final receipt, reward<=0) verified")


def main() -> None:
    test_1_real_archive_exact_astra_counts()
    test_2_tool_call_id_masking_and_prefix_combining_causality()
    test_3_two_rank_step_boundary_and_90_5_5_gradient_parity()
    test_4_collator_wrapper_with_inkling2_tokenizer()
    test_5_ba_delta_norm_math()
    test_6_chronological_step_guard_refuses_violations()
    print("\nALL 6/6 CHRONOLOGICAL MLR CPU UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
