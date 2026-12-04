#!/usr/bin/env python3
"""Stage-7 clean-room reproducible calibration of LoopNull-RL (or Random-Subspace) orthonormal bases.

Builds 48 orthonormal k-dimensional bases across Inkling-2-Mini's 12 tied looped-core layers (L6..L17)
and 4 distinct attention input families (q_rel, k, v, o), using a 50/50 calibration split of:
  - 32 synthetic ML training prompts WITH full deterministic `problem.md` injected (zero eval overlap,
    zero dependency on prior RL runs; generated directly via MLScientist's procedural generator)
  - 32 general reasoning Q+As (from openai/gsm8k train[:32], zero test overlap)

Basis constructor (Audit #9 + #10 locked):
  Exact global Stiefel trace-ratio maximizer of tr(Q^T S_3 Q) / tr(Q^T (S_1 + lam I) Q) over Q^T Q = I_k,
  solved via dynamically bracketed bisection on tr_k(S_3 - mu* D) = 0 with residual assertion on all 48 pairs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer

from halo.environments.tasks.ml_scientist.env import build_ml_scientist_system_prompt
from halo.environments.tasks.ml_scientist.generator import generate_competition

FAMILIES = ("q_rel", "k", "v", "o")
FAM_TO_PROJ = {"q_rel": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj"}


def _get_linear(proj):
    return proj.linear if hasattr(proj, "linear") else proj


def _render_chat(tok, msgs: list[dict], add_gen: bool, max_tokens: int) -> list[int]:
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=add_gen)
    if not isinstance(ids, list):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return ids[:max_tokens]


@torch.no_grad()
def _accumulate_moments(tm, token_seqs: list[list[int]], max_sample_per_seq: int = 256):
    ls, le = tm.config.loop_layer_index_start, tm.config.loop_layer_index_end
    dev = next(tm.parameters()).device
    dims = {
        (l, fam): _get_linear(getattr(tm.layers[l].self_attn, pname)).weight.shape[1]
        for l in range(ls, le)
        for fam, pname in FAM_TO_PROJ.items()
    }
    S_sum = {
        (l, fam, p): torch.zeros((dims[(l, fam)], dims[(l, fam)]), dtype=torch.float64, device=dev)
        for l in range(ls, le)
        for fam in FAMILIES
        for p in (1, 2, 3)
    }
    N_tok = {(l, fam, p): 0 for l in range(ls, le) for fam in FAMILIES for p in (1, 2, 3)}
    pcount = {(l, fam): 0 for l in range(ls, le) for fam in FAMILIES}
    cur_idx = None
    handles = []

    for l in range(ls, le):
        attn = tm.layers[l].self_attn
        for fam, pname in FAM_TO_PROJ.items():
            mod = _get_linear(getattr(attn, pname))
            def mk(key):
                def hk(m, args):
                    pcount[key] += 1
                    p = pcount[key]
                    if p <= 3:
                        x = args[0][0][cur_idx].to(torch.float64)
                        S_sum[(key[0], key[1], p)].add_(x.T @ x)
                        N_tok[(key[0], key[1], p)] += x.shape[0]
                return hk
            handles.append(mod.register_forward_pre_hook(mk((l, fam))))

    try:
        for seq in token_seqs:
            inp = torch.tensor([seq], dtype=torch.long, device=dev)
            T = inp.shape[1]
            cur_idx = torch.linspace(0, T - 1, min(max_sample_per_seq, T), dtype=torch.long, device=dev)
            for key in pcount:
                pcount[key] = 0
            _ = tm(input_ids=inp, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return {key: (mat / max(N_tok[key], 1)).cpu() for key, mat in S_sum.items()}, N_tok[(ls, "q_rel", 1)]


def _build_stiefel_trace_ratio(
    S1: torch.Tensor, S3: torch.Tensor, k: int, lam_frac: float, device: str
) -> tuple[torch.Tensor, float, float]:
    """Exact global maximizer of tr(Q^T S3 Q) / tr(Q^T (S1 + lam I) Q) over Q^T Q = I_k.

    Dynamically brackets hi so large roots (e.g. L06.o/L17.o ~ 60) are never clipped,
    and returns (Q, mu_star, rel_residual).
    """
    S1s = 0.5 * (S1 + S1.T).to(device=device, dtype=torch.float32)
    S3s = 0.5 * (S3 + S3.T).to(device=device, dtype=torch.float32)
    d = S1s.shape[0]
    lam = float(torch.trace(S1s).item() / d) * lam_frac
    D = S1s + lam * torch.eye(d, dtype=torch.float32, device=device)

    lo = 0.0
    hi = 1.0
    while float(torch.linalg.eigvalsh(S3s - hi * D)[-k:].sum().item()) > 0.0:
        hi *= 2.0
        if hi > 1e6:
            raise RuntimeError(f"Failed to bracket Stiefel trace-ratio root (hi={hi})")

    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if float(torch.linalg.eigvalsh(S3s - mid * D)[-k:].sum().item()) > 0.0:
            lo = mid
        else:
            hi = mid

    mu_star = 0.5 * (lo + hi)
    evals, vecs = torch.linalg.eigh(S3s - mu_star * D)
    resid = abs(float(evals[-k:].sum().item())) / max(float(torch.trace(S3s).item()), 1e-12)
    if resid > 1e-3:
        raise RuntimeError(f"Stiefel trace-ratio solve failed to converge: mu*={mu_star:.4f}, resid={resid:.2e}")
    return vecs[:, -k:].cpu().to(torch.float64), mu_star, resid


def _build_geneig_qr(S1: torch.Tensor, S3: torch.Tensor, k: int, lam_frac: float, device: str) -> torch.Tensor:
    S1s = 0.5 * (S1 + S1.T).to(device=device, dtype=torch.float32)
    S3s = 0.5 * (S3 + S3.T).to(device=device, dtype=torch.float32)
    evals1, V1 = torch.linalg.eigh(S1s)
    evals1 = evals1.clamp_min(0.0)
    lam = float(evals1.mean().item()) * lam_frac
    inv_sqrt = (V1 * (evals1 + lam).rsqrt().unsqueeze(0)) @ V1.T
    M = inv_sqrt @ S3s @ inv_sqrt
    M = 0.5 * (M + M.T)
    _, ge_vecs = torch.linalg.eigh(M)
    U_raw = inv_sqrt @ ge_vecs[:, -k:]
    Q, _ = torch.linalg.qr(U_raw)
    return Q.cpu().to(torch.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--ml_prompts", required=True, help="Path to ml_train_prompts.jsonl")
    ap.add_argument("--grader_salt_file", default=None, help="Optional grader_salt_file matching training env")
    ap.add_argument("--output_path", required=True)
    ap.add_argument("--mode", choices=("loopnull", "random"), default="loopnull")
    ap.add_argument("--objective", choices=("stiefel", "geneig"), default="stiefel")
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--lam_frac", type=float, default=0.25)
    ap.add_argument("--n_ml", type=int, default=32)
    ap.add_argument("--n_gsm", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "random":
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
        tcfg = cfg.text_config
        ls, le = tcfg.loop_layer_index_start, tcfg.loop_layer_index_end
        d_h = tcfg.hidden_size
        d_o = tcfg.num_attention_heads * tcfg.head_dim
        tensors = {}
        for idx_l, l in enumerate(range(ls, le)):
            for idx_f, fam in enumerate(FAMILIES):
                d = d_o if fam == "o" else d_h
                g = torch.Generator(device="cpu").manual_seed(args.seed * 1000 + idx_l * 10 + idx_f)
                Q, _ = torch.linalg.qr(torch.randn((d, args.k), generator=g, dtype=torch.float64))
                tensors[f"L{l:02d}.{fam}"] = Q.to(torch.bfloat16).contiguous()
        meta = {
            "method": f"Random_k{args.k}_s{args.seed}",
            "k": args.k,
            "seed": args.seed,
            "layers": list(range(ls, le)),
            "families": list(FAMILIES),
        }
        torch.save({"bases": tensors, "metadata": meta}, out_path)
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
        print(f"Saved Random bases to {out_path} ({len(tensors)} tensors, sha256={sha})")
        return

    salt = None
    if args.grader_salt_file:
        sf = Path(args.grader_salt_file)
        if not sf.is_file():
            raise FileNotFoundError(f"grader_salt_file not found: {sf}")
        salt = sf.read_text(encoding="utf-8").strip()

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    sys_prompt = build_ml_scientist_system_prompt(max_turns=12, default_python_timeout_s=30)
    ml_rows = [json.loads(ln) for ln in Path(args.ml_prompts).read_text(encoding="utf-8").splitlines() if ln.strip()][: args.n_ml]
    ml_seqs = []
    cal_task_ids = []
    for r in ml_rows:
        spec = generate_competition(
            seed=int(r["seed"]), tier=int(r["tier"]), grader_salt=salt, use_sandbox_baseline=False
        )
        cal_task_ids.append(spec.task_id)
        rich_prompt = f"{r['prompt'].strip()}\n\n{spec.problem_md}"
        ml_seqs.append(
            _render_chat(tok, [{"role": "system", "content": sys_prompt}, {"role": "user", "content": rich_prompt}], True, 2048)
        )

    gsm_train = load_dataset("openai/gsm8k", "main", split=f"train[:{args.n_gsm}]")
    gsm_seqs = [
        _render_chat(
            tok,
            [
                {"role": "system", "content": "You are a careful mathematical problem solver. Show your reasoning clearly and give the final answer."},
                {"role": "user", "content": r["question"]},
                {"role": "assistant", "content": r["answer"]},
            ],
            False,
            768,
        )
        for r in gsm_train
    ]
    print(
        f"Prepared rich calibration prompts: n_ml={len(ml_seqs)} (median_toks={sorted(len(s) for s in ml_seqs)[len(ml_seqs)//2]}), "
        f"n_gsm={len(gsm_seqs)} (median_toks={sorted(len(s) for s in gsm_seqs)[len(gsm_seqs)//2]})",
        flush=True,
    )

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path, dtype=torch.bfloat16, trust_remote_code=True, device_map={"": "cuda:0"}
    )
    model.eval()
    tm = model.model.language_model
    ls, le = tm.config.loop_layer_index_start, tm.config.loop_layer_index_end
    m_ml, n_ml_toks = _accumulate_moments(tm, ml_seqs)
    m_gsm, n_gsm_toks = _accumulate_moments(tm, gsm_seqs)
    m_blend = {k: 0.5 * m_ml[k] + 0.5 * m_gsm[k] for k in m_ml}
    print(f"Accumulated moments: ml_toks={n_ml_toks}, gsm_toks={n_gsm_toks}", flush=True)

    tensors = {}
    mu_stars = {}
    max_resid = 0.0
    for l in range(ls, le):
        for fam in FAMILIES:
            key = f"L{l:02d}.{fam}"
            if args.objective == "stiefel":
                Q, mu_star, resid = _build_stiefel_trace_ratio(
                    m_blend[(l, fam, 1)], m_blend[(l, fam, 3)], args.k, args.lam_frac, "cuda:0"
                )
                mu_stars[key] = round(mu_star, 4)
                max_resid = max(max_resid, resid)
            else:
                Q = _build_geneig_qr(m_blend[(l, fam, 1)], m_blend[(l, fam, 3)], args.k, args.lam_frac, "cuda:0")
            tensors[key] = Q.to(torch.bfloat16).contiguous()

    meta = {
        "method": f"CleanRoomRich_{args.objective}_S3",
        "k": args.k,
        "lam_frac": args.lam_frac,
        "n_ml": args.n_ml,
        "n_gsm": args.n_gsm,
        "rich_problem_md": True,
        "cal_ml_seeds": [int(r["seed"]) for r in ml_rows],
        "cal_task_ids": cal_task_ids,
        "layers": list(range(ls, le)),
        "families": list(FAMILIES),
        "max_stiefel_resid": max_resid,
        "mu_star_min": min(mu_stars.values()) if mu_stars else None,
        "mu_star_max": max(mu_stars.values()) if mu_stars else None,
    }
    torch.save({"bases": tensors, "metadata": meta}, out_path)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(
        f"Saved LoopNull bases to {out_path} ({len(tensors)} tensors, sha256={sha}, "
        f"mu*=[{meta['mu_star_min']}, {meta['mu_star_max']}], max_resid={max_resid:.2e})",
        flush=True,
    )


if __name__ == "__main__":
    main()
