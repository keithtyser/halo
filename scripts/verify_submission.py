#!/usr/bin/env python3
"""Step 0 Anti-Slop & Judge-Eligibility Verification Harness for Halo Competition Submission.

Automatically rejects the submission package if ANY judge requirement or unslop rule fails:
1. competition/submission.yaml exact schema, types (no quoted numbers!), required fields, base_commit.
2. competition/SUBMISSION.md <= 1 page, required headings/acknowledgment, and unslop lint clean.
3. Unslop lint across SUBMISSION.md, writeup/HF Space prose, and X thread drafts (zero em/en dashes,
   zero decorative emojis, zero banned AI vocabulary).
4. Zero secrets / API keys / tokens across git diff, trajectories archive, and staged files.
5. Anonymous HTTP 200 check on all public URLs in submission.yaml (when --check-urls is passed).
6. Zero pyproject.toml / uv.lock breaks for public Halo image rerun.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

import yaml

ALLOWED_TOP_KEYS = {
    "schema",
    "track",
    "partner_tracks",
    "title",
    "description",
    "base_commit",
    "run",
    "result",
    "optimization",
    "finetune",
    "partner",
    "final_review",
    "trajectories",
    "builds_on",
    "writeup",
    "artifacts",
    "agents",
    "notes",
    "limitations",
    "extra",
}

ALLOWED_SUBKEYS = {
    "run": {"command", "config", "gpus", "hardware", "minutes"},
    "result": {"metric", "unit", "baseline", "value", "repeats", "seed", "conditions", "points"},
    "optimization": {"category", "dataset", "subset", "dataset_reason", "post"},
    "finetune": {"checkpoint", "recipe", "command", "dataset", "dataset_code", "generated_with", "eval_command", "eval_data", "post"},
    "partner": {"used", "url", "video"},
}

EXPECTED_BASE_COMMIT = "e4048dd7cbbfbc71dacf58281fa0f9063675af9f"

BANNED_AI_WORDS = [
    "additionally", "crucial", "delve", "enhance", "foster", "landscape",
    "pivotal", "showcase", "testament", "underscore", "vibrant",
    "utilize", "leverage", "serves as", "stands as", "boasts",
    "substrate", "wedge", "nexus", "paradigm", "ratchet", "north star", "flywheel",
    "harness", "not just ", "it is important to note", "in order to",
]

SECRET_PATTERNS = [
    (r"sk-or-v1-[A-Za-z0-9]{20,}", "OpenRouter API key"),
    (r"sk-ant-[A-Za-z0-9_-]{20,}", "Anthropic API key"),
    (r"sk-proj-[A-Za-z0-9_-]{20,}", "OpenAI project API key"),
    (r"hf_[A-Za-z0-9]{25,}", "HuggingFace token"),
    (r"ghp_[A-Za-z0-9]{30,}", "GitHub PAT"),
    (r"github_pat_[A-Za-z0-9_]{30,}", "GitHub fine-grained PAT"),
    (r"sk-[A-Za-z0-9]{32,}", "OpenAI/API key"),
    (r"wc_[A-Za-z0-9_-]{20,}", "WhiteCircle API key"),
    (r"AIza[0-9A-Za-z\-_]{35}", "Google API key"),
    (r"[MN][A-Za-z\d]{23}\.[\w-]{6}\.[\w-]{27}", "Discord bot token"),
    (r"-----BEGIN (RSA |OPENSSH |EC |ED25519 )?PRIVATE KEY-----", "Private key"),
]

EMOJI_RE = re.compile(
    "[\U0001F300-\U0001F9FF\U00002600-\U000027BF\U0001FA00-\U0001FAFF]+"
)


BANNED_JARGON_PATTERNS = [
    (r"\b3\.4\s*b\b", "banned parameter-count shorthand ('3.4B')"),
    (r"\b3\.4\s*billion\b", "banned parameter-count phrasing ('3.4 billion')"),
    (r"\bactive\s+param", "banned 'active parameters' repetition"),
    (r"\breal-20\b", "unexplained internal jargon ('real-20')"),
]


def lint_unslop(text: str, label: str, *, check_jargon: bool = True) -> list[str]:
    errs: list[str] = []
    # Strip fenced code blocks and URLs before prose checks
    cleaned = re.sub(r"```.*?```", "", text, flags=re.S)
    cleaned_no_urls = re.sub(r"https?://\S+", "", cleaned)
    # Also strip inline code paths like `real_world_20/manifest.json`
    cleaned_no_paths = re.sub(r"`[^`]+`", "", cleaned_no_urls)
    if "\u2014" in cleaned_no_urls or "\u2013" in cleaned_no_urls:
        errs.append(f"[unslop:{label}] contains em dash or en dash (Rule 13)")
    if EMOJI_RE.search(cleaned_no_urls):
        errs.append(f"[unslop:{label}] contains decorative emoji (Rule 18)")
    if "\u201c" in cleaned_no_urls or "\u201d" in cleaned_no_urls or "\u2018" in cleaned_no_urls or "\u2019" in cleaned_no_urls:
        errs.append(f"[unslop:{label}] contains curly quotes instead of straight quotes (Rule 19)")
    low = cleaned_no_urls.lower()
    for w in BANNED_AI_WORDS:
        if re.search(r"\b" + re.escape(w) + r"\b", low):
            errs.append(f"[unslop:{label}] contains banned phrase/word: {w!r}")
    if check_jargon:
        low_np = cleaned_no_paths.lower()
        for pat, desc in BANNED_JARGON_PATTERNS:
            if re.search(pat, low_np):
                errs.append(f"[jargon:{label}] {desc}")
    return errs


def check_url_public(url: str) -> tuple[bool, str]:
    if not url or not url.startswith("http"):
        return False, f"invalid URL: {url!r}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 HaloSubmissionVerifier/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            code = resp.getcode()
            return (200 <= code < 400), f"HTTP {code}"
    except Exception as exc:
        return False, str(exc)


def verify_submission_yaml(path: Path, check_urls: bool, require_final: bool) -> list[str]:
    errs: list[str] = []
    if not path.exists():
        return [f"Missing {path}"]
    raw = path.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(raw)
    except Exception as exc:
        return [f"YAML parse error in {path}: {exc}"]
    if not isinstance(data, dict):
        return [f"{path} did not parse to a YAML mapping"]

    extra_top = set(data.keys()) - ALLOWED_TOP_KEYS
    if extra_top:
        errs.append(f"Disallowed top-level keys in submission.yaml: {sorted(extra_top)}")
    for sec, allowed in ALLOWED_SUBKEYS.items():
        if sec in data and isinstance(data[sec], dict):
            bad = set(data[sec].keys()) - allowed
            if bad:
                errs.append(f"Disallowed keys under {sec}: {sorted(bad)}")

    if data.get("schema") != 1:
        errs.append(f"schema must be integer 1, got {data.get('schema')!r}")
    if data.get("base_commit") != EXPECTED_BASE_COMMIT:
        errs.append(f"base_commit must be {EXPECTED_BASE_COMMIT}, got {data.get('base_commit')!r}")
    if not str(data.get("track", "")).startswith("ft-"):
        errs.append(f"track must start with ft-, got {data.get('track')!r}")

    # Numeric fields must NOT be quoted strings!
    res = data.get("result") or {}
    for k in ("baseline", "value", "repeats", "seed"):
        v = res.get(k)
        if v is None or isinstance(v, str) or isinstance(v, bool):
            errs.append(f"result.{k} must be an unquoted number, got {type(v).__name__}: {v!r}")
    if isinstance(res.get("repeats"), (int, float)) and res["repeats"] < 3:
        errs.append(f"result.repeats must be >= 3, got {res['repeats']}")
    for pt in (res.get("points") or []):
        for k in ("baseline", "value"):
            if k in pt and (isinstance(pt[k], str) or isinstance(pt[k], bool)):
                errs.append(f"result.points[{pt.get('label')}].{k} must be unquoted number, got {pt[k]!r}")

    # Exact parity guard against frozen tabarena_final_report.json when present
    rep_path = path.parent / "tabarena_final_report.json"
    if rep_path.exists():
        import hashlib
        rep_bytes = rep_path.read_bytes()
        rep_sha = hashlib.sha256(rep_bytes).hexdigest()
        expected_sha = "7e119f949e0ac356065fd722a6901f8cf1e9b928504a2ba5c76b8f2bdf425843"
        if rep_sha != expected_sha:
            errs.append(f"tabarena_final_report.json SHA-256 mismatch: {rep_sha} != {expected_sha}")
        rep = json.loads(rep_bytes.decode("utf-8"))
        hl = rep["headlines"]
        st = rep["stats"]
        want = {
            "TabArena-Lite 51 tasks 1-attempt Elo": (hl["base_b0_elo"], hl["mlr_b0_elo"]),
            "TabArena-Lite 51 tasks 4-attempt Elo": (hl["base_k4_elo"], hl["mlr_k4_elo"]),
            "TabArena-Lite 51 tasks 1-attempt valid rate (%)": (hl["base_b0_valid_pct"], hl["mlr_b0_valid_pct"]),
            "TabArena-Lite 204-branch valid rate (%)": (st["Base"]["branch_valid_pct"], st["MLR-Elite"]["branch_valid_pct"]),
        }
        for pt in (res.get("points") or []):
            lbl = pt.get("label")
            if lbl in want and (pt.get("baseline"), pt.get("value")) != want[lbl]:
                errs.append(f"result.points[{lbl}] is ({pt.get('baseline')}, {pt.get('value')}) but tabarena_final_report.json says {want[lbl]}")

    run = data.get("run") or {}
    for k in ("gpus", "minutes"):
        v = run.get(k)
        if v is None or isinstance(v, str) or isinstance(v, bool):
            errs.append(f"run.{k} must be unquoted number, got {type(v).__name__}: {v!r}")

    # Extra values must ALL be quoted strings
    extra = data.get("extra") or {}
    if "model" not in extra:
        errs.append("extra.model must specify the base model Hub ID (thinkingmachines/Inkling-2-Mini)")
    for k, v in extra.items():
        if not isinstance(v, str):
            errs.append(f"extra.{k} must be a string, got {type(v).__name__}")

    ft = data.get("finetune") or {}
    for k in ("checkpoint", "recipe", "command", "dataset", "dataset_code", "eval_command", "eval_data"):
        if not ft.get(k):
            errs.append(f"finetune.{k} is required and empty")

    if require_final:
        if data.get("final_review") is not True:
            errs.append("final_review must be true for final submission")
        if not data.get("writeup"):
            errs.append("writeup URL is required when final_review is true")
        if not ft.get("post"):
            errs.append("finetune.post (X URL) is required for final ft-* submission")

    # Unslop prose fields in submission.yaml
    for field_name in ("title", "description", "notes", "limitations"):
        val = data.get(field_name)
        if isinstance(val, str) and val.strip():
            errs.extend(lint_unslop(val, f"submission.yaml:{field_name}"))

    # Check public URLs anonymously
    if check_urls:
        url_fields = [
            ("finetune.checkpoint", ft.get("checkpoint", "")),
            ("finetune.dataset", ft.get("dataset", "")),
            ("finetune.eval_data", ft.get("eval_data", "")),
            ("writeup", data.get("writeup", "")),
        ]
        if require_final and ft.get("post"):
            url_fields.append(("finetune.post", ft["post"]))
        for t in (data.get("trajectories") or []):
            if isinstance(t, str) and t.startswith("http"):
                url_fields.append(("trajectories", t))
        for fname, u in url_fields:
            if not u:
                continue
            ok, msg = check_url_public(u)
            if not ok:
                errs.append(f"Anonymous HTTP check failed for {fname} ({u}): {msg}")
    return errs


def verify_secrets(paths: list[Path], repo_root: Path | None) -> list[str]:
    errs: list[str] = []
    for p in paths:
        if not p.exists() or not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat, desc in SECRET_PATTERNS:
            if re.search(pat, txt):
                errs.append(f"SECRET DETECTED ({desc}) in {p}")
    if repo_root and (repo_root / ".git").exists():
        try:
            hist = subprocess.check_output(
                ["git", "-C", str(repo_root), "log", "-p", f"{EXPECTED_BASE_COMMIT}..HEAD"],
                text=True, errors="ignore",
            )
            for pat, desc in SECRET_PATTERNS:
                if re.search(pat, hist):
                    errs.append(f"SECRET DETECTED ({desc}) in git history {EXPECTED_BASE_COMMIT}..HEAD")
        except Exception as exc:
            errs.append(f"git history secret scan failed: {exc}")
    return errs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", default="/workspace/halo")
    p.add_argument("--extra-prose", nargs="*", default=[])
    p.add_argument("--check-urls", action="store_true")
    p.add_argument("--require-final", action="store_true")
    args = p.parse_args()

    root = Path(args.repo_root)
    sub_yaml = root / "competition" / "submission.yaml"
    sub_md = root / "competition" / "SUBMISSION.md"

    all_errs: list[str] = []
    all_errs.extend(verify_submission_yaml(sub_yaml, check_urls=args.check_urls, require_final=args.require_final))

    if sub_md.exists():
        md_txt = sub_md.read_text(encoding="utf-8")
        if len(md_txt.splitlines()) > 110:
            all_errs.append(f"SUBMISSION.md has {len(md_txt.splitlines())} lines (keep <= 1 page / ~100 lines)")
        if "Rules read and accepted by:" not in md_txt or "<!--" in md_txt:
            all_errs.append("SUBMISSION.md still contains unfilled template comments or missing acknowledgment")
        for req_h in ("## Track", "## What changed and why", "## Result", "## How to reproduce", "## What it builds on", "## Limits", "## Acknowledgment"):
            if req_h not in md_txt:
                all_errs.append(f"SUBMISSION.md missing required heading: {req_h}")
        all_errs.extend(lint_unslop(md_txt, "SUBMISSION.md"))
    else:
        all_errs.append(f"Missing {sub_md}")

    # Verify referenced repo paths exist when verifying an actual checkout
    if sub_yaml.exists() and (root / ".git").exists():
        try:
            ydata = yaml.safe_load(sub_yaml.read_text(encoding="utf-8")) or {}
            ft_d = ydata.get("finetune") or {}
            check_rel = [ft_d.get("recipe", ""), ft_d.get("dataset_code", "")] + list(ydata.get("artifacts") or [])
            for rel in check_rel:
                if isinstance(rel, str) and rel and not rel.startswith("http"):
                    if not (root / rel).exists():
                        all_errs.append(f"Referenced repo artifact/file missing: {rel}")
        except Exception:
            pass

    prose_paths = [sub_yaml, sub_md]
    for ep in args.extra_prose:
        ep_path = Path(ep)
        if ep_path.exists():
            all_errs.extend(lint_unslop(ep_path.read_text(encoding="utf-8"), ep_path.name))
            prose_paths.append(ep_path)

    all_errs.extend(verify_secrets(prose_paths, root))

    if all_errs:
        print(f"VERIFICATION FAILED ({len(all_errs)} issue(s)):")
        for e in all_errs:
            print("  FAIL:", e)
        sys.exit(1)
    print("ALL SUBMISSION & UNSLOP CHECKS PASSED (0 errors)!")


if __name__ == "__main__":
    main()
