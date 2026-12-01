"""Runtime sitecustomize hook enabling the SM120 DSpark Triton KV-cache patch when requested."""

import os

if os.environ.get("ENABLE_DSPARK_SM120_PATCH") == "1":
    try:
        import dspark_sm120_patch  # noqa: PLC0415

        dspark_sm120_patch.apply_patch()
    except Exception as exc:
        print(f"[dspark_sm120_patch] failed: {exc}", flush=True)
