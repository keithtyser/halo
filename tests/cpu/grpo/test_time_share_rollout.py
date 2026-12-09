"""CPU unit tests for Architecture A colocated time-sharing (vLLM sleep/wake + trainer offload/reload)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.trainers.grpo.rollout import time_share


def test_time_share_config_validation():
    # Default off
    cfg0 = AsyncRolloutConfig()
    assert cfg0.time_share_rollout_engines is False
    assert cfg0.time_share_sleep_level == 1

    # With 2 servers and time_share=True + enable_prefetch unset -> prefetch defaults OFF
    cfg_ok = AsyncRolloutConfig(
        rollout_server_configs=[{"url": "http://127.0.0.1:8792"}, {"url": "http://127.0.0.1:8793"}],
        rollout_adapter_sync=True,
        time_share_rollout_engines=True,
        time_share_sleep_level=1,
    )
    assert cfg_ok.prefetch_active() is False

    # Rejects enable_prefetch=True
    with pytest.raises(ValueError, match="enable_prefetch: false"):
        AsyncRolloutConfig(
            rollout_server_url="http://127.0.0.1:8792",
            rollout_adapter_sync=True,
            enable_prefetch=True,
            time_share_rollout_engines=True,
        )

    # Rejects rollout_adapter_sync=False
    with pytest.raises(ValueError, match="rollout_adapter_sync: true"):
        AsyncRolloutConfig(
            rollout_server_url="http://127.0.0.1:8792",
            rollout_adapter_sync=False,
            enable_prefetch=False,
            time_share_rollout_engines=True,
        )

    # Rejects invalid sleep level
    with pytest.raises(ValueError, match="time_share_sleep_level"):
        AsyncRolloutConfig(
            rollout_server_url="http://127.0.0.1:8792",
            rollout_adapter_sync=True,
            enable_prefetch=False,
            time_share_rollout_engines=True,
            time_share_sleep_level=3,
        )


def test_sleep_and_wake_vllm_servers_http_and_verification(monkeypatch):
    calls: list[tuple[str, str, dict | None]] = []
    sleeping_state: dict[str, bool] = {"http://127.0.0.1:8792": False, "http://127.0.0.1:8793": False}

    class _Resp:
        def __init__(self, body):
            self._body = body

        def raise_for_status(self):
            return None

        def json(self):
            return self._body

    def fake_post(url, params=None, timeout=None):
        calls.append(("POST", url, params))
        for base in sleeping_state:
            if url.startswith(base):
                if url.endswith("/sleep"):
                    sleeping_state[base] = True
                elif url.endswith("/wake_up"):
                    sleeping_state[base] = False
        return _Resp({"ok": True})

    def fake_get(url, timeout=None):
        calls.append(("GET", url, None))
        for base, is_sl in sleeping_state.items():
            if url.startswith(base):
                return _Resp({"is_sleeping": is_sl})
        raise AssertionError(url)

    monkeypatch.setattr(time_share.requests, "post", fake_post)
    monkeypatch.setattr(time_share.requests, "get", fake_get)

    urls = ["http://127.0.0.1:8792", "http://127.0.0.1:8793"]
    time_share.sleep_vllm_servers(urls, level=1)
    assert all(sleeping_state.values())
    assert any(c[1].endswith("/sleep") and c[2] == {"level": 1} for c in calls)

    time_share.wake_vllm_servers(urls)
    assert not any(sleeping_state.values())
    assert any(c[1].endswith("/wake_up") for c in calls)


def test_offload_and_reload_roundtrip_preserves_weights_and_optimizer_cpu():
    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
    model.register_buffer("stiefel_q", torch.randn(8, 4))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(2, 8)
    loss = model(x).sum()
    loss.backward()
    opt.step()
    opt.zero_grad()

    snap_params = [p.detach().clone() for p in model.parameters()]
    snap_q = model.stiefel_q.detach().clone()
    snap_exp_avg = [opt.state[p]["exp_avg"].detach().clone() for p in model.parameters()]

    st = time_share.offload_trainer_to_cpu(model, opt, torch.device("cpu"))
    assert st.offloaded is True
    time_share.reload_trainer_to_cuda(model, opt, st)
    assert st.offloaded is False

    for p, ref in zip(model.parameters(), snap_params, strict=True):
        assert torch.equal(p.detach(), ref)
    assert torch.equal(model.stiefel_q.detach(), snap_q)
    for p, ref in zip(model.parameters(), snap_exp_avg, strict=True):
        assert torch.equal(opt.state[p]["exp_avg"].detach(), ref)
