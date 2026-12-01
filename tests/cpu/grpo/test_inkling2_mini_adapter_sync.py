#!/usr/bin/env python
"""Adapter-only sync for Inkling-2-Mini (``inkling2_loop``) against upstream ``vllm/vllm-openai:inkling-2-mini``:
the family gate lifts under ``rollout_adapter_sync`` on vLLM alone, preflight accepts an upstream adapter-only server
without ``VLLM_HALO_PATCHES`` while keeping all adapter/target-module/tool/reasoning/token-id/other-family guards
strict, non-servable Inkling-2-Mini linears (``*_message_gate.down_proj``, ``o_proj.gate_proj``) are refused,
plain-text HTTP 200 adapter load/unload replies succeed, and ``served_base``/``serves_launch_base`` match a local
model path."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file

from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from halo.models.moe.family_specs import INKLING2, INKLING2_ATTENTION_LINEARS, INKLING2_LOOP
from halo.trainers.grpo.rollout import adapter_sync
from halo.trainers.grpo.rollout.adapter_sync import (
    AdapterSync,
    build_adapter_requirements,
    build_engine_adapter,
    engine_adapter_refusal,
    reject_unadaptable_config,
    reject_unadaptable_model,
    resolve_adapter_serving,
    resolve_launch_base,
    serves_launch_base,
    unservable_adapter_reasons,
)
from halo.trainers.grpo.rollout.engine_preflight import (
    AdapterRequirements,
    ServerRequirements,
    verify_adapter_servers,
    verify_server_flags,
)
from halo.trainers.grpo.rollout.weight_push import (
    base_push_refusal,
    pushes_base,
    reject_unsyncable_config,
    serves_family_as_adapter,
)
from halo.weight_sync.adapter_routes import AdapterRoutes
from halo.weight_sync.adapter_servers import AdapterServers
from halo.weight_sync.adapter_versions import ADAPTER_NAME_PREFIX, AdapterVersions
from halo.weight_sync.clients.base import ServedBase
from halo.weight_sync.clients.sglang import SGLangWeightSyncClient
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from tests.common.fake_engines import FakeSGLangServer, FakeVLLMServer
from tests.common.inkling2 import tiny_inkling2_loop_config
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

_NO_PARALLELISM = SimpleNamespace(is_tp_mode=False, is_pp_mode=False, is_cp_mode=False)
_ATTENTION_TARGETS = r".*\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
_ADAPTER_NEEDS = AdapterRequirements(rank=16, modules=INKLING2_ATTENTION_LINEARS, live_versions=2)


class _UpstreamInkling2MiniVLLMServer(FakeVLLMServer):
    """Models upstream ``vllm/vllm-openai:inkling-2-mini``: no ``VLLM_HALO_PATCHES``, auto MoE backend, quantized base,
    runtime LoRA enabled, and plain-text HTTP 200 responses on ``/v1/load_lora_adapter`` and
    ``/v1/unload_lora_adapter``."""

    def __init__(self, model_path: str = "/home/keith/halo-scratch/models/Inkling-2-Mini"):
        super().__init__()
        self.toolkit_image = False
        self.version = "0.1.dev25855+g7cb5dae22"
        self.moe_backend = "auto"
        self.quantization = "modelopt"
        self.reasoning_parser = "inkling"
        self.tool_call_parser = "inkling"
        self.strict_tool_calling = False
        self.returns_token_ids = True
        self.runtime_lora_updating = "True"
        self.lora = {"max_lora_rank": 32, "max_loras": 4, "max_cpu_loras": 4, "target_modules": None}
        self.model_path = model_path
        self.served_model_name: str | None = None

    @property
    def base_model_id(self) -> str:
        return self.served_model_name or self.model_path

    def handle(self, request: BaseHTTPRequestHandler, method: str, body: dict | None) -> None:
        path, _, _ = request.path.partition("?")
        if method == "POST" and path in ("/v1/load_lora_adapter", "/v1/unload_lora_adapter"):
            with self._lock:
                self.requests.append(f"{method} {path}")
                if body is not None:
                    self.bodies[path] = body
                    self.posted.append((path, body))
                code, reply = self._update_adapter_text(path, body or {})
                self._lock.notify_all()
            if isinstance(reply, str):
                payload = reply.encode("utf-8")
                request.send_response(code)
                request.send_header("Content-Type", "text/plain; charset=utf-8")
                request.send_header("Content-Length", str(len(payload)))
                request.end_headers()
                request.wfile.write(payload)
                return
            payload = json.dumps(reply).encode("utf-8")
            request.send_response(code)
            request.send_header("Content-Type", "application/json")
            request.send_header("Content-Length", str(len(payload)))
            request.end_headers()
            request.wfile.write(payload)
            return
        super().handle(request, method, body)

    def answer(self, method: str, path: str, body: dict | None) -> tuple[int, dict] | None:
        if (method, path) == ("GET", "/v1/models"):
            card: dict[str, object] = {"id": self.base_model_id}
            if self.max_model_len is not None:
                card["max_model_len"] = self.max_model_len
            cards = [card, *({"id": name, "parent": self.base_model_id} for name in self.adapters)]
            return 200, {"data": cards}
        return super().answer(method, path, body)

    def _update_adapter_text(self, path: str, body: dict) -> tuple[int, str | dict]:
        code, reply = self._update_adapter(path, body)
        if code != 200:
            return code, reply
        name = body["lora_name"]
        verb = "added" if path == "/v1/load_lora_adapter" else "removed"
        return 200, f"Success: LoRA adapter '{name}' {verb} successfully."


@pytest.fixture
def upstream_server():
    server = _UpstreamInkling2MiniVLLMServer()
    yield server
    server.close()


def _mini_peft(family: str = "inkling2_loop", targets: str | list[str] = _ATTENTION_TARGETS) -> torch.nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES.get(family) or TINY_MOE_VLM_FAMILIES[family])
    peft_model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=targets)).to(torch.bfloat16)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.05)
    return peft_model


def _mini_requirements(**overrides) -> ServerRequirements:
    defaults = {
        "is_moe": True,
        "sends_tools": True,
        "reasoning_consumers": ("reasoning_price",),
        "sampled_token_ids": True,
        "pushes_base": False,
        "model_types": INKLING2_LOOP.model_types,
    }
    defaults.update(overrides)
    return ServerRequirements(**defaults)


def test_family_spec_and_config_gates_allow_inkling2_mini_adapter_sync_on_vllm_alone():
    assert INKLING2_LOOP.adapter_sync_backends == ("vllm",)
    assert INKLING2_LOOP.weight_sync_refusal is not None
    assert not INKLING2_LOOP.supports_routing_replay

    composite = tiny_inkling2_loop_config()
    for config in (composite, composite.text_config):
        assert serves_family_as_adapter(config, "vllm")
        assert not serves_family_as_adapter(config, "sglang")
        assert engine_adapter_refusal("vllm", config) is None
        reject_unsyncable_config(config, "vllm", adapter_sync=True)

        async_ok = SimpleNamespace(
            rollout_backend="vllm",
            rollout_adapter_dir="/home/keith/halo-scratch/adapters-vllm-8100",
            routing_replay="off",
            model_name="/home/keith/halo-scratch/models/Inkling-2-Mini",
        )
        reject_unadaptable_config(async_ok, config)

        with pytest.raises(ValueError, match="does not support weight sync"):
            reject_unsyncable_config(config, "vllm", adapter_sync=False)
        with pytest.raises(ValueError, match="does not support weight sync"):
            reject_unsyncable_config(config, "sglang", adapter_sync=True)
        with pytest.raises(ValueError, match="rollout_adapter_dir"):
            reject_unadaptable_config(SimpleNamespace(**{**async_ok.__dict__, "rollout_adapter_dir": None}), config)


@pytest.mark.parametrize("family", ["inkling2_loop_text", "inkling2_loop"])
def test_mini_attention_lora_builds_engine_adapter_and_never_pushes_base(family):
    model = _mini_peft(family)

    assert pushes_base(model, adapter_sync=True) is False
    assert pushes_base(model, adapter_sync=False) is True
    assert base_push_refusal(model) == INKLING2_LOOP.weight_sync_refusal

    reject_unadaptable_model(model, _NO_PARALLELISM, VLLMWeightSyncClient)
    serving = resolve_adapter_serving(model)
    assert serving.rank == 8
    assert serving.scaling == 2.0
    assert serving.modules == tuple(sorted(INKLING2_ATTENTION_LINEARS))
    state = {name: param.detach() for name, param in model.named_parameters() if ".lora_" in name}
    wire, config = build_engine_adapter(model, serving, state, {})

    assert config["r"] == 8 and config["lora_alpha"] == 8
    assert config["target_modules"] == sorted(INKLING2_ATTENTION_LINEARS)
    assert wire and all(tensor.dtype == torch.bfloat16 for tensor in wire.values())
    assert all(".model.llm.layers." in key for key in wire)
    layer0 = {key.split(".attn.")[1].split(".")[0] for key in wire if ".layers.0.attn." in key}
    assert layer0 == {"wq_du", "wk_dv", "wv_dv", "wr_du", "wo_ud"}


@pytest.mark.parametrize(
    "module_path",
    [
        "base_model.model.language_model.layers.6.q_message_gate.down_proj",
        "base_model.model.language_model.layers.6.k_message_gate.down_proj",
        "base_model.model.language_model.layers.6.v_message_gate.down_proj",
        "base_model.model.language_model.layers.6.mlp_message_gate.down_proj",
        "base_model.model.language_model.layers.0.self_attn.o_proj.gate_proj",
        "base_model.model.vision_tower.layers.0.self_attn.q_proj",
    ],
    ids=[
        "q-message-gate-down-proj",
        "k-message-gate-down-proj",
        "v-message-gate-down-proj",
        "mlp-message-gate-down-proj",
        "o-proj-gate-proj",
        "vision-q-proj",
    ],
)
def test_mini_refuses_message_gate_down_proj_and_other_non_attention_linears(module_path):
    """Real Inkling-2-Mini message gates end in ``down_proj`` and output gates end in ``gate_proj``; neither may slip
    past the servable-module allowlist."""
    model = _mini_peft("inkling2_loop")
    reasons = unservable_adapter_reasons({"r": 8, "lora_alpha": 16}, [module_path], model, VLLMWeightSyncClient)
    assert any(module_path in reason for reason in reasons), reasons


@pytest.mark.parametrize(
    ("family", "targets", "expected_match"),
    [
        ("inkling2_loop", ["down_proj"], r"message_gate\.down_proj"),
        ("inkling2_loop_text", ["down_proj"], r"message_gate\.down_proj"),
        ("inkling2_loop", ["gate_proj"], r"o_proj\.gate_proj"),
        ("inkling2", ["gate_proj"], r"o_proj\.gate_proj"),
    ],
    ids=["mini-down-proj", "mini-text-down-proj", "mini-gate-proj", "inkling2-gate-proj"],
)
def test_real_peft_model_targeting_down_proj_or_gate_proj_is_refused(family, targets, expected_match):
    model = _mini_peft(family, targets=targets)
    with pytest.raises(ValueError, match=expected_match):
        reject_unadaptable_model(model, _NO_PARALLELISM, VLLMWeightSyncClient)


def test_mini_refuses_expert_lora_under_adapter_sync():
    model = _mini_peft("inkling2_loop")
    expert_reasons = unservable_adapter_reasons(
        {"r": 8, "lora_alpha": 16},
        ["base_model.model.language_model.layers.0.self_attn.o_proj.linear"],
        model,
        VLLMWeightSyncClient,
        expert=ExpertLoraSpec(r=8, alpha=16),
    )
    assert any("no routed-expert adapter" in reason for reason in expert_reasons), expert_reasons


@pytest.mark.parametrize(
    "model_types",
    [INKLING2_LOOP.model_types, ("inkling2_loop",), ("inkling2_loop_text",)],
    ids=["both", "composite", "text"],
)
def test_preflight_accepts_upstream_inkling2_mini_vllm_server_for_adapter_only_sync(upstream_server, model_types):
    verify_server_flags(
        [upstream_server.url], _mini_requirements(model_types=model_types), backend="vllm", connection_timeout=5.0
    )
    verify_adapter_servers([upstream_server.url], _ADAPTER_NEEDS, backend="vllm", connection_timeout=5.0)

    upstream_server.runtime_lora_updating = True
    verify_adapter_servers([upstream_server.url], _ADAPTER_NEEDS, backend="vllm", connection_timeout=5.0)


@pytest.mark.parametrize(
    ("target_modules", "adapted_modules", "refusal_match"),
    [
        (None, INKLING2_ATTENTION_LINEARS, None),
        (["qkvr", "wo_ud"], INKLING2_ATTENTION_LINEARS, None),
        (["wq_du", "wk_dv", "wv_dv", "wr_du", "wo_ud"], INKLING2_ATTENTION_LINEARS, None),
        (["wo_ud"], ("o_proj.linear",), None),
        (["qkvr"], ("q_proj.linear",), None),
        (["wo_ud"], ("q_proj.linear",), r"omit \['qkvr'\]"),
        (["wo_ud"], INKLING2_ATTENTION_LINEARS, r"omit \['qkvr'\]"),
        (["qkvr"], ("o_proj.linear",), r"omit \['wo_ud'\]"),
        ([], INKLING2_ATTENTION_LINEARS, r"omit \['qkvr', 'wo_ud'\]"),
    ],
    ids=[
        "none-wraps-all",
        "packed-qkvr-and-wo-ud",
        "hub-names",
        "wo-ud-alone-covers-o-proj",
        "qkvr-alone-covers-q-proj",
        "wo-ud-omits-qkvr-for-q-proj",
        "wo-ud-omits-qkvr-for-all-attn",
        "qkvr-omits-wo-ud-for-o-proj",
        "empty-target-modules",
    ],
)
def test_vllm_lora_target_modules_filter_is_enforced_by_adapter_preflight(
    upstream_server, target_modules, adapted_modules, refusal_match
):
    upstream_server.lora = {**upstream_server.lora, "target_modules": target_modules}
    needs = AdapterRequirements(rank=16, modules=adapted_modules, live_versions=2)
    if refusal_match is None:
        verify_adapter_servers([upstream_server.url], needs, backend="vllm", connection_timeout=5.0)
    else:
        with pytest.raises(ValueError, match=refusal_match):
            verify_adapter_servers([upstream_server.url], needs, backend="vllm", connection_timeout=5.0)


def test_real_mini_model_adapter_requirements_catch_restricted_server_target_modules(upstream_server):
    """End-to-end check: ``resolve_adapter_serving`` -> ``build_adapter_requirements`` -> ``verify_adapter_servers``."""
    model = _mini_peft("inkling2_loop", targets=["q_proj.linear"])
    serving = resolve_adapter_serving(model)
    assert serving.modules == ("q_proj.linear",)
    async_config = SimpleNamespace(prefetch_depth=1, prefetch_active=lambda: False)
    needs = build_adapter_requirements(serving, async_config)

    upstream_server.lora = {**upstream_server.lora, "target_modules": ["qkvr", "wo_ud"]}
    verify_adapter_servers([upstream_server.url], needs, backend="vllm", connection_timeout=5.0)

    upstream_server.lora = {**upstream_server.lora, "target_modules": ["wo_ud"]}
    with pytest.raises(ValueError, match=r"omit \['qkvr'\]"):
        verify_adapter_servers([upstream_server.url], needs, backend="vllm", connection_timeout=5.0)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ({"tool_call_parser": ""}, "--tool-call-parser"),
        ({"strict_tool_calling": True}, "VLLM_ENFORCE_STRICT_TOOL_CALLING"),
        ({"reasoning_parser": ""}, "--reasoning-parser"),
        ({"returns_token_ids": False}, "--return-tokens-as-token-ids"),
    ],
    ids=["missing-tool-parser", "strict-tool-calling", "missing-reasoning-parser", "missing-token-ids"],
)
def test_upstream_inkling2_mini_preflight_keeps_tool_reasoning_and_token_id_guards_strict(
    upstream_server, mutation, match
):
    for attr, value in mutation.items():
        setattr(upstream_server, attr, value)
    with pytest.raises(ValueError, match=match):
        verify_server_flags([upstream_server.url], _mini_requirements(), backend="vllm", connection_timeout=5.0)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ({"runtime_lora_updating": False}, "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True"),
        ({"runtime_lora_updating": "False"}, "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True"),
        ({"lora": None}, "--enable-lora"),
        ({"lora": {"max_lora_rank": 8, "max_loras": 4, "max_cpu_loras": 4}}, "--max-lora-rank is 8, below"),
        ({"lora": {"max_lora_rank": 32, "max_loras": 1, "max_cpu_loras": 4}}, "--max-loras is 1"),
        ({"lora": {"max_lora_rank": 32, "max_loras": 4, "max_cpu_loras": 1}}, "--max-cpu-loras is 1, below the 2"),
    ],
    ids=["runtime-lora-bool-false", "runtime-lora-str-false", "no-lora", "low-rank", "low-max-loras", "low-cpu-loras"],
)
def test_upstream_inkling2_mini_adapter_preflight_keeps_lora_guards_strict(upstream_server, mutation, match):
    for attr, value in mutation.items():
        setattr(upstream_server, attr, value)
    with pytest.raises(ValueError, match=match):
        verify_adapter_servers([upstream_server.url], _ADAPTER_NEEDS, backend="vllm", connection_timeout=5.0)


@pytest.mark.parametrize(
    ("pushes", "model_types"),
    [
        (True, INKLING2_LOOP.model_types),
        (False, INKLING2.model_types),
        (False, ("qwen3_5_moe",)),
        (False, ()),
    ],
    ids=["mini-pushes-base", "inkling2-needs-toolkit-image", "other-moe-family", "unknown-family"],
)
def test_upstream_server_remains_refused_outside_inkling2_mini_adapter_only_mode(upstream_server, pushes, model_types):
    needs = _mini_requirements(pushes_base=pushes, model_types=model_types)
    with pytest.raises(ValueError, match="toolkit's image"):
        verify_server_flags([upstream_server.url], needs, backend="vllm", connection_timeout=5.0)


def test_sglang_upstream_server_remains_refused_even_for_inkling2_mini_adapter_only():
    fake = FakeSGLangServer()
    try:
        fake.toolkit_image = False
        fake.reasoning_parser = "inkling"
        with pytest.raises(ValueError, match="toolkit's image"):
            verify_server_flags(
                [fake.url],
                _mini_requirements(sampled_token_ids=False),
                backend=SGLangWeightSyncClient.BACKEND_KEY,
                connection_timeout=5.0,
            )
    finally:
        fake.close()


def test_vllm_client_accepts_plain_text_200_for_runtime_lora_load_and_unload(upstream_server, tmp_path):
    adapter_dir = tmp_path / "adapter-0"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 8}), encoding="utf-8")

    client = VLLMWeightSyncClient(base_url=upstream_server.url, connection_timeout=5.0)
    try:
        client.load_adapter("halo-adapter-test-0", {"r": 8, "lora_alpha": 8}, adapter_dir)
        assert client.loaded_adapters() == ["halo-adapter-test-0"]

        client.unload_adapter("halo-adapter-test-0")
        assert client.loaded_adapters() == []

        with pytest.raises(RuntimeError, match="could not unload adapter 'halo-adapter-test-0': HTTP 404"):
            client.unload_adapter("halo-adapter-test-0")
        with pytest.raises(RuntimeError, match="could not load adapter 'missing': HTTP 400"):
            client.load_adapter("missing", {"r": 8, "lora_alpha": 8}, tmp_path / "does-not-exist")
    finally:
        client.close_http_session()


def test_served_base_and_serves_launch_base_match_local_inkling2_mini_path(tmp_path, monkeypatch):
    local_dir = tmp_path / "models" / "Inkling-2-Mini"
    local_dir.mkdir(parents=True)
    alias = tmp_path / "Inkling-2-Mini-link"
    alias.symlink_to(local_dir)
    other_dir = tmp_path / "models" / "Other-Model"
    other_dir.mkdir(parents=True)

    server = _UpstreamInkling2MiniVLLMServer(model_path=str(local_dir))
    client = VLLMWeightSyncClient(base_url=server.url, connection_timeout=5.0)
    try:
        model = _mini_peft("inkling2_loop")
        monkeypatch.setattr(adapter_sync, "weights_read_from", lambda _: f"{local_dir}/")
        monkeypatch.setattr(adapter_sync, "weights_read_at", lambda _: None)

        launch = resolve_launch_base(model, SimpleNamespace(model_name=str(local_dir)))
        served = client.served_base()

        assert served == ServedBase(model_id=str(local_dir), path=str(local_dir), revision=None)
        assert launch == served
        assert serves_launch_base(served, launch)
        assert serves_launch_base(ServedBase(str(local_dir), str(alias), None), launch)
        assert not serves_launch_base(ServedBase(str(local_dir), str(other_dir), None), launch)
        assert not serves_launch_base(ServedBase("wrong-model-id", str(local_dir), None), launch)
    finally:
        client.close_http_session()
        server.close()


def test_adapter_sync_end_to_end_cycle_and_recovery_without_weight_sync_pool(tmp_path, monkeypatch):
    local_dir = tmp_path / "models" / "Inkling-2-Mini"
    local_dir.mkdir(parents=True)
    publish_dir = tmp_path / "adapters-vllm-8100"
    publish_dir.mkdir()

    server = _UpstreamInkling2MiniVLLMServer(model_path=str(local_dir))
    model = _mini_peft("inkling2_loop")
    monkeypatch.setattr(adapter_sync, "weights_read_from", lambda _: str(local_dir))
    monkeypatch.setattr(adapter_sync, "weights_read_at", lambda _: None)

    versions = AdapterVersions()
    routes = AdapterRoutes(VLLMWeightSyncClient.is_adapter_missing)
    serving = resolve_adapter_serving(model)
    launch = resolve_launch_base(model, SimpleNamespace(model_name=str(local_dir)))
    sync = AdapterSync(
        serving,
        versions,
        routes,
        launch,
        base_refusal=base_push_refusal(model),
        adapter_dir=str(publish_dir),
    )
    sync.servers = AdapterServers([server.url], client_cls=VLLMWeightSyncClient, connection_timeout=5.0)
    trainer = SimpleNamespace(model=model)
    try:
        # Step 1: initial adapter sync against launch base with pool=None (no NCCL group).
        sync.sync(trainer, pool=None)
        first = versions.current
        assert first is not None and first.startswith(ADAPTER_NAME_PREFIX)
        assert list(server.adapters) == [first]
        saved_first = Path(server.adapters[first])
        assert saved_first == publish_dir / first
        assert (saved_first / "adapter_config.json").is_file()
        first_tensors = load_file(saved_first / "adapter_model.safetensors")
        first_b_keys = [key for key in first_tensors if ".lora_B." in key]
        assert first_b_keys and all(first_tensors[key].abs().max().item() > 0 for key in first_b_keys)

        # Mutate the live adapter weights so Step 2 ships genuinely different nonzero tensors.
        with torch.no_grad():
            for name, param in model.named_parameters():
                if ".lora_B." in name:
                    param.add_(0.25)

        # Step 2: next sync loads the updated weights and retires the unheld predecessor (plain-text 200 unload).
        sync.sync(trainer, pool=None)
        second = versions.current
        assert second is not None and second != first
        assert list(server.adapters) == [second]
        assert not (publish_dir / first).exists()
        saved_second = publish_dir / second
        assert saved_second.is_dir()
        second_tensors = load_file(saved_second / "adapter_model.safetensors")
        assert second_tensors.keys() == first_tensors.keys()
        for key in first_b_keys:
            assert second_tensors[key].abs().max().item() > 0
            assert not torch.equal(first_tensors[key], second_tensors[key]), key
            # Scaling=2.0 is folded into B, so +0.25 on lora_B shifts wire B by +0.50 (within bf16 rounding).
            torch.testing.assert_close(
                (second_tensors[key] - first_tensors[key]).float(),
                torch.full_like(second_tensors[key], 0.5, dtype=torch.float32),
                rtol=0.0,
                atol=0.02,
            )

        # Server restart between syncs: recover reloads current version directly without a pool.
        server.restart()
        assert server.adapters == {}
        sync.recover(pool=None)
        assert list(server.adapters) == [second]
    finally:
        sync.reset()
        server.close()


def test_serve_inkling2_mini_script_defaults_to_loopback_host():
    script = (REPO_ROOT / "scripts/serve_inkling2_mini_vllm.sh").read_text(encoding="utf-8")
    assert 'VLLM_HOST="${VLLM_HOST:-127.0.0.1}"' in script
    assert "verify_running_container" in script


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
