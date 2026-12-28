# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check optional kernel loading and bit-level expert output on SM103."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2.layers.cuda import base_moe_kernels as moe
from vllm_omni.diffusion.models.magi2.layers.cuda import base_sm103 as fast

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.cpu
@pytest.mark.parametrize("entry", ["magi_gate", "magi_bank"])
@pytest.mark.parametrize("failure", ["missing", "timeout", "unsupported"])
def test_native_build_fallback(monkeypatch, failure, entry):
    fast.get_kernel.cache_clear()
    try:
        calls = []
        monkeypatch.setattr(fast.shutil, "which", lambda *a, **kw: None if failure == "missing" else "nvcc")

        def reject(cmd, **kwargs):
            calls.append(Path(kwargs["cwd"]))
            assert "arch=compute_103a,code=sm_103a" in cmd
            assert "--use_fast_math" not in cmd
            if failure == "timeout":
                raise subprocess.TimeoutExpired(cmd, 1)
            raise subprocess.CalledProcessError(1, cmd)

        monkeypatch.setattr(fast.subprocess, "run", reject)
        for _ in range(2):
            assert fast.get_kernel(entry) is None
        assert len(calls) == (0 if failure == "missing" else 1)
        assert all(not work.exists() for work in calls)
    finally:
        fast.get_kernel.cache_clear()


@pytest.mark.cpu
def test_stream_guard_keeps_non_cuda_inputs_on_old_path(monkeypatch):
    monkeypatch.setattr(fast, "get_kernel", lambda name: pytest.fail(name))
    x = torch.empty(1)
    assert not fast.experts(x, x, x, x, (x, x, x), x)


@pytest.mark.cpu
@pytest.mark.parametrize("mismatch", [0, 1])
def test_expert_bank_checks_activation_once_per_device(monkeypatch, mismatch):
    checks = []

    def validate(ptr, stream):
        checks.append((ptr, stream))
        return 0

    bank = SimpleNamespace(check_activation=validate)
    flag = SimpleNamespace(data_ptr=lambda: 55, item=lambda: mismatch)
    monkeypatch.setattr(fast, "get_kernel", lambda name: bank)
    monkeypatch.setattr(torch, "zeros", lambda *args, **kwargs: flag)
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda dev: SimpleNamespace(native_handle=dev.index))
    fast._verified_bank.cache_clear()
    try:
        for i in (0, 1, 0):
            assert fast._verified_bank(torch.device("cuda", i)) is (None if mismatch else bank)
        assert checks == [(55, 0), (55, 1)]
    finally:
        fast._verified_bank.cache_clear()


@pytest.mark.cpu
@pytest.mark.parametrize("heads", [2, 4])
@pytest.mark.parametrize("tiles,blocks", [(1, 1), (5, 3)])
def test_expert_bank_fallback_only_before_launch(monkeypatch, heads, tiles, blocks):
    monkeypatch.setattr(fast, "sm103_inference", lambda x: True)
    monkeypatch.setattr(fast, "current_platform", SimpleNamespace(num_compute_units=lambda _: 3))
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda dev: SimpleNamespace(native_handle=42))
    calls = []
    monkeypatch.setattr(fast, "get_kernel", lambda name: calls.append(name))
    with torch.device("meta"):
        x = torch.empty((heads, 512), dtype=torch.bfloat16)
        gate = x.new_empty((heads * 256, 4096, 512))
        down = x.new_empty((heads * 256, 512, 2048))
        probs = torch.empty(heads * 8, dtype=torch.float32)
        routes = tuple(torch.empty(i, dtype=torch.int32) for i in (tiles * 128, tiles, 1))
        out = x.view(1, heads, 512)
    monkeypatch.setattr(fast, "_verified_bank", lambda dev: None)
    assert not fast.experts(x, gate, down, probs, routes, out)
    assert calls == ["magi_gate", "magi_down"]
    calls.clear()

    def reject(*args):
        assert args[:4] == (blocks, heads * 8, tiles * 128, heads * 256)
        assert args[-1] == 42
        return 7

    monkeypatch.setattr(fast, "_verified_bank", lambda dev: reject)
    with pytest.raises(RuntimeError, match="bank launch failed"):
        fast.experts(x, gate, down, probs, routes, out)
    assert not calls


@pytest.mark.cpu
@torch.inference_mode()
def test_sm103_requires_eager_inference_on_the_active_device(monkeypatch):
    x = SimpleNamespace(device=torch.device("cuda", 2))
    platform = SimpleNamespace(is_graph_capturing=lambda: False)
    monkeypatch.setattr(fast, "HAS_TRITON", True)
    monkeypatch.setattr(fast, "current_omni_platform", platform)
    monkeypatch.setattr(fast.base_policy, "sm103", lambda device: device == x.device)
    monkeypatch.setattr(fast.base_policy, "deterministic", lambda: False)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 2)
    assert fast.sm103_inference(x)
    assert not fast.sm103_inference(SimpleNamespace(device=torch.device("cuda", 1)))
    with torch.inference_mode(False):
        assert not fast.sm103_inference(x)
    for owner, attr, value in (
        (torch.accelerator, "current_device_index", 1),
        (torch.compiler, "is_compiling", True),
        (platform, "is_graph_capturing", True),
        (fast.base_policy, "deterministic", True),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(owner, attr, lambda value=value: value)
            assert not fast.sm103_inference(x)


@pytest.mark.cpu
def test_gather_budget_reuses_cached_blocks_and_respects_process_limit(monkeypatch):
    device = torch.device("cuda", 2)
    gib = 1 << 30
    calls = []

    def memory(dev):
        calls.append(dev)
        return 12 * gib, 64 * gib

    module = SimpleNamespace(get_per_process_memory_fraction=lambda _: 0.5)
    monkeypatch.setattr(moe, "current_omni_platform", SimpleNamespace(get_device_memory=memory))
    monkeypatch.setattr(torch, "get_device_module", lambda _: module)
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda _: 26 * gib)
    moe._allocation_limit.cache_clear()
    try:
        for live, expected in ((7, 16), (8, 4), (25, 4), (26, 0)):
            monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _, live=live: live * gib)
            assert moe._gather_budget(device) == expected * gib
        assert calls == [device]
        monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda _: 16 * gib)
        monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: 4 * gib)
        assert moe._gather_budget(device) == 4 * gib
        assert calls == [device, device]
        moe.reset_workspace_budget()
        assert moe._gather_budget(device) == 4 * gib
        assert calls == [device] * 3
    finally:
        moe._allocation_limit.cache_clear()


@pytest.mark.cpu
def test_gather_u4_chunk_caps_include_all_expert_padding(monkeypatch):
    with torch.device("meta"):
        x = torch.empty((229128, 4, 512), dtype=torch.bfloat16)
        gate = x.new_empty((1024, 4096, 512))
        down = x.new_empty((1024, 512, 2048))
        probs = torch.empty((4, len(x), 8), dtype=torch.float32)
        ids = torch.empty_like(probs, dtype=torch.int32)
    monkeypatch.setattr(moe, "_gather_descriptor", lambda _: object())
    monkeypatch.setattr(fast, "sm103_inference", lambda _: True)
    chunk = moe._gather_chunk
    for size, rows in [(4, 28672), (16, 126976)]:
        monkeypatch.setattr(moe, "_gather_budget", lambda _, size=size: size << 30)
        assert chunk(x, probs, ids, gate, down, None) == rows
        capacity = rows * 32 + 1024 * 127
        assert capacity * 4096 <= (size << 30) < (capacity + 1024 * 32) * 4096
        assert chunk(x, probs, ids, gate, down, 4 << 30) == 28672
        assert chunk(x, probs, ids, gate, down, 256 << 20) == 0
        assert chunk(x, probs, ids, gate[:512], down, None) == 0
        assert chunk(x, probs, ids, gate, down[:512], None) == 0
        assert chunk(x, probs[:2], ids[:2], gate, down, None) == 0
    monkeypatch.setattr(moe, "_gather_budget", lambda _: 0)
    assert chunk(x, probs, ids, gate, down, None) == 0


@pytest.mark.parametrize("heads,chunk", [(2, 61440), (4, 28672)])
@pytest.mark.parametrize("fused_bank", [False, True])
@hardware_test(res={"cuda": ["B200", "H100", "H200"]}, num_cards=1)
@torch.inference_mode()
def test_full_bank_matches_stock_bitwise_on_side_stream(monkeypatch, fused_bank, heads, chunk):
    dev = torch.device("cuda", torch.accelerator.current_device_index())
    if moe._gather_descriptor(dev) is None or not hasattr(torch.Stream, "native_handle"):
        pytest.skip("Requires SM103 and native stream handles")
    if fast.get_kernel("magi_gate") is None or fast.get_kernel("magi_down") is None:
        pytest.skip("Requires nvcc with tcgen05 and TMA gather support")
    if fused_bank:
        assert fast._verified_bank(dev) is not None
        monkeypatch.setattr(fast, "get_kernel", lambda name: pytest.fail(f"unexpected fallback to {name}"))
    else:
        monkeypatch.setattr(fast, "_verified_bank", lambda _: None)
    gen = torch.Generator(device=dev).manual_seed(19)
    stream = torch.Stream(device=dev)
    with stream:
        gate = torch.empty((heads * 256, 4096, 512), dtype=torch.bfloat16, device=dev).normal_(std=0.04, generator=gen)
        down = torch.empty((heads * 256, 512, 2048), dtype=torch.bfloat16, device=dev).normal_(std=0.02, generator=gen)
        expert = fast.experts
        launches = []

        def record(*args):
            ok = expert(*args)
            if ok:
                launches.append(args[0].shape[0] // heads)
            return ok

        monkeypatch.setattr(fast, "experts", record)
        for n, limit, expected in [(4096, 1, [4096]), (4133, 256, [4133]), (chunk + 9, 256, [chunk, 9])]:
            x = torch.randn((n, heads, 512), dtype=torch.bfloat16, device=dev, generator=gen)
            if fused_bank:
                x[0].zero_()
                x[1].fill_(-0.0)
                x[2].mul_(1024.0)
                x[3].mul_(2.0**-125)
            ids = torch.randint(limit, (heads, n, 8), device=dev, generator=gen)
            p = torch.rand((heads, n, 8), device=dev, generator=gen, dtype=torch.float32)
            if limit == 1:
                p[:, 6] = 0
            launches.clear()
            with monkeypatch.context() as patch:
                patch.setattr(moe, "_gather_descriptor", lambda _: None)
                reference = moe.routed_experts_bf16(x, p, ids, gate, down)
                if fused_bank and n == 4133:
                    negative = moe.routed_experts_bf16(-x, p, ids, gate, down)
            assert not launches
            assert torch.isfinite(reference).all()
            with monkeypatch.context() as patch:
                patch.setattr(fast, "experts", lambda *args: False)
                gathered = moe.routed_experts_bf16(x, p, ids, gate, down, max_intermediate_bytes=4 << 30)
            assert torch.equal(gathered.view(torch.int16), reference.view(torch.int16))
            actual = moe.routed_experts_bf16(x, p, ids, gate, down, max_intermediate_bytes=4 << 30)
            assert launches == expected
            assert torch.equal(actual.view(torch.int16), reference.view(torch.int16))
            if fused_bank and n == 4133:
                side = torch.Stream(device=dev)
                side.wait_stream(stream)
                pairs = []
                for _ in range(4):
                    with side:
                        right = moe.routed_experts_bf16(-x, p, ids, gate, down)
                    left = moe.routed_experts_bf16(x, p, ids, gate, down)
                    pairs.append((left, right))
                stream.wait_stream(side)
                for left, right in pairs:
                    assert torch.equal(left.view(torch.int16), reference.view(torch.int16))
                    assert torch.equal(right.view(torch.int16), negative.view(torch.int16))
    stream.synchronize()


@hardware_test(res={"cuda": ["B200", "H100", "H200"]}, num_cards=1)
@torch.inference_mode()
def test_reduce8_matches_fp32_zero_identity_before_bf16_rounding():
    dev = torch.device("cuda", torch.accelerator.current_device_index())
    values = torch.full((24, 512), -1.0, dtype=torch.float32, device=dev)
    probs = torch.zeros((24,), device=dev)
    probs[8:16] = 2.0**-141
    values[16] = 1
    order = torch.arange(24, device=dev, dtype=torch.int32)
    expected = (values * probs[:, None]).view(3, 8, 512).sum(1).bfloat16()
    actual = torch.empty_like(expected)
    fast._reduce8[(3,)](values, order, probs, actual, num_warps=4, enable_fp_fusion=False)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert actual.view(torch.int16)[:, 0].tolist() == [0, -32768, 0]
