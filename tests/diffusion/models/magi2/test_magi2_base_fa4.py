# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check MAGI-2 Base's attention backend selection without requiring a CUDA installation."""

import sys
from dataclasses import dataclass
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.models.magi2 import ear_vae
from vllm_omni.diffusion.models.magi2.layers.cuda import attention_ops as ops

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]

_CUTE = "vllm.vllm_flash_attn.cute"


@pytest.mark.parametrize("mode", ["ordinary", "missing", "unsupported", "reference"])
def test_audio_reference_uses_fixed_length_attention(monkeypatch, mode):
    q, k, v = (Mock(is_cuda=True, device=torch.device("cuda:0")) for _ in range(3))
    monkeypatch.setattr(ear_vae.base_policy, "deterministic", lambda: mode != "ordinary")
    monkeypatch.setattr(ear_vae.current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        ear_vae.current_omni_platform,
        "get_device_capability",
        lambda index: Mock(major=7 if mode == "unsupported" else 10),
    )
    flash, sdpa = Mock(), Mock()
    monkeypatch.setitem(sys.modules, "flash_attn", None if mode == "missing" else Mock(flash_attn_func=flash))
    monkeypatch.setattr(ear_vae.F, "scaled_dot_product_attention", sdpa)
    out = ear_vae._audio_attention(q, k, v)
    if mode == "reference":
        flash.assert_called_once_with(*(x.transpose.return_value for x in (q, k, v)))
        for x in (q, k, v):
            x.transpose.assert_called_once_with(1, 2)
        flash.return_value.transpose.assert_called_once_with(1, 2)
        assert out is flash.return_value.transpose.return_value
        sdpa.assert_not_called()
    else:
        sdpa.assert_called_once_with(q, k, v)
        assert out is sdpa.return_value
        flash.assert_not_called()


@pytest.mark.parametrize(
    "deterministic,available,expected",
    [(True, True, 2), (True, False, 4), (False, True, 4), (False, False, 4)],
)
def test_base_reference_uses_released_attention_when_available(monkeypatch, deterministic, available, expected):
    def resolve(requested=None):
        if requested is None:
            return 4
        assert requested == 2 and deterministic
        if not available:
            raise RuntimeError("FlashAttention 2 is unavailable on this device")
        return requested

    monkeypatch.setattr(ops, "resolve_vllm_flash_attn_version", resolve)
    assert ops.base_flash_attn_version(deterministic=deterministic) == expected


@pytest.mark.parametrize(
    "index,sms,available", [(None, 148, False), (0, 148, False), (1, 131, False), (1, 132, True), (1, 148, True)]
)
def test_fixed_length_requires_validated_device(monkeypatch, index, sms, available):
    interface = Mock()
    monkeypatch.setattr(ops.current_omni_platform, "device_type", "cuda")
    monkeypatch.setitem(sys.modules, f"{_CUTE}.interface", interface)
    monkeypatch.setattr(ops.base_policy, "sm103", lambda device: device == torch.device("cuda:1"))
    monkeypatch.setattr(ops.current_platform, "num_compute_units", lambda _: sms, raising=False)
    kernel = ops._dense_fa4_kernel.__wrapped__(index)
    assert kernel is (interface.flash_attn_func if available else None)


@dataclass
class _Schedule:
    use_2cta_instrs: bool = True
    tile_m: int = 128
    tile_n: int = 128
    q_stage: int = 2
    num_splits: int = 1
    pack_gqa: bool = True
    use_swapab: bool = False
    ex2_emu_freq: int = 0
    is_static_persistent: bool = True
    kv_stage: int = 2
    overlap_sO_sQ: bool = False  # noqa: N815


@pytest.mark.parametrize("kv_heads", [1, 2])
@pytest.mark.parametrize("fault", [None, "signature", "missing_return", "tile", "gqa", "splits", "validation"])
def test_schedule_preserves_tile_and_checks_each_query(monkeypatch, kv_heads, fault):
    def forward(q, k, v, *, config, out, lse, causal, softmax_scale, num_splits, return_lse):
        assert q.shape == (1, 32, 8 * kv_heads, 128) and k.shape == v.shape == (1, 64, kv_heads, 128)
        assert config == _Schedule(is_static_persistent=False, kv_stage=8, overlap_sO_sQ=True)
        assert not causal and num_splits == 1 and return_lse and softmax_scale == 128**-0.5
        return out, lse

    interface = Mock()
    interface._flash_attn_fwd = forward if fault != "signature" else Mock()
    if fault == "missing_return":
        interface._flash_attn_fwd = lambda q, k, v, *, config, out, lse, causal, softmax_scale, num_splits: None
    cute = Mock()
    cute.config.select_fwd_config.return_value = _Schedule(
        tile_n=64 if fault == "tile" else 128,
        pack_gqa=fault != "gqa",
        num_splits=2 if fault == "splits" else 1,
    )
    if fault == "validation":
        cute.config.validate_fwd_config.side_effect = [None, None, ValueError("invalid query stripe")]
    monkeypatch.setitem(sys.modules, _CUTE, cute)
    monkeypatch.setitem(sys.modules, f"{_CUTE}.interface", interface)
    monkeypatch.setattr(ops, "_dense_fa4_kernel", lambda _: object())
    monkeypatch.setattr(ops.current_platform, "num_compute_units", lambda _: 148, raising=False)
    execute = ops._sm103_schedule.__wrapped__(65537, 1, (32, 64), kv_heads=kv_heads)
    if fault is not None:
        assert execute is None
        return
    assert execute is not None and cute.config.validate_fwd_config.call_count == 3
    q = torch.empty(32, 8 * kv_heads, 128, dtype=torch.bfloat16)
    k = torch.empty(64, kv_heads, 128, dtype=torch.bfloat16)
    lse = torch.empty(8 * kv_heads, 32, dtype=torch.float32)
    y, z = execute(q, k, k, q, lse)
    assert y.shape == q.shape and y.data_ptr() == q.data_ptr()
    assert z.shape == lse.shape and z.data_ptr() == lse.data_ptr()


def test_rejects_incomplete_public_fa4_interface(monkeypatch):
    interface = Mock()
    interface.flash_attn_func = lambda q, k, v, *, softmax_scale, causal: None
    monkeypatch.setitem(sys.modules, f"{_CUTE}.interface", interface)
    monkeypatch.setattr(ops.current_omni_platform, "device_type", "cuda")
    monkeypatch.setattr(ops.base_policy, "sm103", lambda _: True)
    monkeypatch.setattr(ops.current_platform, "num_compute_units", lambda _: 148, raising=False)
    assert ops._dense_fa4_kernel.__wrapped__(0) is None
