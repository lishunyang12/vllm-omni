# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bitwise regressions for the Vidu S3 Hopper fast paths."""

from __future__ import annotations

import pytest
import torch
from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.vidu_s3.kernels import moe_gemm
from vllm_omni.diffusion.models.vidu_s3.kernels.decode_output import assemble_decode_output
from vllm_omni.diffusion.models.vidu_s3.layers import GatedMLP
from vllm_omni.diffusion.models.vidu_s3.moe_backbone import GroupedMLP
from vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 import rgb24_frames, watermarked_rgb24_frames
from vllm_omni.diffusion.models.vidu_s3.utils import is_nvidia_sm90, watermark_frames

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "H100"})]


@pytest.fixture
def sm90_device():
    device = torch.device("cuda")
    if not is_nvidia_sm90(device):
        pytest.skip("requires NVIDIA SM90")
    return device


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("tensor_parallel", [False, True])
@torch.inference_mode()
def test_quantized_swiglu_matches_separate_ops(sm90_device, monkeypatch, dtype, tensor_parallel):
    generator = torch.Generator(device=sm90_device).manual_seed(17)
    mlp = GatedMLP(256, 384, quantized=True, fuse_quantized_swiglu=True).to(sm90_device)
    for layer in (mlp.linear_fc1, mlp.linear_fc2):
        layer.weight.random_(-64, 64, generator=generator)
        layer.weight_scale.uniform_(1e-3, 0.021, generator=generator)
    if tensor_parallel:
        mlp.tp_group = object()
        monkeypatch.setattr(torch.distributed, "all_reduce", lambda output, group: None)
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    for rows in (0, 193):
        x = torch.randn((2, rows, 512), device=sm90_device, dtype=dtype, generator=generator)[..., ::2]
        actual = mlp(x)
        with monkeypatch.context() as reference:
            reference.setattr(mlp, "fuse_quantized_swiglu", False)
            expected = mlp(x)
        assert torch.equal(actual.view(bits), expected.view(bits))


@pytest.mark.parametrize("tokens", [64, 128])
@torch.inference_mode()
def test_preexpanded_pro_experts_match_packed_weights(sm90_device, monkeypatch, tokens):
    experts, hidden, width = 16, 4096, 512
    generator = torch.Generator(device=sm90_device).manual_seed(22)
    mlp = GroupedMLP(experts, hidden, width).to(sm90_device)
    for layer in (mlp.linear_fc1, mlp.linear_fc2):
        layer.weight.random_(0, 256, generator=generator)
        layer.group_scale.random_(0, 256, generator=generator)
        layer.channel_scale.uniform_(1e-5, 7e-5, generator=generator)
        layer.inv_smooth.uniform_(0.25, 2.0, generator=generator)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=sm90_device, generator=generator)
    scores = torch.randn((tokens, experts), device=sm90_device, generator=generator)
    routes = moe_gemm.dispatch(scores.topk(8).indices, experts)

    packed = mlp(x, routes)
    for layer in (mlp.linear_fc1, mlp.linear_fc2):
        layer.preexpand_for_inference()
        assert layer.weight.dtype == torch.int8
        assert layer.group_scale is None
    with monkeypatch.context() as reference:
        reference.setattr(moe_gemm, "is_nvidia_sm90", lambda device: False)
        expanded = mlp(x, routes)
    tuned = mlp(x, routes)
    assert torch.equal(packed.view(torch.int16), expanded.view(torch.int16))
    assert torch.equal(packed.view(torch.int16), tuned.view(torch.int16))


@torch.inference_mode()
def test_decode_assembly_and_watermarked_rgb_match_eager(sm90_device):
    generator = torch.Generator(device=sm90_device).manual_seed(34)
    chunks = [
        torch.randn((1, 12, frames, 25, 17), device=sm90_device, dtype=torch.bfloat16, generator=generator)
        for frames in (1, 4, 2)
    ]
    expected = unpatchify(torch.cat(chunks, dim=2), patch_size=2).clamp(-1.0, 1.0).float()
    actual = assemble_decode_output(chunks, patch_size=2)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(watermarked_rgb24_frames(actual), rgb24_frames(watermark_frames(expected)))
