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
from vllm_omni.diffusion.models.vidu_s3.kernels.rope import temporal_rotary, video_rotary
from vllm_omni.diffusion.models.vidu_s3.kernels.shuffle_weighted_sum import shuffle_weighted_sum
from vllm_omni.diffusion.models.vidu_s3.layers import GatedMLP, W4A8Linear
from vllm_omni.diffusion.models.vidu_s3.moe_backbone import (
    AvatarAttentionWorkspace,
    AvatarCaptionKV,
    AvatarPositions,
    GroupedMLP,
    MoEAttention,
)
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
def test_avatar_workspace_keeps_attention_and_returned_kv_exact(sm90_device):
    generator = torch.Generator(device=sm90_device).manual_seed(39)
    heads, dim = 2, 128
    attention = MoEAttention(heads * dim, heads, 4, avatar=True, last=False).to(sm90_device)
    for layer in attention.modules():
        if isinstance(layer, W4A8Linear):
            layer.weight.random_(0, 256, generator=generator)
            layer.group_scale.random_(1, 16, generator=generator)
            layer.channel_scale.uniform_(1e-5, 7e-5, generator=generator)
            layer.inv_smooth.uniform_(0.25, 2.0, generator=generator)

    def rand(*shape):
        return torch.randn(shape, device=sm90_device, dtype=torch.bfloat16, generator=generator)

    position = AvatarPositions(
        video_rotary(((1, 4, 4),), 2, dim, sm90_device, mode="exp"),
        temporal_rotary(10, 5, dim // 4, sm90_device, mode="exp"),
        video_rotary(((2, 4, 4),), 0, dim, sm90_device, mode="exp"),
        temporal_rotary(0, 10, dim // 4, sm90_device, mode="exp"),
        None,
        torch.empty(0, dtype=torch.long, device=sm90_device),
        (),
        11,
    )
    history = tuple(
        (rand(16, heads, dim), rand(16, heads, dim), rand(5, heads, dim), rand(5, heads, dim)) for _ in range(2)
    )
    caption = rand(11, heads * dim)
    workspace: AvatarAttentionWorkspace = {}
    baseline_caption: list[AvatarCaptionKV] = []
    cached_caption: list[AvatarCaptionKV] = []
    for _ in range(3):
        x, audio = rand(16, heads * dim), rand(5, heads * dim)
        old_workspace = workspace.get("video_kv")
        before = attention.avatar(
            x,
            audio,
            None,
            caption,
            position,
            history,
            caption_kv=baseline_caption[0] if baseline_caption else None,
            caption_pending=baseline_caption,
        )
        after = attention.avatar(
            x,
            audio,
            None,
            caption,
            position,
            history,
            caption_kv=cached_caption[0] if cached_caption else None,
            caption_pending=cached_caption,
            workspace=workspace,
        )
        for a, b in zip((*before[:4], *before[4]), (*after[:4], *after[4]), strict=True):
            if a is None or b is None:
                assert a is b
            else:
                assert torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))
        if old_workspace is not None:
            assert workspace["video_kv"] is old_workspace


@torch.inference_mode()
def test_wide_top8_combine_preserves_accumulation_order(sm90_device):
    generator = torch.Generator(device=sm90_device).manual_seed(43)
    tokens, hidden, topk = 2304, 4096, 8
    routed = torch.randn((tokens * topk, hidden), device=sm90_device, dtype=torch.bfloat16, generator=generator)
    permutation = torch.randperm(tokens * topk, device=sm90_device, dtype=torch.int32, generator=generator)
    permutation = permutation.view(tokens, topk)
    permutation[1, -1] = -1
    weights = torch.randn((tokens, topk), device=sm90_device, generator=generator).softmax(-1)
    expected = torch.empty((tokens, hidden), device=sm90_device, dtype=torch.bfloat16)
    actual = torch.empty_like(expected)
    shuffle_weighted_sum(routed, expected, permutation, weights)
    shuffle_weighted_sum(routed, actual, permutation, weights, wide_tile=True)
    assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))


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
