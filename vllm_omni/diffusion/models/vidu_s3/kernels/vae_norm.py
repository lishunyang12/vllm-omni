# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""Bit-preserving pointwise operations for the Wan VAE decoder."""

import math

import torch
from diffusers.models.autoencoders.autoencoder_kl_wan import (
    DupUp3D,
    WanDecoder3d,
    WanResidualBlock,
    WanRMS_norm,
    WanUpsample,
)
from torch import nn
from torch.nn import functional as F
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice

from vllm_omni.platforms import current_omni_platform


@triton.jit
def _norm_silu_epilogue(
    normalized,
    gamma,
    out,
    elements,
    SPATIAL: tl.constexpr,
    CHANNELS: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(normalized + i, i < elements, 0).to(tl.bfloat16).to(tl.float32)
    gain = tl.load(gamma + i // SPATIAL % CHANNELS, i < elements, 0).to(tl.float32)
    scaled = (value * SCALE).to(tl.bfloat16).to(tl.float32)
    shifted = (scaled * gain).to(tl.bfloat16).to(tl.float32) + 0.0
    activated = tl.div_rn(shifted, 1.0 + libdevice.exp(-shifted))
    tl.store(out + i, activated, i < elements)


class _WanNormSilu(WanRMS_norm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.ndim != 5
            or not x.is_contiguous()
            or not x.numel()
            or self.gamma.device != x.device
            or self.gamma.dtype != x.dtype
        ):
            return F.silu(super().forward(x))

        normalized = F.normalize(x.float(), dim=1)
        output = torch.empty_like(x)
        elements = x.numel()
        block = 1024
        with current_omni_platform.device(x.device):
            _norm_silu_epilogue[(triton.cdiv(elements, block),)](
                normalized,
                self.gamma,
                output,
                elements,
                math.prod(x.shape[2:]),
                x.shape[1],
                self.scale,
                block,
                enable_fp_fusion=False,
            )
        return output


class _ViduNearestUpsample(WanUpsample):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype == torch.bfloat16 and self.mode == "nearest-exact":
            return F.interpolate(
                x,
                size=self.size,
                scale_factor=self.scale_factor,
                mode=self.mode,
                align_corners=self.align_corners,
                recompute_scale_factor=self.recompute_scale_factor,
            )
        return super().forward(x)


@triton.jit
def _repeat_shuffle(
    x,
    out,
    elements,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    CT: tl.constexpr,
    ST: tl.constexpr,
    SS: tl.constexpr,
    REPEAT: tl.constexpr,
    sb: tl.constexpr,
    sc: tl.constexpr,
    st: tl.constexpr,
    sh: tl.constexpr,
    sw: tl.constexpr,
    block: tl.constexpr,
):
    out_t, out_h, out_w = T * ST, H * SS, W * SS
    i = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    t = i // (out_w * out_h) % out_t
    h = i // out_w % out_h
    w = i % out_w
    channel = i // (out_w * out_h * out_t) % CT
    batch = i // (out_w * out_h * out_t * CT)
    expanded = channel * ST * SS * SS + (t % ST) * SS * SS + (h % SS) * SS + w % SS
    src = batch * sb + (expanded // REPEAT) * sc + (t // ST) * st + (h // SS) * sh + (w // SS) * sw
    tl.store(out + i, tl.load(x + src, i < elements, 0), i < elements)


class _ViduDupUp3D(DupUp3D):
    def forward(self, x: torch.Tensor, first_chunk: bool = False) -> torch.Tensor:
        if not x.is_cuda or x.dtype != torch.bfloat16 or not x.numel():
            return super().forward(x, first_chunk)
        b, _, t, h, w = x.shape
        out = x.new_empty((b, self.out_channels, t * self.factor_t, h * self.factor_s, w * self.factor_s))
        with current_omni_platform.device(x.device):
            _repeat_shuffle[(triton.cdiv(out.numel(), 256),)](
                x,
                out,
                out.numel(),
                t,
                h,
                w,
                self.out_channels,
                self.factor_t,
                self.factor_s,
                self.repeats,
                *x.stride(),
                256,
            )
        return out[:, :, self.factor_t - 1 :] if first_chunk else out


def install_decoder_pointwise_fusions(decoder: nn.Module) -> None:
    """Use the exact pointwise paths in the Diffusers Wan decoder."""
    for child in decoder.modules():
        if type(child) is DupUp3D and child.factor > 1:
            child.__class__ = _ViduDupUp3D
            continue
        if type(child) is WanUpsample:
            child.__class__ = _ViduNearestUpsample
            continue
        if type(child) is WanResidualBlock:
            norms = (child.norm1, child.norm2)
        elif type(child) is WanDecoder3d:
            norms = (child.norm_out,)
        else:
            continue
        if type(child.nonlinearity) is not nn.SiLU or not all(
            type(norm) is WanRMS_norm
            and norm.channel_first
            and isinstance(norm.bias, (float, int))
            and norm.bias == 0
            and norm.gamma.is_contiguous()
            for norm in norms
        ):
            continue
        for norm in norms:
            norm.__class__ = _WanNormSilu
        child.nonlinearity = nn.Identity()
