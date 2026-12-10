# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803

"""Assemble the Vidu causal convolution input in one bit-preserving copy."""

import torch
from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d
from torch import nn
from vllm.triton_utils import tl, triton

from vllm_omni.platforms import current_omni_platform


@triton.jit
def _cat_pad_kernel(
    x,
    cache,
    out,
    elements,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    CACHE_T: tl.constexpr,
    OUT_T: tl.constexpr,
    OUT_H: tl.constexpr,
    OUT_W: tl.constexpr,
    LEFT_T: tl.constexpr,
    LEFT_H: tl.constexpr,
    LEFT_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    w = offset % OUT_W - LEFT_W
    h = offset // OUT_W % OUT_H - LEFT_H
    t = offset // (OUT_W * OUT_H) % OUT_T - LEFT_T
    bc = offset // (OUT_W * OUT_H * OUT_T)
    spatial = (offset < elements) & (h >= 0) & (h < H) & (w >= 0) & (w < W)
    in_cache = (t >= 0) & (t < CACHE_T)
    in_x = (t >= CACHE_T) & (t < CACHE_T + T)
    old_index = ((bc * CACHE_T + t) * H + h) * W + w
    new_index = ((bc * T + t - CACHE_T) * H + h) * W + w
    old = tl.load(cache + old_index, spatial & in_cache, other=0)
    new = tl.load(x + new_index, spatial & in_x, other=0)
    value = tl.where(in_cache, old, new)
    tl.store(out + offset, value, offset < elements)


def assemble_causal_input(
    x: torch.Tensor, cache: torch.Tensor, padding: tuple[int, int, int, int, int, int]
) -> torch.Tensor:
    """Equivalent to cat on time, then pad, for contiguous matching inputs."""
    left_w, right_w, left_h, right_h, left_t, right_t = padding
    batch, channels, frames, height, width = x.shape
    cache_frames = cache.shape[2]
    out_t = left_t + cache_frames + frames + right_t
    out_h = left_h + height + right_h
    out_w = left_w + width + right_w
    output = x.new_empty((batch, channels, out_t, out_h, out_w))
    elements = output.numel()
    if elements:
        with current_omni_platform.device(x.device):
            _cat_pad_kernel[(triton.cdiv(elements, 256),)](
                x,
                cache,
                output,
                elements,
                T=frames,
                H=height,
                W=width,
                CACHE_T=cache_frames,
                OUT_T=out_t,
                OUT_H=out_h,
                OUT_W=out_w,
                LEFT_T=left_t,
                LEFT_H=left_h,
                LEFT_W=left_w,
                BLOCK=256,
            )
    return output


class _FusedViduCausalConv3d(WanCausalConv3d):
    def forward(self, x: torch.Tensor, cache_x: torch.Tensor | None = None) -> torch.Tensor:
        padding = self._padding
        if (
            cache_x is not None
            and x.ndim == cache_x.ndim == 5
            and 0 < cache_x.shape[2] <= padding[4]
            and cache_x.shape[:2] == x.shape[:2]
            and cache_x.shape[3:] == x.shape[3:]
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and cache_x.device == x.device
            and cache_x.dtype == x.dtype
            and x.is_contiguous()
            and cache_x.is_contiguous()
            and all(value >= 0 for value in padding)
        ):
            adjusted = (*padding[:4], padding[4] - cache_x.shape[2], padding[5])
            return nn.Conv3d.forward(self, assemble_causal_input(x, cache_x, adjusted))
        return super().forward(x, cache_x)


def install_causal_input_fusion(decoder: nn.Module) -> None:
    """Use the exact padded-input fast path for the Vidu decoder only."""
    for child in decoder.modules():
        if type(child) is WanCausalConv3d:
            child.__class__ = _FusedViduCausalConv3d
