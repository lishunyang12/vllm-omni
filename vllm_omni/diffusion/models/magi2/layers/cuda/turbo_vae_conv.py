# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Write activated Turbo features directly into temporally padded Conv3d storage.

Both the residual and activation consume the same rounded BF16 operands as in
the unfused decoder. Tile geometry and convolution layout stay unchanged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms import current_omni_platform

from ...base_policy import sm103
from .turbo_vae_norm import inverse_rms, libdevice

if TYPE_CHECKING:
    from ...turbo_vae import _CausalConv3d, _RMSNorm


def available() -> bool:
    if not HAS_TRITON or not current_omni_platform.is_cuda() or not torch.accelerator.is_available():
        return False
    if not hasattr(libdevice, "exp") or not hasattr(tl, "div_rn"):
        return False
    return sm103(torch.device(current_omni_platform.device_type, torch.accelerator.current_device_index()))


def supported(x: torch.Tensor) -> bool:
    """Require BCTHW or BTCHW with a valid Triton grid and 32-bit spatial indexing."""
    if (
        not x.is_cuda
        or x.ndim != 5
        or x.dtype != torch.bfloat16
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled()
    ):
        return False
    batch, channels, frames, h, w = x.shape
    return (
        batch == 1
        and 0 < channels <= 65535
        and 0 < frames <= 65535
        and 0 < frames * h * w < 2**31
        and (x.is_contiguous() or x.transpose(1, 2).is_contiguous())
    )


def supported_upsample(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.ndim == 4
        and x.dtype == torch.bfloat16
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled()
        and 0 < x.numel() < 2**29
    )


@triton.jit
def _add_bias(x, bias, stride, block: tl.constexpr):
    pos = tl.program_id(0) * block + tl.arange(0, block)
    row = tl.program_id(1).to(tl.int64)
    index = row * stride + pos
    b = tl.load(bias + row).to(tl.float32)
    y = tl.load(x + index, mask=pos < stride, other=0.0).to(tl.float32)
    tl.store(x + index, (y + b).to(tl.bfloat16), mask=pos < stride)


@triton.jit
def _scale_pad(x, inv, out, plane, frames, sc, st, activation: tl.constexpr, block: tl.constexpr):
    p = tl.program_id(0) * block + tl.arange(0, block)
    t = tl.program_id(1)
    c = tl.program_id(2).to(tl.int64)
    inside = p < plane
    scale = tl.load(inv + t * plane + p, mask=inside, other=0.0)
    data = tl.load(x + c * sc + t * st + p, mask=inside, other=0.0).to(tl.float32)
    v = (data * scale).to(tl.bfloat16)
    if activation == 1:
        f = v.to(tl.float32)
        v = tl.div_rn(f, 1.0 + libdevice.exp(-f)).to(tl.bfloat16)
    elif activation == 2:
        v = tl.where(v < 0.0, 0.0, v).to(tl.bfloat16)
    pos = (c * (frames + 2) + t + 1) * plane + p
    tl.store(out + pos, v, mask=inside)
    if t == 0:
        tl.store(out + pos - plane, v, mask=inside)
    if t == frames - 1:
        tl.store(out + pos + plane, v, mask=inside)


@triton.jit
def _bias_residual(x, bias, residual, plane, frames, sc, st, block: tl.constexpr):
    p = tl.program_id(0) * block + tl.arange(0, block)
    t = tl.program_id(1)
    c = tl.program_id(2).to(tl.int64)
    inside = p < plane
    pos = (c * frames + t) * plane + p
    v = tl.load(x + pos, mask=inside, other=0.0).to(tl.float32)
    b = tl.load(bias + c).to(tl.float32)
    r = tl.load(residual + c * sc + t * st + p, mask=inside, other=0.0).to(tl.float32)
    y = (v + b).to(tl.bfloat16).to(tl.float32)
    tl.store(x + pos, (y + r).to(tl.bfloat16), mask=inside)


def biased_conv(conv: nn.Conv3d, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
    """Round once after the convolution and once after adding bias, before the residual."""
    bias = conv.bias
    if bias is None or bias.dtype != torch.bfloat16 or not bias.is_contiguous():
        y = conv(x)
        return y if skip is None else y + skip
    y = F.conv3d(x, conv.weight, None, conv.stride, conv.padding, conv.dilation, conv.groups)
    _, c, t, h, w = y.shape
    if not y.is_contiguous() or c > 65535 or t > 65535 or y.stride(1) >= 2**31:
        y.add_(bias.view(1, -1, 1, 1, 1))
        return y if skip is None else y + skip
    if (
        skip is not None
        and skip.dtype == y.dtype
        and skip.shape == y.shape
        and (skip.is_contiguous() or skip.transpose(1, 2).is_contiguous())
    ):
        _bias_residual[(triton.cdiv(h * w, 2048), t, c)](
            y, bias, skip, h * w, t, skip.stride(1), skip.stride(2), 2048, num_warps=4
        )
        return y
    _add_bias[(triton.cdiv(y.stride(1), 2048), c)](y, bias, y.stride(1), 2048, num_warps=4)
    return y if skip is None else y + skip


def normalize_and_pad(x: torch.Tensor, eps: float, activation: nn.Module) -> torch.Tensor | None:
    """Write one time replica on each side after the BF16 activation."""
    act = {nn.SiLU: 1, nn.ReLU: 2}.get(type(activation))
    if act is None or not supported(x):
        return None
    _, c, t, h, w = x.shape
    inv = inverse_rms(x, eps)
    out = x.new_empty((1, c, t + 2, h, w))
    _scale_pad[(triton.cdiv(h * w, 2048), t, c)](
        x, inv, out, h * w, t, x.stride(1), x.stride(2), act, 2048, num_warps=4
    )
    return out


def norm_conv(
    norm: _RMSNorm,
    activation: nn.Module,
    conv: _CausalConv3d,
    x: torch.Tensor,
    skip: torch.Tensor | None = None,
) -> torch.Tensor:
    """Write both edge replicas in the same launch as normalization and activation."""
    padded = normalize_and_pad(x, norm.eps, activation) if conv.kernel_size[0] == 3 else None
    if padded is None:
        y = conv(norm(x, activation))
        return y if skip is None else y + skip
    return biased_conv(conv.conv, padded, skip)
