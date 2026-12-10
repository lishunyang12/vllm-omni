# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""CUDA Refiner affine epilogue with the original PyTorch RMS reduction."""

import torch
from vllm.triton_utils import tl, triton

from vllm_omni.platforms import current_omni_platform


@triton.jit
def _affine_epilogue(
    x,
    inv_rms,
    scale,
    selector,
    residual,
    out,
    WIDTH: tl.constexpr,
    SEQ: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    SELECT: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = col < WIDTH
    offset = row * WIDTH + col
    value = tl.load(x + offset, valid, 0).to(tl.float32)
    factor = tl.load(inv_rms + row)
    scale_row = tl.load(selector + row % SEQ) if SELECT else 0
    multiplier = tl.load(scale + scale_row * SCALE_STRIDE + col, valid, 0)
    delta = (value * factor * multiplier).to(tl.bfloat16)
    if ADD_RESIDUAL:
        delta = tl.load(residual + offset, valid, 0).to(tl.float32) + delta.to(tl.float32)
    tl.store(out + offset, delta, valid)


def try_refiner_affine(x, scale, residual, selector) -> torch.Tensor | None:
    """Return the fast result for supported video/audio layouts."""
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim < 2
        or not x.is_contiguous()
        or not x.numel()
        or (x.numel() < 8_000_000 and selector is None and residual is None)
        or scale.device != x.device
        or scale.dtype != torch.float32
        or scale.shape[-1:] != x.shape[-1:]
        or scale.stride(-1) != 1
    ):
        return None
    if selector is None:
        if scale.ndim != 1:
            return None
    elif (
        scale.ndim != 2
        or selector.shape != x.shape[-2:-1]
        or selector.dtype != torch.int64
        or selector.device != x.device
        or not selector.is_contiguous()
    ):
        return None
    if residual is not None and (
        residual.shape != x.shape
        or residual.dtype != x.dtype
        or residual.device != x.device
        or not residual.is_contiguous()
    ):
        return None

    inv_rms = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    out = torch.empty_like(x)
    rows, width = x.numel() // x.shape[-1], x.shape[-1]
    block = 512
    with current_omni_platform.device(x.device):
        _affine_epilogue[(rows, triton.cdiv(width, block))](
            x,
            inv_rms,
            scale,
            selector,
            residual,
            out,
            width,
            x.shape[-2],
            scale.stride(0),
            selector is not None,
            residual is not None,
            block,
            enable_fp_fusion=False,
        )
    return out
