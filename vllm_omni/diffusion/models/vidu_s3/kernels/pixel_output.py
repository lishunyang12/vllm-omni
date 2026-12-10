# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803

"""Keep watermark blending in PyTorch on its small rectangle and pack the RGB frame once."""

import torch
from vllm.triton_utils import tl, triton

from vllm_omni.platforms import current_omni_platform

from ..utils import blend_watermark, watermark_mask


@triton.jit
def _pack_rgb(
    video,
    watermark,
    out,
    elements,
    stride_c,
    stride_t,
    stride_h,
    stride_w,
    H: tl.constexpr,
    W: tl.constexpr,
    ROI_H: tl.constexpr,
    ROI_W: tl.constexpr,
    ROI_Y: tl.constexpr,
    ROI_X: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    channel = index % 3
    col = index // 3 % W
    row = index // (3 * W) % H
    frame = index // (3 * W * H)
    valid = index < elements
    in_roi = (row >= ROI_Y) & (row < ROI_Y + ROI_H) & (col >= ROI_X) & (col < ROI_X + ROI_W)
    value = tl.load(
        video + channel * stride_c + frame * stride_t + row * stride_h + col * stride_w,
        valid & ~in_roi,
        other=0,
    )
    value = value * 0.5 + 0.5
    value = tl.where(value < 0.0, 0.0, tl.where(value > 1.0, 1.0, value))
    value = value * 2.0 - 1.0
    value = tl.where(value < -1.0, -1.0, tl.where(value > 1.0, 1.0, value))
    rgb = (value * 127.5 + 127.5).to(tl.uint8)
    roi_index = (((frame * ROI_H + row - ROI_Y) * ROI_W + col - ROI_X) * 3) + channel
    stamped = tl.load(watermark + roi_index, valid & in_roi, other=0)
    tl.store(out + index, tl.where(in_roi, stamped, rgb), valid)


def pack_watermarked_rgb24(video: torch.Tensor) -> torch.Tensor:
    """Produce the original, watermarked uint8 RGB bytes without full-frame temporaries."""
    alpha, y, x = watermark_mask(video)
    roi_h, roi_w = alpha.shape[0] + 1, alpha.shape[1] + 1
    region = video[..., y : y + roi_h, x : x + roi_w].mul(0.5).add(0.5).clamp(0, 1)
    blend_watermark(region, alpha, 0, 0)
    region.mul_(2.0).sub_(1.0)
    watermark = region[0].permute(1, 2, 3, 0).clamp(-1, 1).mul(127.5).add(127.5).byte().contiguous()
    _, _, frames, height, width = video.shape
    output = torch.empty((frames, height, width, 3), dtype=torch.uint8, device=video.device)
    if output.numel():
        with current_omni_platform.device(video.device):
            _pack_rgb[(triton.cdiv(output.numel(), 256),)](
                video,
                watermark,
                output,
                output.numel(),
                *video.stride()[1:],
                H=height,
                W=width,
                ROI_H=roi_h,
                ROI_W=roi_w,
                ROI_Y=y,
                ROI_X=x,
                BLOCK=256,
                enable_fp_fusion=False,
            )
    return output
