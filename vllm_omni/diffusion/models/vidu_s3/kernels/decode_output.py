# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803

"""Materialize the LightVAE decoder's packed RGB chunks without intermediate planes."""

import torch
from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify
from vllm.triton_utils import tl, triton

from vllm_omni.platforms import current_omni_platform


@triton.jit
def _write_rgb_chunk(
    source,
    destination,
    stride_b,
    stride_c,
    stride_t,
    stride_h,
    stride_w,
    frame_offset,
    total_frames,
    elements,
    FRAMES: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    w = index % (2 * WIDTH)
    h = index // (2 * WIDTH) % (2 * HEIGHT)
    frame = index // (4 * HEIGHT * WIDTH) % FRAMES
    channel = index // (4 * HEIGHT * WIDTH * FRAMES) % 3
    batch = index // (12 * HEIGHT * WIDTH * FRAMES)
    packed_channel = channel * 4 + (w % 2) * 2 + h % 2
    source_index = (
        batch * stride_b + packed_channel * stride_c + frame * stride_t + (h // 2) * stride_h + (w // 2) * stride_w
    )
    value = tl.load(source + source_index, index < elements, other=0).to(tl.float32)
    value = tl.where(value < -1.0, -1.0, tl.where(value > 1.0, 1.0, value))
    dest_index = (((batch * 3 + channel) * total_frames + frame + frame_offset) * (2 * HEIGHT) + h) * (2 * WIDTH) + w
    tl.store(destination + dest_index, value, index < elements)


def assemble_decode_output(chunks: list[torch.Tensor], patch_size: int | None) -> torch.Tensor:
    """Concatenate, unpatchify, clamp, and widen BF16 RGB in one output write."""
    first = chunks[0]
    if (
        patch_size != 2
        or first.dtype != torch.bfloat16
        or not first.is_cuda
        or first.shape[1] != 12
        or any(
            chunk.dtype != first.dtype
            or chunk.device != first.device
            or chunk.shape[:2] != first.shape[:2]
            or chunk.shape[3:] != first.shape[3:]
            for chunk in chunks
        )
    ):
        joined = torch.cat(chunks, dim=2)
        if patch_size is not None:
            joined = unpatchify(joined, patch_size=patch_size)
        return joined.clamp(-1.0, 1.0).float()

    batch, _, _, height, width = first.shape
    total_frames = sum(chunk.shape[2] for chunk in chunks)
    output = torch.empty(
        (batch, 3, total_frames, height * 2, width * 2),
        dtype=torch.float32,
        device=first.device,
    )
    frame_offset = 0
    with current_omni_platform.device(first.device):
        for chunk in chunks:
            frames = chunk.shape[2]
            elements = chunk.numel()
            if elements:
                _write_rgb_chunk[(triton.cdiv(elements, 256),)](
                    chunk,
                    output,
                    *chunk.stride(),
                    frame_offset,
                    total_frames,
                    elements,
                    FRAMES=frames,
                    HEIGHT=height,
                    WIDTH=width,
                    BLOCK=256,
                )
            frame_offset += frames
    return output
