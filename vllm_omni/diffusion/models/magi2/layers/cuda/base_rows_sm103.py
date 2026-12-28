# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Row operations for MAGI-2 Base on SM103."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import tl, triton

from . import base_mhc_kernels as mhc
from .base_sm103 import get_kernel, sm103_inference
from .mh_moe import _HAS_PRECISE_EXP, _MAX_FINITE_FP32, _MIN_FINITE_FP32, _allocate_bf16_route_buffers, _tl_libdevice

if TYPE_CHECKING:
    from ...modeling_magi2_base import ForwardContext, Magi2BaseMoELayer

_VERDICTS: dict[tuple[torch.device, int, int, int], bool] = {}


@cache
def _side(device: torch.device) -> torch.Stream:
    return torch.Stream(device=device)


def mhc_project(s: torch.Tensor, proj: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return the FP32 mean square and raw coefficients, keeping the cuBLAS path for split modalities.

    The CUDA kernel visits K in order, with two independent FP32 accumulators per instruction.
    Check the first real input of each shape because cuBLAS can select a different reduction.
    Both outputs are allocated on the caller stream. It joins the side stream before releasing
    the inputs, including on a launch error.
    """
    from ...modeling_magi2_base import Magi2BaseGroupedLinear

    if (
        type(proj) is not Magi2BaseGroupedLinear
        or proj.num_modality != 1
        or proj.tp_group.world_size != 1
        or s.shape[1:] != (4, 6144)
        or not 16384 <= s.size(0) <= 65536
        or not s.is_contiguous()
        or s.dtype != torch.bfloat16
        or not sm103_inference(s)
        or torch.is_autocast_enabled()
        or torch.get_float32_matmul_precision() != "highest"
        or s.data_ptr() % 16
        or not hasattr(torch.Stream, "native_handle")
    ):
        return None
    weight = proj.weight
    if (
        weight.shape != (24, 24576)
        or weight.dtype != torch.float32
        or weight.device != s.device
        or not weight.is_contiguous()
    ):
        return None
    rows = s.size(0)
    main = torch.accelerator.current_stream(s.device)
    key = (s.device, main.native_handle, rows, weight.data_ptr() % 256)
    verdict = _VERDICTS.get(key)
    if verdict is False:
        return None
    kernel = get_kernel("magi2_mhc_project")
    if kernel is None:
        return None
    paired = weight.view(12, 2, 24576).transpose(1, 2).contiguous()
    out = weight.new_empty((rows, 24))
    mean = weight.new_empty((rows,))
    side = _side(s.device)
    side.wait_stream(main)
    try:
        status = kernel(s.data_ptr(), paired.data_ptr(), out.data_ptr(), rows, main.native_handle)
        if status:
            raise RuntimeError(f"MAGI-2 mHC projection launch failed with status {status}")
        with side:
            mhc._mean_square_kernel[(rows,)](s, mean, None, 24576, s.stride(0), BLOCK_C=2048, num_warps=4)
    finally:
        main.wait_stream(side)
    if verdict is None:
        widened = weight.new_empty((rows, 24576))
        expected_mean = mhc.mhc_mean_square(s, cast_out=widened)
        expected = proj(widened)
        accepted = torch.equal(out.view(torch.int32), expected.view(torch.int32)) and torch.equal(
            mean.view(torch.int32), expected_mean.view(torch.int32)
        )
        _VERDICTS[key] = accepted
        if not accepted:
            return expected_mean, expected
    return mean, out


@triton.jit
def _topk_kernel(x, bias_ptr, probs, ids, count, rows_per_block: tl.constexpr):
    """Keep exact score order using a signed integer key. Signed zeros tie, and NaNs rank first."""
    t = tl.program_id(0) * rows_per_block + tl.arange(0, rows_per_block)
    head = tl.program_id(1)
    j = tl.arange(0, 256)
    row = head * count + t
    mask = t < count
    logits = tl.load(x + row[:, None] * 256 + j[None, :], mask=mask[:, None], other=0.0)
    bias = tl.load(bias_ptr + head * 256 + j)
    clean = tl.minimum(tl.maximum(bias, _MIN_FINITE_FP32), _MAX_FINITE_FP32)
    scores = 1.0 / (1.0 + _tl_libdevice.exp(-logits))
    value = scores + tl.where(bias == bias, clean, bias)[None, :]
    value = tl.where(value == value, value, float("inf"))
    bits = value.to(tl.int32, bitcast=True)
    keys = tl.where(bits < 0, -(bits & 0x7FFFFFFF), bits)
    pos = tl.arange(0, 8)
    winners = tl.zeros((rows_per_block, 8), dtype=tl.int32)
    for k in tl.static_range(8):
        best = tl.max(keys, axis=1)
        winner = tl.min(tl.where(keys == best[:, None], j[None, :], 256), axis=1)
        winners = tl.where(pos[None, :] == k, winner[:, None], winners)
        keys = tl.where(j[None, :] == winner[:, None], -2147483647, keys)
    chosen = tl.load(x + row[:, None] * 256 + winners, mask=mask[:, None], other=0.0)
    top = 1.0 / (1.0 + _tl_libdevice.exp(-chosen))
    denom = tl.zeros((rows_per_block,), dtype=tl.float32)
    for k in tl.static_range(8):
        denom += tl.abs(tl.sum(tl.where(pos[None, :] == k, top, 0.0), axis=1))
    out = top / tl.maximum(denom, 1e-12, propagate_nan=tl.PropagateNan.ALL)[:, None]
    tl.store(probs + row[:, None] * 8 + pos[None, :], out, mask=mask[:, None])
    tl.store(ids + row[:, None] * 8 + pos[None, :], winners.to(tl.int64), mask=mask[:, None])


def route_topk(logits: torch.Tensor, bias: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Specialize the released two- or four-head router without changing its sigmoid or L1 summation."""
    if (
        top_k != 8
        or logits.ndim != 3
        or logits.shape[0] not in (2, 4)
        or logits.shape[2] != 256
        or logits.dtype != torch.float32
        or not logits.is_contiguous()
        or not 1 <= logits.size(1) <= 2**21
        or bias.shape != (logits.shape[0], 256)
        or bias.dtype != torch.float32
        or bias.device != logits.device
        or not bias.is_contiguous()
        or not _HAS_PRECISE_EXP
        or not sm103_inference(logits)
    ):
        return None
    heads, n, _ = logits.shape
    p = logits.new_empty((heads, n, 8))
    ids = logits.new_empty((heads, n, 8), dtype=torch.int64)
    _topk_kernel[(triton.cdiv(n, 4), heads)](logits, bias, p, ids, n, 4, num_warps=1, num_stages=1)
    return p, ids


@triton.jit
def _add_kernel(routed, shared, specific, out, count, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    a = tl.load(routed + i, mask=i < count, other=0.0).to(tl.float32)
    b = tl.load(shared + i, mask=i < count, other=0.0).to(tl.float32)
    c = tl.load(specific + i, mask=i < count, other=0.0).to(tl.float32)
    first = (b + c).to(tl.bfloat16).to(tl.float32)
    tl.store(out + i, (a + first).to(tl.bfloat16), mask=i < count)


def overlap_ffn(layer: Magi2BaseMoELayer, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor | None:
    """Overlap the two local experts with separate transfers on native U4 or U8.

    Only the caller reads the transient CE workspace. The sibling stream reads the retained
    normalized activation and its module weights. Join it before returning to the offloader,
    then protect its output allocations until the caller has submitted both rounded additions.
    """
    from vllm_omni.diffusion.distributed.a2a_permute import ulysses_ce_transient

    from ...modeling_magi2_base import Magi2BaseGroupedLinear, swiglu7_cast

    bank = layer.moe_mlp
    world = bank.ep_group.world_size
    rows = x.size(0)
    if (
        not bank.copy_engine
        or world not in (4, 8)
        or bank.ep_group.group is None
        or (bank.tp_heads, bank.padded_heads, bank.local_heads, bank.d_head) != (16, 16, 16 // world, 512)
        or ctx.split_sizes != [rows] * world
        or not 4096 <= rows <= 65536
        or x.shape != (rows, 6144)
        or x.dtype != torch.bfloat16
        or not sm103_inference(x)
        or any(
            type(proj) is not Magi2BaseGroupedLinear or proj.tp_group.world_size != 1
            for proj in (
                layer.split_linear,
                layer.merge_linear,
                layer.shared_gate_up_proj,
                layer.shared_down_proj,
                layer.modality_gate_up_proj,
                layer.modality_down_proj,
            )
        )
    ):
        return None
    name = bank.ep_group.group.group_name
    main = torch.accelerator.current_stream(x.device)
    side = _side(x.device)
    x = layer.pre_norm(x, ctx.sizes)
    left = layer.split_linear(x).reshape(1, rows, -1, 128)
    try:
        heads = ulysses_ce_transient(left, name, world, side, reverse=False).view(rows * world, bank.local_heads, 512)
        with side:
            shared = layer.shared_down_proj(swiglu7_cast(layer.shared_gate_up_proj(x)))
        main.wait_stream(side)
        result = bank._local_experts(heads)
        del heads, left
        packed = ulysses_ce_transient(result.reshape(1, rows * world, -1, 128), name, world, side, reverse=True)
        with side:
            up = swiglu7_cast(layer.modality_gate_up_proj(x, ctx.sizes))
            specific = layer.modality_down_proj(up, ctx.sizes)
        routed = layer.merge_linear(packed.view(rows, -1))
    finally:
        main.wait_stream(side)
    try:
        out = torch.empty_like(routed)
        _add_kernel[(triton.cdiv(out.numel(), 1024),)](routed, shared, specific, out, out.numel(), 1024, num_warps=4)
        return out
    finally:
        side.wait_stream(main)


@triton.jit
def _restore_heads(keys, experts, per_head, block: tl.constexpr):
    head = tl.program_id(1)
    j = tl.program_id(0) * block + tl.arange(0, block)
    i = head * per_head + j
    value = tl.load(keys + i, mask=j < per_head, other=0).to(tl.int32)
    expert = value + head * 256
    tl.store(experts + i, expert.to(tl.int16), mask=j < per_head)


@triton.jit
def _scatter_routes(experts, order, starts, bases, out, labels, per_head, heads: tl.constexpr, block: tl.constexpr):
    head = tl.program_id(1)
    j = tl.program_id(0) * block + tl.arange(0, block)
    i = head * per_head + j
    mask = j < per_head
    expert = tl.load(experts + i, mask=mask, other=0).to(tl.int32)
    local = tl.load(order + i, mask=mask, other=0).to(tl.int32)
    route = ((local // 8) * heads + head) * 8 + local % 8
    relative = i - tl.load(starts + expert)
    dst = relative + tl.load(bases + expert)
    tl.store(out + dst, route, mask=mask)
    tl.store(labels + dst // 128, expert, mask=mask & (relative % 128 == 0))


def align_routes(route_ids: torch.Tensor, heads: int = 2) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad token-major [heads * tokens, 8] routes for local heads of 256 experts each.

    Each head already has its global offset of 256 * head. Narrowing unsigned keys within
    each head removes that offset. Stable independent sorts reproduce the
    original token order within each expert. Unused capacity retains the same
    route and expert sentinels as the existing alignment path.
    """
    count = route_ids.numel()
    if (
        route_ids.ndim != 2
        or route_ids.size(1) != 8
        or heads not in (2, 4)
        or route_ids.size(0) % heads
        or route_ids.dtype != torch.int32
        or not 32768 <= count < 2**30
        or not route_ids.is_contiguous()
    ):
        raise ValueError("Expected contiguous token-major int32 route IDs for two or four heads with top-k 8")
    per_head = count // heads
    num_experts = heads * 256
    keys = route_ids.view(-1, heads, 8).transpose(0, 1).to(torch.uint8, memory_format=torch.contiguous_format)
    sorted_keys, order = torch.sort(keys.view(heads, -1), stable=True)
    experts = route_ids.new_empty((count,), dtype=torch.int16)
    _restore_heads[(triton.cdiv(per_head, 1024), heads)](sorted_keys, experts, per_head, 1024, num_warps=4)
    bounds = torch.arange(num_experts + 1, device=route_ids.device, dtype=experts.dtype)
    starts = torch.searchsorted(experts, bounds, out_int32=True)
    padded = ((starts[1:] - starts[:-1] + 127) // 128) * 128
    ends = torch.cumsum(padded, dim=0, dtype=torch.int32)
    sorted_ids, labels, total = _allocate_bf16_route_buffers(count, num_experts, 128, route_ids.device)
    sorted_ids.fill_(count)
    labels.fill_(num_experts)
    _scatter_routes[(triton.cdiv(per_head, 512), heads)](
        experts, order, starts, ends - padded, sorted_ids, labels, per_head, heads, 512, num_warps=4
    )
    total.copy_(ends[-1:])
    return sorted_ids, labels, total
