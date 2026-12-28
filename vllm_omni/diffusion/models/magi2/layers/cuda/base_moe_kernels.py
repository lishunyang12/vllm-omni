# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
# ruff: noqa: N803

"""Routed-expert grouped GEMMs for the released MAGI-2 weight layout.

The released checkpoint stores each expert's gate rows before its up rows
(``W_gate_up [experts, 2 * F, D]``) and the down projection as ``W_down
[experts, D, F]``. The MAGI-2 Preview kernels in ``fused_moe_kernels`` read
gate / up as interleaved row pairs, which would need a second copy of the
largest weights of the model; these kernels read the released layout in place.

Both are the BF16 grouped GEMM adapted from SGLang's Apache-2.0 implementation
at ``d533d3bf464d280f180e18d4d396e613a5998502`` (see ``fused_moe_kernels``).

Numerics, compared with the per-expert reference loop of the model: the gate
and up GEMMs keep their FP32 accumulators through SwiGLU7 instead of rounding
them to BF16 first, and each route is weighted and summed over a token's
routes in FP32 before the one BF16 rounding of the output. The result is not
bit-identical to the reference loop; it is closer to the exact value.
"""

from __future__ import annotations

from functools import cache, lru_cache

import torch
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms import current_omni_platform

from ... import base_policy
from . import base_sm103
from .mh_moe import _align_bf16_routes

try:  # Triton's precise exp; ``tl.sigmoid`` lowers to the 29-ULP ex2 approximation.
    from triton.language.extra import libdevice as _tl_libdevice
except ImportError:  # pragma: no cover - non-CUDA Triton builds
    _tl_libdevice = None

logger = init_logger(__name__)

_HAS_PRECISE_EXP = _tl_libdevice is not None and hasattr(_tl_libdevice, "exp")

_BLOCK_M = 128
_GROUP_M = 16
# (gate/up BLOCK_N, gate/up BLOCK_K, down BLOCK_N, down BLOCK_K, num_warps, num_stages), in preference order.
# Later entries need less shared memory.
_TILE_CANDIDATES: tuple[tuple[int, int, int, int, int, int], ...] = (
    (64, 64, 128, 64, 4, 3),
    (64, 32, 128, 32, 4, 3),
    (64, 32, 64, 32, 4, 2),
)
_RESOLVED_TILES: dict[tuple[torch.device, torch.dtype, int, int], tuple[int, int, int, int, int, int]] = {}

# The gate/up output ``[routes, F]`` is the largest temporary. Tokens are
# processed in chunks that keep it under this size.
_MAX_INTERMEDIATE_BYTES = 4 << 30


@triton.jit
def _grouped_pid(pid, EM, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, GROUP_M: tl.constexpr):
    # Group program ids so neighbouring programs share an expert's weights in L2.
    num_pid_m = tl.cdiv(EM, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit
def _routed_gate_up_kernel(
    a_ptr,
    b_ptr,
    scale_ptr,
    c_ptr,
    sorted_route_ids_ptr,
    expert_ids_ptr,
    num_padded_ptr,
    F,
    K,
    EM,
    num_routes,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    W8A16: tl.constexpr,
    top_k: tl.constexpr,
    precise_exp: tl.constexpr,
    GATHER: tl.constexpr = False,
):
    """``C[route] = bf16(swiglu7(A[route // top_k] @ gate^T, A[route // top_k] @ up^T))``.

    ``B`` is ``[experts, 2 * F, K]``: the gate rows, then the up rows. Both
    GEMMs accumulate in FP32 and stay FP32 through the activation.
    On the SM103 path a 3D descriptor reads both planes of an expert
    for one wider dot. Keep the pair axis when splitting the accumulator
    to avoid spilling registers during the activation.
    """

    pid_m, pid_n = _grouped_pid(tl.program_id(axis=0), EM, F, BLOCK_M, BLOCK_N, GROUP_M)
    if pid_m * BLOCK_M >= tl.load(num_padded_ptr):
        return
    offs_route = tl.load(sorted_route_ids_ptr + pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)).to(tl.int64)
    route_mask = offs_route < num_routes
    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K)
    if GATHER:
        src = tl.where(route_mask, offs_route // top_k, 0).to(tl.int32)
        pair = tl.zeros((BLOCK_M, 2 * BLOCK_N), dtype=tl.float32)
        for offset in range(0, 512, BLOCK_K):
            a = a_ptr.gather(src, offset)
            tile = b_ptr.load([expert.to(tl.int32) * 2, pid_n * BLOCK_N, offset])
            pair = tl.dot(a, tl.trans(tl.reshape(tile, (2 * BLOCK_N, BLOCK_K))), pair)
        paired = tl.reshape(pair, (BLOCK_M, 1, 2, BLOCK_N))
        first, second = tl.split(tl.permute(paired, (0, 1, 3, 2)))
        gate = tl.reshape(first, (BLOCK_M, BLOCK_N))
        up = tl.reshape(second, (BLOCK_M, BLOCK_N))
    else:
        a_ptrs = a_ptr + (offs_route[:, None] // top_k) * stride_am + offs_k[None, :] * stride_ak
        gate_ptrs = b_ptr + expert * stride_be + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk
        up_ptrs = gate_ptrs + F * stride_bn
        gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, K, BLOCK_K):
            a = tl.load(a_ptrs, mask=route_mask[:, None], other=0.0)
            gate_w = tl.load(gate_ptrs)
            up_w = tl.load(up_ptrs)
            if W8A16:
                gate_w = gate_w.to(tl.bfloat16)
                up_w = up_w.to(tl.bfloat16)
            gate += tl.dot(a, gate_w)
            up += tl.dot(a, up_w)
            a_ptrs += BLOCK_K * stride_ak
            gate_ptrs += BLOCK_K * stride_bk
            up_ptrs += BLOCK_K * stride_bk

    if W8A16:
        row_scale = scale_ptr + expert * (2 * F) + offs_n
        gate *= tl.load(row_scale)[None, :]
        up *= tl.load(row_scale + F)[None, :]
    gate = tl.minimum(gate, 7.0)
    up = tl.maximum(tl.minimum(up, 7.0), -7.0)
    if precise_exp:
        sigmoid = 1.0 / (1.0 + _tl_libdevice.exp(-1.702 * gate))
    else:
        sigmoid = tl.sigmoid(1.702 * gate)
    hidden = (gate * sigmoid * (up + 1.0)).to(tl.bfloat16)
    if GATHER:
        c_ptr.store([pid_m * BLOCK_M, pid_n * BLOCK_N], hidden)
    else:
        c_ptrs = c_ptr + offs_route[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, hidden, mask=route_mask[:, None])


@triton.jit
def _routed_down_kernel(
    a_ptr,
    b_ptr,
    scale_ptr,
    c_ptr,
    route_weights_ptr,
    sorted_route_ids_ptr,
    expert_ids_ptr,
    num_padded_ptr,
    N,
    K,
    EM,
    num_routes,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    W8A16: tl.constexpr,
    GATHER: tl.constexpr = False,
):
    """``C[route] = (A[route] @ down^T) * weight[route]`` in FP32. ``B`` is ``[experts, N, K]``."""

    pid_m, pid_n = _grouped_pid(tl.program_id(axis=0), EM, N, BLOCK_M, BLOCK_N, GROUP_M)
    if pid_m * BLOCK_M >= tl.load(num_padded_ptr):
        return
    offs_route = tl.load(sorted_route_ids_ptr + pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)).to(tl.int64)
    route_mask = offs_route < num_routes
    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K)
    if GATHER:
        weight_row = expert.to(tl.int32) * N + pid_n * BLOCK_N
    else:
        a_ptrs = a_ptr + offs_route[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + expert * stride_be + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for offset in range(0, K, BLOCK_K):
        if GATHER:
            a = a_ptr.load([pid_m * BLOCK_M, offset])
            weight = b_ptr.load([weight_row, offset]).T
        else:
            a = tl.load(a_ptrs, mask=route_mask[:, None], other=0.0)
            weight = tl.load(b_ptrs)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        if W8A16:
            weight = weight.to(tl.bfloat16)
        accumulator += tl.dot(a, weight)
    if W8A16:
        accumulator *= tl.load(scale_ptr + expert * N + offs_n)[None, :]
    accumulator *= tl.load(route_weights_ptr + offs_route, mask=route_mask, other=0.0)[:, None]
    c_ptrs = c_ptr + offs_route[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, accumulator, mask=route_mask[:, None])


def routed_experts_supported(x: torch.Tensor, w_gate_up: torch.Tensor, w_down: torch.Tensor) -> bool:
    """Whether :func:`routed_experts_bf16` can run these tensors."""

    if not HAS_TRITON or x.device.type != "cuda":
        return False
    if x.dtype != torch.bfloat16 or w_gate_up.dtype != w_down.dtype:
        return False
    if w_gate_up.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        return False
    if x.ndim != 3 or w_gate_up.ndim != 3 or w_down.ndim != 3:
        return False
    if x.device != w_gate_up.device or x.device != w_down.device or w_down.shape[0] != w_gate_up.shape[0]:
        return False
    if w_gate_up.dtype == torch.float8_e4m3fn:
        capability = current_omni_platform.get_device_capability(x.device.index)
        if capability is None or (capability.major, capability.minor) < (8, 9):
            return False
    d_head, d_expert = x.shape[-1], w_down.shape[-1]
    if w_gate_up.shape[1:] != (2 * d_expert, d_head) or w_down.shape[1] != d_head:
        return False
    # The kernels load whole weight tiles without bounds masks.
    return d_head % 128 == 0 and d_expert % 128 == 0


@cache
def _gather_descriptor(device: torch.device):
    """Require native SM103 and both the host and device sides of Triton TMA gather."""
    if not HAS_TRITON or not _HAS_PRECISE_EXP or not base_policy.sm103(device):
        return None
    if not hasattr(getattr(tl, "tensor_descriptor", None), "gather"):
        return None
    try:
        from triton.tools.tensor_descriptor import TensorDescriptor
    except ImportError:
        return None
    return getattr(TensorDescriptor, "from_tensor", None)


@lru_cache(maxsize=1)
def _allocation_limit(device: torch.device, reserved: int) -> int:
    """Refresh driver headroom when the allocator grows or releases its device pool."""
    free, total = current_omni_platform.get_device_memory(device)
    fraction = getattr(torch.get_device_module(device), "get_per_process_memory_fraction", None)
    if fraction is None:
        return 0
    return min(free + reserved, int(total * fraction(device)))


def reset_workspace_budget() -> None:
    """Recheck other processes' memory use on the first MoE layer of each forward."""
    _allocation_limit.cache_clear()


def _headroom(device: torch.device) -> int:
    reserved = torch.accelerator.memory_reserved(device)
    return max(0, _allocation_limit(device, reserved) - torch.accelerator.memory_allocated(device))


def _gather_budget(device: torch.device) -> int:
    """Allow room for split projections, their half-size FP32 output, and 1 GiB for routing."""
    available = _headroom(device)
    for size in (4 * _MAX_INTERMEDIATE_BYTES, _MAX_INTERMEDIATE_BYTES):
        if size + size // 2 + (1 << 30) <= available:
            return size
    return 0


def _gather_chunk(
    x: torch.Tensor,
    probabilities: torch.Tensor,
    indices: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    max_intermediate_bytes: int | None,
) -> int:
    """Select the BF16 U4 or U8 layout and budget physical rows including expert padding."""
    tokens, heads, width = x.shape
    num_experts = heads * 256
    if (
        tokens < 4096
        or heads not in (2, 4)
        or width != 512
        or not base_sm103.sm103_inference(x)
        or probabilities.shape != (heads, tokens, 8)
        or indices.shape != probabilities.shape
        or probabilities.dtype != torch.float32
        or indices.dtype not in (torch.int32, torch.int64)
        or w_gate_up.shape != (num_experts, 4096, 512)
        or w_down.shape != (num_experts, 512, 2048)
        or x.dtype != torch.bfloat16
        or w_gate_up.dtype != x.dtype
        or w_down.dtype != x.dtype
        or any(t.device != x.device for t in (probabilities, indices, w_gate_up, w_down))
        or any(not t.is_contiguous() or t.data_ptr() % 16 for t in (x, w_gate_up, w_down))
        or _gather_descriptor(x.device) is None
    ):
        return 0
    limit = _gather_budget(x.device)
    if max_intermediate_bytes is not None:
        limit = min(limit, max_intermediate_bytes)
    capacity = limit // (w_down.shape[-1] * x.element_size())
    routes_per_token = probabilities.shape[0] * probabilities.shape[-1]
    available = capacity - w_down.shape[0] * (_BLOCK_M - 1)
    return max(0, min(tokens, available // routes_per_token // 1024 * 1024))


def _launch(
    hidden: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    intermediate: torch.Tensor,
    routed: torch.Tensor,
    route_weights: torch.Tensor,
    routes: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    top_k: int,
    gate_up_scale: torch.Tensor | None,
    down_scale: torch.Tensor | None,
    tiles: tuple[int, int, int, int, int, int],
    gather: bool = False,
) -> None:
    sorted_ids, expert_ids, num_padded = routes
    block_n, block_k, down_block_n, down_block_k, num_warps, num_stages = tiles
    d_head, d_expert = hidden.shape[1], intermediate.shape[1]
    num_routes, capacity = routed.shape[0], sorted_ids.numel()
    descriptor = _gather_descriptor(hidden.device) if gather else None
    if gather and descriptor is None:
        raise RuntimeError("MAGI-2 gather launch requires Triton tensor descriptors")
    _routed_gate_up_kernel[(triton.cdiv(capacity, _BLOCK_M) * triton.cdiv(d_expert, block_n),)](
        descriptor(hidden, [1, block_k]) if descriptor else hidden,
        descriptor(w_gate_up.view(-1, d_expert, d_head), [2, block_n, block_k]) if descriptor else w_gate_up,
        gate_up_scale,
        descriptor(intermediate, [_BLOCK_M, block_n]) if descriptor else intermediate,
        sorted_ids,
        expert_ids,
        num_padded,
        d_expert,
        d_head,
        capacity,
        num_routes,
        hidden.stride(0),
        hidden.stride(1),
        w_gate_up.stride(0),
        w_gate_up.stride(1),
        w_gate_up.stride(2),
        intermediate.stride(0),
        intermediate.stride(1),
        BLOCK_M=_BLOCK_M,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=_GROUP_M,
        W8A16=gate_up_scale is not None,
        top_k=top_k,
        precise_exp=_HAS_PRECISE_EXP,
        GATHER=gather,
        num_warps=num_warps,
        num_stages=2 if gather else num_stages,
    )
    _routed_down_kernel[(triton.cdiv(capacity, _BLOCK_M) * triton.cdiv(d_head, down_block_n),)](
        descriptor(intermediate, [_BLOCK_M, down_block_k]) if descriptor else intermediate,
        descriptor(w_down.view(-1, d_expert), [down_block_n, down_block_k]) if descriptor else w_down,
        down_scale,
        routed,
        route_weights,
        sorted_ids,
        expert_ids,
        num_padded,
        d_head,
        d_expert,
        capacity,
        num_routes,
        intermediate.stride(0),
        intermediate.stride(1),
        w_down.stride(0),
        w_down.stride(1),
        w_down.stride(2),
        routed.stride(0),
        routed.stride(1),
        BLOCK_M=_BLOCK_M,
        BLOCK_N=down_block_n,
        BLOCK_K=down_block_k,
        GROUP_M=_GROUP_M,
        W8A16=gate_up_scale is not None,
        GATHER=gather,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def routed_experts_bf16(
    x: torch.Tensor,
    probabilities: torch.Tensor,
    indices: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    gate_up_scale: torch.Tensor | None = None,
    down_scale: torch.Tensor | None = None,
    max_intermediate_bytes: int | None = None,
) -> torch.Tensor:
    """Weighted sum of every token's routed experts.

    ``x`` is ``[tokens, heads, D]`` BF16, ``probabilities`` / ``indices`` are
    ``[heads, tokens, top_k]`` with head-local expert ids, ``w_gate_up`` is
    ``[heads * experts, 2 * F, D]`` and ``w_down`` ``[heads * experts, D, F]``.
    Returns ``[tokens, heads, D]`` BF16.

    Gather keeps the BF16 intermediate in expert-sorted physical row order,
    then scatters down-projection results back into token-major top-k slots.
    The original FP32 weighting, reduction and final BF16 cast remain shared.
    The 4 or 16 GiB bound includes the intermediate's padded rows only.
    """

    if not routed_experts_supported(x, w_gate_up, w_down):
        raise ValueError("unsupported MAGI-2 routed-expert tensors")
    for weight, scale in ((w_gate_up, gate_up_scale), (w_down, down_scale)):
        if weight.dtype == torch.float8_e4m3fn:
            if (
                scale is None
                or scale.shape != weight.shape[:-1]
                or scale.dtype != torch.float32
                or scale.device != weight.device
                or not scale.is_contiguous()
            ):
                raise ValueError("FP8 expert banks require contiguous FP32 row scales on the same device")
        elif scale is not None:
            raise ValueError("BF16 expert banks do not use FP8 scales")
    num_tokens, num_heads, d_head = x.shape
    top_k = probabilities.shape[-1]
    num_experts = w_gate_up.shape[0]
    if num_experts % num_heads:
        raise ValueError("the expert bank must divide by the local MoE heads")
    d_expert = w_down.shape[-1]
    output = torch.empty_like(x)
    if num_tokens == 0:
        return output
    head_offsets = torch.arange(0, num_experts, num_experts // num_heads, device=x.device, dtype=torch.int32)
    bytes_per_token = num_heads * top_k * d_expert * x.element_size()
    gather_chunk = _gather_chunk(x, probabilities, indices, w_gate_up, w_down, max_intermediate_bytes)
    limit = _MAX_INTERMEDIATE_BYTES if max_intermediate_bytes is None else max_intermediate_bytes
    if not gather_chunk and max_intermediate_bytes is None and base_sm103.sm103_inference(x):
        limit = min(limit, max(64 << 20, _headroom(x.device) // 2))
    chunk = gather_chunk or max(1, min(num_tokens, limit // bytes_per_token))

    cache_key = (x.device, w_gate_up.dtype, d_head, d_expert)
    candidates = _TILE_CANDIDATES
    resolved = _RESOLVED_TILES.get(cache_key)
    if resolved is not None:
        candidates = candidates[candidates.index(resolved) :]

    for start in range(0, num_tokens, chunk):
        rows = min(chunk, num_tokens - start)
        # Routes are token-major (token * heads + head), so both GEMMs address
        # ``x`` and the output in their [tokens, heads] layout.
        token_major = indices[:, start : start + rows].transpose(0, 1)
        route_ids = token_major.to(torch.int32, memory_format=torch.contiguous_format) + head_offsets.view(1, -1, 1)
        route_weights = probabilities[:, start : start + rows].transpose(0, 1).reshape(-1).contiguous().float()
        keys = route_ids.view(rows * num_heads, top_k)
        if gather_chunk and rows >= 4096:
            from .base_rows_sm103 import align_routes

            routes = align_routes(keys, num_heads)
        else:
            routes = _align_bf16_routes(keys, num_experts, _BLOCK_M)
        num_routes = rows * num_heads * top_k
        hidden = x[start : start + rows].reshape(rows * num_heads, d_head)
        if gather_chunk and base_sm103.experts(
            hidden, w_gate_up, w_down, route_weights, routes, output[start : start + rows]
        ):
            continue
        intermediate_rows = routes[0].numel() if gather_chunk else num_routes
        intermediate = torch.empty((intermediate_rows, d_expert), device=x.device, dtype=x.dtype)
        routed = torch.empty((num_routes, d_head), device=x.device, dtype=torch.float32)
        while True:
            tiles = (128, 64, 128, 64, 4, 3) if gather_chunk else candidates[0]
            try:
                _launch(
                    hidden,
                    w_gate_up,
                    w_down,
                    intermediate,
                    routed,
                    route_weights,
                    routes,
                    top_k,
                    gate_up_scale,
                    down_scale,
                    tiles,
                    gather=bool(gather_chunk),
                )
            except triton.runtime.errors.OutOfResources as error:
                if gather_chunk:
                    logger.warning("MAGI-2 TMA gather exceeds device resources (%s), using regular tiles", error)
                    gather_chunk = 0
                    continue
                # Rejected before launch, so no output was written.
                if len(candidates) == 1:
                    raise
                logger.warning(
                    "MAGI-2 routed-expert tile %s exceeds device resources (%s); trying the next", tiles, error
                )
                candidates = candidates[1:]
                continue
            if not gather_chunk:
                _RESOLVED_TILES[cache_key] = tiles
            break
        del intermediate
        output[start : start + rows].copy_(routed.view(rows, num_heads, top_k, d_head).sum(dim=2))
        del routed
    return output


__all__ = ["routed_experts_bf16", "routed_experts_supported"]
