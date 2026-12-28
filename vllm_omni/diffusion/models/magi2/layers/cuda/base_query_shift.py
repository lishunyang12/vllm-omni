# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Guarded BF16 power-of-two scaling for SM103 MAGI-2 dense FA4."""

from __future__ import annotations

import math
from collections import Counter
from functools import partial

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms import current_omni_platform

from .attention_ops import MIN_DENSE_ROWS, DenseAttention, _dense_fa4_kernel, _sm103_schedule

_QK_SHIFT = 12


def _supported(q: torch.Tensor, k: torch.Tensor) -> bool:
    index = q.device.index
    if (
        not HAS_TRITON
        or not q.is_cuda
        or index is None
        or not current_omni_platform.is_cuda()
        or not torch.is_inference_mode_enabled()
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled()
        or torch.compiler.is_compiling()
        or current_omni_platform.is_graph_capturing()
        or index != torch.accelerator.current_device_index()
        or q.shape[1:] not in ((8, 128), (16, 128))
        or k.shape[1:] != (q.size(1) // 8, 128)
        or not 0 < len(q) <= len(k)
        or any(
            t.device != q.device or t.dtype != torch.bfloat16 or not t.is_contiguous() or t.numel() >= 2**31
            for t in (q, k)
        )
    ):
        return False
    return _dense_fa4_kernel(index) is not None


@triton.jit
def _shift_words(src, dst, invalid, n, delta: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    raw = tl.load(src + i, mask=i < n, other=0).to(tl.int32)
    mag = raw & 32767
    exponent = mag >> 7
    bad = (mag != 0) & ((exponent < 87) | (exponent > 135))
    if tl.max(bad.to(tl.int32), 0):
        tl.atomic_or(invalid, 1)
    bits = tl.where((mag == 0) | bad, raw, raw + 128 * delta)
    tl.store(dst + i, bits.to(tl.int16), mask=i < n)


def scaled_attention(
    q: torch.Tensor, k: torch.Tensor, attend: DenseAttention
) -> tuple[torch.Tensor, torch.Tensor, DenseAttention] | None:
    """Return a recoded pair and its compensated FA scale, or reject the entire pair.

    Signed zeros pass unchanged. Unbiased input exponents in [-40,8] leave
    each 128-term dot product on a grid of at least 2**-94 and below 2**26
    in magnitude, even with rounding headroom. Shifting both operands by
    12 bits raises the grid and upper bound by 24 bits. The FP32 scale is
    reduced by the same power before softmax. The two input scans share a
    single flag and the caller retains its original Q and K for fallback.
    """
    if not _supported(q, k):
        return None
    invalid = torch.zeros((), device=q.device, dtype=torch.int32)
    x, y = torch.empty_like(q), torch.empty_like(k)
    for src, dst in ((q, x), (k, y)):
        _shift_words[(triton.cdiv(src.numel(), 2048),)](
            src.view(torch.int16), dst.view(torch.int16), invalid, src.numel(), _QK_SHIFT, 2048, num_warps=4
        )
    if invalid.item():
        return None
    return x, y, partial(attend, softmax_scale=math.ldexp(128**-0.5, -2 * _QK_SHIFT))


class DenseU4:
    """Use all 16 local Q heads and both KV heads in one fixed-length FA4 launch.

    The ordinary CE exchanges, padding and sink correction stay with their existing
    owners. Because the schedule is local, a failed check can fall back on just this
    worker without changing the collective sequence. Cache a verdict, never data.
    """

    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self._shape: tuple[torch.device, int] | None = None
        self._accepted = False

    def run(self, reference, q, k, v):
        if (
            len(q) < MIN_DENSE_ROWS
            or q.shape[1:] != (16, 128)
            or k.shape != (len(q), 2, 128)
            or v.shape != k.shape
            or v.device != q.device
            or v.dtype != q.dtype
            or not v.is_contiguous()
        ):
            self.counts["ineligible"] += 1
            return reference(q, k, v)
        shape = (q.device, len(q))
        if self._shape == shape and not self._accepted:
            self.counts["fallback"] += 1
            return reference(q, k, v)
        attend = _sm103_schedule(len(q), q.device.index, kv_heads=2)
        if attend is None:
            self.counts["fallback"] += 1
            return reference(q, k, v)
        trial = scaled_attention(q, k, attend)
        if trial is None:
            self.counts["qk_rejected"] += 1
            return reference(q, k, v)
        a, b, attend = trial
        self.counts["qk_shifted"] += 1
        if self._shape != shape:
            try:
                out, lse = attend(a, b, v)
            except (AttributeError, TypeError, ValueError):
                self._shape, self._accepted = shape, False
                self.counts["fallback"] += 1
                return reference(q, k, v)
            y, z = reference(q, k, v)
            self._accepted = torch.equal(out.view(torch.int16), y.view(torch.int16)) and torch.equal(
                lse.view(torch.int32), z.view(torch.int32)
            )
            self._shape = shape
            self.counts["verified" if self._accepted else "mismatch"] += 1
            return y, z
        self.counts["dense"] += 1
        return attend(a, b, v)
