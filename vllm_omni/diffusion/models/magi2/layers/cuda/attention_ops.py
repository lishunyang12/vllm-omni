# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""CUDA packed attention with the shared FlashAttention version resolver."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace
from functools import cache, lru_cache
from inspect import signature

import torch
from vllm.logger import init_logger
from vllm.platforms import current_platform

from vllm_omni.diffusion.attention.backends.utils.fa import (
    resolve_vllm_flash_attn_version,
    vllm_flash_attn_varlen_with_lse,
)
from vllm_omni.platforms import current_omni_platform

from ... import base_policy
from ..native.attention_ops import correct_out_lse_with_sink, torch_varlen_attention_with_sink

logger = init_logger(__name__)
MIN_DENSE_ROWS = 65536
DenseAttention = Callable[..., tuple[torch.Tensor, torch.Tensor]]


@cache
def _resolve_flash_attn_version() -> int:
    """Apply MAGI-2 Preview's operator override to the shared FA2/FA3/FA4 resolver."""

    requested = os.environ.get("MAGI2_FLASH_ATTN_VERSION")
    version = resolve_vllm_flash_attn_version(requested)
    logger.info("MAGI-2 selected FlashAttention %d", version)
    return version


def base_flash_attn_version(*, deterministic: bool) -> int:
    """Match the released Base model's FA2 reductions in reference mode where supported."""
    if deterministic:
        try:
            return resolve_vllm_flash_attn_version(2)
        except RuntimeError:
            logger.warning_once("MAGI-2 reference FA2 unavailable, using the platform default attention kernel.")
    return resolve_vllm_flash_attn_version()


@cache
def _dense_fa4_kernel(device_index: int | None):
    """Limit fixed-length FA4 to the validated compute capability and device geometry."""
    try:
        if device_index is None or not base_policy.sm103(torch.device(current_omni_platform.device_type, device_index)):
            return None
        sms = current_platform.num_compute_units(device_index)
        if sms < 4 or sms % 2:
            return None
        from vllm.vllm_flash_attn.cute.interface import flash_attn_func

        signature(flash_attn_func).bind(
            None, None, None, softmax_scale=128**-0.5, causal=False, num_splits=1, return_lse=True
        )
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.warning_once("MAGI-2 fixed-length FA4 is unavailable (%s), using packed attention", exc)
        return None
    return flash_attn_func


@lru_cache(maxsize=32)
def _sm103_schedule(
    rows: int, device_index: int, query_sizes: tuple[int, ...] = (), *, kv_heads: int = 1
) -> DenseAttention | None:
    """Change only the CTA scheduler and staging of the existing two-CTA BF16 kernel."""
    if _dense_fa4_kernel(device_index) is None:
        return None
    try:
        from vllm.vllm_flash_attn.cute import config
        from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

        interface = signature(_flash_attn_fwd)
        if "config" not in interface.parameters:
            return None
        interface.bind(
            None,
            None,
            None,
            config=None,
            causal=False,
            softmax_scale=128**-0.5,
            num_splits=1,
            return_lse=True,
            out=None,
            lse=None,
        )
        inputs = config.FwdHeuristicInputs(
            device_arch=103,
            num_sms=current_platform.num_compute_units(device_index),
            dtype="torch.bfloat16",
            head_dim=128,
            head_dim_v=128,
            num_heads=8 * kv_heads,
            num_heads_kv=kv_heads,
            batch_size=1,
            total_q=rows,
            total_k=rows,
            max_seqlen_q=rows,
            max_seqlen_k=rows,
            seqlen_k_capacity=rows,
            has_lse=True,
            requested_num_splits=1,
        )
        base = config.select_fwd_config(inputs)
        if (
            not base.use_2cta_instrs
            or (base.tile_m, base.tile_n, base.q_stage, base.num_splits) != (128, 128, 2, 1)
            or not base.pack_gqa
            or base.use_swapab
            or base.ex2_emu_freq
        ):
            return None
        tuned = replace(base, is_static_persistent=False, kv_stage=8, overlap_sO_sQ=True)
        config.validate_fwd_config(tuned, inputs)
        for length in query_sizes:
            config.validate_fwd_config(tuned, inputs._replace(total_q=length, max_seqlen_q=length))
    except (ImportError, AttributeError, TypeError, ValueError, AssertionError, OSError, RuntimeError) as exc:
        logger.warning_once("MAGI-2 could not select the optional SM103 FA4 schedule (%s), using the default", exc)
        return None

    def execute(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor | None = None,
        lse: torch.Tensor | None = None,
        *,
        softmax_scale: float = 128**-0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y, z, *_ = _flash_attn_fwd(
            q[None],
            k[None],
            v[None],
            config=tuned,
            causal=False,
            softmax_scale=softmax_scale,
            num_splits=1,
            return_lse=True,
            out=None if out is None else out[None],
            lse=None if lse is None else lse[None],
        )
        return y[0], z[0]

    return execute


def single_sequence_fa4(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Use the two-CTA dense path for a single unpadded U8 GQA sequence.

    The generic packed dispatcher always passes cu_seqlens, which disables
    the fixed-length specialization. Keep the same head-major LSE layout
    for the attention sink. Short, rectangular and chunked calls fall back.
    """
    if (
        not q.is_cuda
        or q.device.index is None
        or q.dtype != torch.bfloat16
        or q.size(0) < MIN_DENSE_ROWS
        or q.shape[1:] != (8, 128)
        or k.shape != (q.size(0), 1, 128)
        or v.shape != k.shape
        or any(x.stride(-1) != 1 or x.dtype != q.dtype or x.device != q.device for x in (q, k, v))
    ):
        return None
    kernel = _dense_fa4_kernel(q.device.index)
    if kernel is None:
        return None
    if not torch.is_grad_enabled():
        execute = _sm103_schedule(q.shape[0], q.device.index)
        if execute is not None:
            return execute(q, k, v)
    out, lse, *_ = kernel(
        q.unsqueeze(0),
        k.unsqueeze(0),
        v.unsqueeze(0),
        softmax_scale=q.shape[-1] ** -0.5,
        causal=False,
        num_splits=1,
        return_lse=True,
    )
    return out[0], lse[0]


def varlen_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    softcap: float = -1.0,
    sink: torch.Tensor | None = None,
) -> torch.Tensor:
    """Preserve the CUDA FlashAttention/LSE contract; fall back for host inputs."""

    if not q.is_cuda or not current_omni_platform.is_cuda():
        return torch_varlen_attention_with_sink(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q.cpu(),
            cu_seqlens_k=cu_seqlens_k.cpu(),
            softcap=softcap,
            sink=sink,
        )
    if max_seqlen_q is None:
        max_seqlen_q = int(torch.diff(cu_seqlens_q).max().item()) if cu_seqlens_q.numel() > 1 else 0
    if max_seqlen_k is None:
        max_seqlen_k = int(torch.diff(cu_seqlens_k).max().item()) if cu_seqlens_k.numel() > 1 else 0
    out, lse = vllm_flash_attn_varlen_with_lse(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q.to(device=q.device, dtype=torch.int32).contiguous(),
        cu_seqlens_k=cu_seqlens_k.to(device=q.device, dtype=torch.int32).contiguous(),
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        softcap=softcap,
        deterministic=os.environ.get("MAGI2_DETERMINISTIC", "0") == "1",
        fa_version=_resolve_flash_attn_version(),
    )
    return correct_out_lse_with_sink(out, lse, sink)[0]


__all__ = ["varlen_attention_with_sink"]
