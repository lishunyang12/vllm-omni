# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional native kernels for MAGI-2 Base on SM103.

Build from the packaged sources once per process. Never load a pre-existing
shared object from a writable cache. Missing compiler support falls back
before dispatch. A launch failure is fatal, as for the Triton path.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import torch
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms import current_omni_platform

from ... import base_policy

logger = init_logger(__name__)
_SOURCES = {
    "magi_gate": "magi2_gate.cu",
    "magi_down": "magi2_down.cu",
    "magi_bank": "magi2_bank.cu",
    "magi2_mhc_project": "magi2_rows.cu",
}


@cache
def get_kernel(name: str):
    """Build only the requested entry point in a private temporary directory."""
    source = Path(__file__).with_name(_SOURCES[name])
    home = os.getenv("CUDA_HOME")
    compiler = shutil.which("nvcc", path=str(Path(home) / "bin") if home else None)
    if not compiler or not source.is_file():
        logger.warning("Missing nvcc or %s, keeping the standard MAGI-2 path", source.name)
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="magi2-") as directory:
            so = Path(directory) / "magi2.so"
            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O3",
                    "-gencode",
                    "arch=compute_103a,code=sm_103a",
                    "--shared",
                    "--cudart=shared",
                    "-Xcompiler=-fPIC",
                    str(source),
                    "-o",
                    str(so),
                    "-lcuda",
                ],
                cwd=directory,
                check=True,
                capture_output=True,
                timeout=120,
            )
            library = ctypes.CDLL(str(so))
            fn = getattr(library, name)
            if name == "magi_bank":
                fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 9
                fn.check_activation = library.magi_check_activation
                fn.check_activation.argtypes = [ctypes.c_void_p] * 2
                fn.check_activation.restype = ctypes.c_int
    except (OSError, AttributeError, subprocess.SubprocessError) as exc:
        logger.warning("Could not load %s, keeping the standard MAGI-2 path: %s", name, exc)
        return None
    if name == "magi_gate":
        fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 7
    elif name == "magi_down":
        fn.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6
    elif name == "magi2_mhc_project":
        ptr = ctypes.c_void_p
        fn.argtypes = [ptr, ptr, ptr, ctypes.c_int, ptr]
    fn.restype = ctypes.c_int
    return fn


@cache
def _verified_bank(device: torch.device):
    """Check the paired sigmoid against scalar expf and div.full once per GPU.

    The CUDA check evaluates all 2**32 FP32 gate bit patterns after clamping.
    Read its result on the caller's stream before caching a CPU-only verdict.
    """
    bank = get_kernel("magi_bank")
    if bank is None:
        return None
    mismatch = torch.zeros((), device=device, dtype=torch.int32)
    stream = torch.accelerator.current_stream(device).native_handle
    status = bank.check_activation(mismatch.data_ptr(), stream)
    if status:
        raise RuntimeError(f"MAGI-2 SM103 activation check failed ({status})")
    if mismatch.item():
        logger.warning("MAGI-2 paired sigmoid differed from expf and div.full, keeping separate projections")
        return None
    return bank


@triton.jit
def _invert(order, inverse, total, n, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    j = tl.load(order + i, mask=i < total, other=n)
    tl.store(inverse + j, i, mask=j < n)


@triton.jit
def _weighted(values, inverse, probs, row, cols, slot: tl.constexpr):
    route = row * 8 + slot
    src = tl.load(inverse + route).to(tl.int64)
    return tl.load(values + src * 512 + cols) * tl.load(probs + route)


@triton.jit
def _reduce8(values, inverse, probs, out):
    row = tl.program_id(0)
    cols = tl.arange(0, 512)
    a = _weighted(values, inverse, probs, row, cols, 0)
    e = _weighted(values, inverse, probs, row, cols, 4)
    b = _weighted(values, inverse, probs, row, cols, 1)
    f = _weighted(values, inverse, probs, row, cols, 5)
    c = _weighted(values, inverse, probs, row, cols, 2)
    g = _weighted(values, inverse, probs, row, cols, 6)
    d = _weighted(values, inverse, probs, row, cols, 3)
    h = _weighted(values, inverse, probs, row, cols, 7)
    result = (((a + e) + (b + f)) + (c + g)) + (d + h)
    negative_zero = result.to(tl.uint32, bitcast=True) == 0x80000000
    result = tl.where(negative_zero, 0.0, result)
    tl.store(out + row * 512 + cols, result.to(tl.bfloat16))


def sm103_inference(x: torch.Tensor) -> bool:
    """Limit optional row and expert launches to eager inference on the caller's SM103 device."""
    return (
        HAS_TRITON
        and not torch.compiler.is_compiling()
        and torch.is_inference_mode_enabled()
        and not base_policy.deterministic()
        and base_policy.sm103(x.device)
        and x.device.index == torch.accelerator.current_device_index()
        and not current_omni_platform.is_graph_capturing()
    )


def experts(
    x: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    probabilities: torch.Tensor,
    routes: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    output: torch.Tensor,
) -> bool:
    """Use the SM103 gather layout after the existing gather eligibility checks.

    The verified bank lets each CTA perform both projections.
    It owns a 128-row activation buffer for this launch on the caller stream.
    The three gate weight slots expand to five after the last input use.
    Both paths write FP32 values in physical order.
    The inverse permutation feeds the same eight-way FP32 reduction as
    [tokens, heads, 8, 512].sum(2). The multiply must round before the first add.
    Match the positive-zero identity of sum before the BF16 cast. A nonzero
    FP32 value may still round to negative zero during that cast.
    """
    order, experts, padded = routes
    count = probabilities.numel()
    capacity = order.numel()
    heads = output.shape[1] if output.ndim == 3 else 0
    num_experts = heads * 256
    if (
        not sm103_inference(x)
        or x.shape != (count // 8, 512)
        or heads not in (2, 4)
        or count % (heads * 8)
        or not 0 < count <= capacity < 2**31
        or order.ndim != 1
        or capacity != experts.numel() * 128
        or padded.numel() != 1
        or output.shape != (count // (heads * 8), heads, 512)
        or gate_up.shape != (num_experts, 4096, 512)
        or down.shape != (num_experts, 512, 2048)
        or probabilities.dtype != torch.float32
        or any(t.dtype != torch.int32 for t in routes)
        or any(t.dtype != torch.bfloat16 for t in (x, gate_up, down, output))
        or any(
            t.device != x.device or not t.is_contiguous() or t.data_ptr() % 16
            for t in (x, gate_up, down, probabilities, output, *routes)
        )
    ):
        return False
    stream = getattr(torch.accelerator.current_stream(x.device), "native_handle", None)
    if stream is None:
        return False
    try:
        blocks = min(current_platform.num_compute_units(x.device.index), capacity // 128)
    except (AttributeError, NotImplementedError, TypeError, RuntimeError):
        return False
    if blocks <= 0:
        return False
    bank = _verified_bank(x.device)
    if bank is not None:
        hidden = x.new_empty((blocks * 128, 2048))
        values = x.new_empty((capacity, 512), dtype=torch.float32)
        status = bank(
            blocks,
            count,
            capacity,
            num_experts,
            x.data_ptr(),
            gate_up.data_ptr(),
            down.data_ptr(),
            hidden.data_ptr(),
            values.data_ptr(),
            order.data_ptr(),
            experts.data_ptr(),
            padded.data_ptr(),
            stream,
        )
        if status:
            raise RuntimeError(f"MAGI-2 SM103 bank launch failed ({status})")
    else:
        gate = get_kernel("magi_gate")
        project = get_kernel("magi_down")
        if gate is None or project is None:
            return False
        hidden = x.new_empty((capacity, 2048))
        status = gate(
            blocks,
            count,
            capacity,
            num_experts,
            x.data_ptr(),
            gate_up.data_ptr(),
            hidden.data_ptr(),
            order.data_ptr(),
            experts.data_ptr(),
            padded.data_ptr(),
            stream,
        )
        if status:
            raise RuntimeError(f"MAGI-2 SM103 gate launch failed ({status})")
        values = x.new_empty((capacity, 512), dtype=torch.float32)
        status = project(
            blocks,
            capacity,
            num_experts,
            hidden.data_ptr(),
            down.data_ptr(),
            experts.data_ptr(),
            padded.data_ptr(),
            values.data_ptr(),
            stream,
        )
        if status:
            raise RuntimeError(f"MAGI-2 SM103 down launch failed ({status})")
    del hidden
    inverse = order.new_empty(count)
    _invert[(triton.cdiv(capacity, 256),)](order, inverse, capacity, count, 256)
    _reduce8[(count // 8,)](values, inverse, probabilities, output, num_warps=4, enable_fp_fusion=False)
    return True
