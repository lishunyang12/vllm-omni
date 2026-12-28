# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared runtime guards for MAGI-2 Base. No device probing at import time."""

from __future__ import annotations

import torch

from vllm_omni.platforms import current_omni_platform


def deterministic() -> bool:
    """Honor the worker's existing PyTorch mode, including warn-only execution."""
    return torch.are_deterministic_algorithms_enabled()


def sm103(device: torch.device) -> bool:
    """Check the ISA used by native kernels independently of a product name."""
    if device.type != "cuda" or not current_omni_platform.is_cuda():
        return False
    cap = current_omni_platform.get_device_capability(device.index)
    return cap is not None and (cap.major, cap.minor) == (10, 3)
