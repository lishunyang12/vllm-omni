# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MAGI-2 modality adapter for the NPU RMSNorm primitive."""

from __future__ import annotations

import torch
import torch_npu

from ...common_layers import ModalityDispatcher
from ..native.normalization import MultiModalityRMSNorm as NativeMultiModalityRMSNorm


class MultiModalityRMSNorm(NativeMultiModalityRMSNorm):
    """NPU RMSNorm for Preview and Base with modality-sorted inputs."""

    def forward(
        self,
        tensor: torch.Tensor,
        modality_dispatcher: ModalityDispatcher | None = None,
    ) -> torch.Tensor:
        if tensor.device.type != "npu" or self.num_patterns != 1 or tensor.shape[-1] != self.dim:
            return super().forward(tensor, modality_dispatcher)

        # Preview checkpoints store deltas. Base passes its gamma directly.
        if self.num_modality == 1:
            sizes = [tensor.shape[0]]
        elif modality_dispatcher is None:
            raise ValueError("modality_dispatcher is required for multimodal RMSNorm")
        else:
            sizes = modality_dispatcher.group_size_cpu
        return self.forward_sorted(tensor, self.weight + 1.0, sizes, self.eps, self.out_dtype or tensor.dtype)

    @staticmethod
    def forward_sorted(
        x: torch.Tensor,
        weight: torch.Tensor,
        sizes: list[int],
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Apply the supplied scales to sorted rows without expanding weights per token."""
        weights = weight.view(-1, x.shape[-1]).float()
        if not x.shape[0]:
            return x.to(out_dtype)
        if len(weights) == 1:
            return torch_npu.npu_rms_norm(x.float(), gamma=weights[0], epsilon=eps)[0].to(out_dtype)
        out = torch.empty(x.shape, dtype=out_dtype, device=x.device)
        for rows, target, gamma in zip(x.split(sizes), out.split(sizes), weights, strict=True):
            if rows.shape[0]:
                target.copy_(torch_npu.npu_rms_norm(rows.float(), gamma=gamma, epsilon=eps)[0])
        return out


__all__ = ["MultiModalityRMSNorm"]
