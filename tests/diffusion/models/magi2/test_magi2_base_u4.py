# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MAGI-2 U4 attention eligibility and local preflight."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.models.magi2 import base_parallel
from vllm_omni.diffusion.models.magi2.layers.cuda import base_query_shift as shift
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def test_u4_fallback():
    run = shift.DenseU4()
    reference = Mock()
    q = torch.zeros(1, 16, 128).bfloat16().expand(65537, -1, -1)
    k = q[:, :2]
    for args in [(q[:12], k[:12], k[:12]), (q[:, :8], k, k), (q, k, k), (q, k[:, :1], k)]:
        assert run.run(reference, *args) is reference.return_value
    assert run.counts["ineligible"] == reference.call_count == 4


@pytest.mark.parametrize("error", ["out", "lse", "shift", "none", "config", "signature"])
def test_u4_preflight(monkeypatch, error):
    state = shift.DenseU4()
    q = torch.zeros(1, 16, 128).bfloat16().expand(65537, -1, -1)
    k = q[:, :2]
    v = torch.empty(65537, 2, 128, dtype=torch.bfloat16)
    out = torch.zeros(1, 16, 128, dtype=torch.bfloat16)
    lse = torch.zeros(16, 1, dtype=torch.float32)
    reference = Mock(return_value=(out, lse))
    y, z = out.clone(), lse.clone()
    if error == "out":
        y[0, 0, 0] = -0.0
    elif error == "lse":
        z[0, 0] = -0.0
    fwd = Mock(return_value=(y, z))
    if error == "signature":
        fwd.side_effect = TypeError("unsupported argument")
    chooser = Mock(return_value=None if error == "config" else fwd)
    monkeypatch.setattr(shift, "_sm103_schedule", chooser)

    def scale(a, b, attend):
        return (a, b, attend) if error != "shift" else None

    monkeypatch.setattr(shift, "scaled_attention", scale)
    for n in (65536, 65537):
        for iteration in range(3):
            pair = state.run(reference, q[:n], k[:n], v[:n])
            if error == "none" and iteration:
                assert pair[0].data_ptr() == y.data_ptr() and pair[1].data_ptr() == z.data_ptr()
            else:
                assert pair[0] is out and pair[1] is lse
    assert chooser.call_args.kwargs["kv_heads"] == 2
    if error == "none":
        assert state.counts["verified"] == 2 and state.counts["dense"] == 4 and reference.call_count == 2
        assert fwd.call_count == 6
    elif error in ("config", "signature"):
        assert state.counts["fallback"] == reference.call_count == 6
        assert fwd.call_count == (2 if error == "signature" else 0)
    elif error == "shift":
        assert state.counts["qk_rejected"] == reference.call_count == 6 and fwd.call_count == 0
    else:
        assert state.counts["mismatch"] == 2 and state.counts["fallback"] == 4 and reference.call_count == 6
        assert fwd.call_count == 2


@pytest.mark.parametrize("rank", range(4))
def test_u4_ce_preserves_padding_and_sink_ownership(monkeypatch, rank):
    from vllm_omni.diffusion.distributed import a2a_permute as ce
    from vllm_omni.diffusion.models.magi2 import modeling_magi2_base as model

    gen = torch.Generator().manual_seed(90)
    valid = 9
    q, k, v = [torch.randn(12, h, 128, generator=gen).bfloat16() for h in (64, 8, 8)]
    sinks = torch.randn(64, generator=gen)
    meta = SimpleNamespace(extra={"magi2_valid": valid, "magi2_sinks": sinks})
    heads, kv = slice(rank * 16, rank * 16 + 16), slice(rank * 2, rank * 2 + 2)
    rows = slice(rank * 3, rank * 3 + 3)
    expected = model.attention_with_sinks(q[:, heads], k[:, kv], v[:, kv], sinks[heads], valid)
    owner = Magi2ParallelGroup(SimpleNamespace(group_name="test"), 4, rank)
    policy = shift.DenseU4()
    layout = base_parallel.BaseParallel(owner, owner, copy_engine=True, dense_u4=policy)

    def forward(query, key, value, name, size, zero_copy):
        assert name == "test" and size == 4 and zero_copy
        for local, full in zip((query, key, value), (q, k, v), strict=True):
            assert torch.equal(local[0], full[rows])
        return q[None, :, heads], k[None, :, kv], v[None, :, kv]

    reverse = Mock(side_effect=lambda result, name, size: result)
    monkeypatch.setattr(ce, "ulysses_qkv_fwd_group", forward)
    monkeypatch.setattr(ce, "ulysses_o_rev", reverse)
    monkeypatch.setattr(model, "_optimized_kernels_enabled", lambda _: True)
    monkeypatch.setattr(model, "_use_row_kernels", lambda *args: False)
    kernel = model.Magi2BaseAttentionKernel(layout)
    out = kernel(q[rows], k[rows], v[rows], meta)
    assert policy.counts["ineligible"] == 1
    assert reverse.call_count == 1
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    assert not out[valid:].count_nonzero()
