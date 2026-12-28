# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Contracts for the SM103 fast path, including side-stream failures."""

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.distributed import a2a_permute as ce
from vllm_omni.diffusion.models.magi2 import modeling_magi2_base as model
from vllm_omni.diffusion.models.magi2.layers.cuda import base_rows_sm103 as rows
from vllm_omni.diffusion.models.magi2.layers.cuda.mh_moe import compute_topk_probs_and_indices

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]
_CUDA = {"cuda": ["B200", "H100", "H200"]}


@pytest.mark.cpu
def test_row_fallbacks():
    proj = model.Magi2BaseGroupedLinear(24576, 24, 3, torch.float32)
    assert rows.mhc_project(torch.empty((4, 4, 6144), dtype=torch.bfloat16), proj) is None
    logits = torch.empty((2, 7, 256))
    bias = torch.empty((2, 256))
    assert rows.route_topk(logits, bias, 8) is None
    assert rows.route_topk(logits, bias, 7) is None
    assert rows.route_topk(logits, bias[0], 8) is None


@pytest.mark.cpu
@pytest.mark.parametrize("graph", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
def test_transient_ce_waits_on_current_plan(monkeypatch, graph, reverse):
    x = torch.ones(2)
    view = x[:]
    waits: list[object] = []
    side = SimpleNamespace(wait_stream=waits.append)
    current = object()
    plan = SimpleNamespace(use_graph=graph, current=current, ready=SimpleNamespace(wait=waits.append))
    key = (x.device, "test")
    monkeypatch.setitem(ce._SYMM_WORKSPACES, key, SimpleNamespace(ce_plans={}))

    def exchange(inputs, name, size, **kwargs):
        assert inputs[0] is x and name == "test" and size == 8
        assert kwargs == {"reverse": reverse, "zero_copy": True}
        ce._SYMM_WORKSPACES[key].ce_plans[(reverse, 1)] = plan
        return view

    monkeypatch.setattr(ce, "_exchange_ce", exchange)
    actual = ce.ulysses_ce_transient(x, "test", 8, side, reverse=reverse)
    assert actual is view
    assert waits == [current if graph else side]


@pytest.mark.cpu
@pytest.mark.parametrize("world", [4, 8])
@pytest.mark.parametrize("failure", ["shared", "specific", "merge", "add", "none"])
def test_ffn_joins_on_every_exit(monkeypatch, failure, world):
    history = []

    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            history.append((self.name, other.name))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Linear:
        tp_group = SimpleNamespace(world_size=1)

        def __init__(self, name, features):
            self.name, self.features = name, features

        def __call__(self, x, *args):
            if failure == self.name:
                raise RuntimeError(self.name)
            return x.new_empty((len(x), self.features))

    class Add:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                if failure == "add":
                    raise RuntimeError("add")

            return launch

    main, side = Stream("main"), Stream("side")
    rows_count = 4096

    def local_experts(heads):
        assert heads.shape == (rows_count * world, 16 // world, 512)
        return heads.clone()

    bank = SimpleNamespace(
        copy_engine=True,
        ep_group=SimpleNamespace(world_size=world, group=SimpleNamespace(group_name="test")),
        local_heads=16 // world,
        d_head=512,
        padded_heads=16,
        tp_heads=16,
        _local_experts=local_experts,
    )
    layer = SimpleNamespace(
        moe_mlp=bank,
        pre_norm=lambda x, sizes: x,
        split_linear=Linear("split", 8192),
        merge_linear=Linear("merge", 6144),
        shared_gate_up_proj=Linear("shared", 4096),
        shared_down_proj=Linear("shared_down", 6144),
        modality_gate_up_proj=Linear("specific", 4096),
        modality_down_proj=Linear("specific_down", 6144),
    )
    ctx = SimpleNamespace(split_sizes=[rows_count] * world, sizes=[rows_count, 0, 0])
    x = torch.empty((rows_count, 6144), dtype=torch.bfloat16, device="meta")
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda device: main)
    monkeypatch.setattr(rows, "_side", lambda device: side)
    monkeypatch.setattr(rows, "sm103_inference", lambda x: True)
    monkeypatch.setattr(rows, "_add_kernel", Add())
    monkeypatch.setattr(model, "Magi2BaseGroupedLinear", Linear)
    monkeypatch.setattr(model, "swiglu7_cast", lambda x: x)
    monkeypatch.setattr(ce, "ulysses_ce_transient", lambda tensor, *args, **kwargs: tensor)
    if failure == "none":
        assert rows.overlap_ffn(layer, x, ctx).shape == x.shape
    else:
        with pytest.raises(RuntimeError, match=failure):
            rows.overlap_ffn(layer, x, ctx)
    if failure in ("add", "none"):
        assert history[-2:] == [("main", "side"), ("side", "main")]
    else:
        assert history[-1] == ("main", "side")


@hardware_test(res=_CUDA, num_cards=1)
@torch.inference_mode()
@pytest.mark.parametrize("heads", [2, 4])
def test_b300_router_bits(heads):
    gen = torch.Generator(device="cuda").manual_seed(17)
    logits = torch.randn((heads, 257, 256), generator=gen, device="cuda")
    if not rows.sm103_inference(logits):
        pytest.skip("Requires SM103 and Triton")
    bias = torch.randn((heads, 256), generator=gen, device="cuda")
    logits[:, 0] = 0
    logits[:, 1] = -float("inf")
    logits[:, 2] = float("inf")
    logits[:, 3, 7] = float("nan")
    for b in (torch.zeros_like(bias), bias, bias.neg()):
        expected = compute_topk_probs_and_indices(logits, 8, expert_bias=b)
        actual = rows.route_topk(logits, b, 8)
        assert actual is not None
        assert torch.equal(actual[0].view(torch.int32), expected[0].view(torch.int32))
        assert torch.equal(actual[1], expected[1])


@hardware_test(res=_CUDA, num_cards=1)
@torch.inference_mode()
def test_b300_mhc_raw_projection_bits(monkeypatch):
    gen = torch.Generator(device="cuda").manual_seed(18)
    probe = torch.empty(1, device="cuda")
    if not rows.sm103_inference(probe):
        pytest.skip("Requires SM103 and Triton")
    if rows.get_kernel("magi2_mhc_project") is None:
        pytest.skip("Requires the SM103 CUDA extension")
    monkeypatch.setattr(rows, "_VERDICTS", {})
    proj = model.Magi2BaseGroupedLinear(24576, 24, 1, torch.float32).to("cuda")
    proj.weight.normal_(generator=gen)
    for _ in range(2):
        x = torch.randn((28641, 4, 6144), dtype=torch.bfloat16, generator=gen, device="cuda")
        actual = rows.mhc_project(x, proj)
        assert actual is not None and all(rows._VERDICTS.values())
        widened = x.flatten(1).float()
        expected = proj(widened)
        assert torch.equal(actual[1].view(torch.int32), expected.view(torch.int32))
        assert torch.equal(actual[0].view(torch.int32), rows.mhc.mhc_mean_square(x).view(torch.int32))
        del widened
        with torch.autocast("cuda", dtype=torch.bfloat16):
            assert rows.mhc_project(x, proj) is None


@pytest.mark.cpu
def test_alignment_rejects_wrong_layout():
    for ids in (
        torch.empty((4096, 16), dtype=torch.int32),
        torch.empty((4096, 8)),
        torch.empty((4097, 8), dtype=torch.int32),
    ):
        with pytest.raises(ValueError, match="token-major"):
            rows.align_routes(ids)


@hardware_test(res=_CUDA, num_cards=1)
@torch.inference_mode()
@pytest.mark.parametrize("heads", [2, 4])
def test_b300_alignment_preserves_padding_and_order(heads):
    from vllm_omni.diffusion.models.magi2.layers.cuda.mh_moe import _align_bf16_routes

    gen = torch.Generator(device="cuda").manual_seed(19)
    for count, experts in ((4097, 1), (4097, 7), (4096, 256), (229128, 256)):
        keys = torch.randint(experts, (count, heads, 8), device="cuda", dtype=torch.int32, generator=gen)
        keys += 256 * torch.arange(heads, device=keys.device, dtype=keys.dtype).view(1, -1, 1)
        ids = keys.view(-1, 8)
        expected = _align_bf16_routes(ids, heads * 256, 128)
        actual = rows.align_routes(ids, heads)
        for x, y in zip(actual, expected):
            assert x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y)
