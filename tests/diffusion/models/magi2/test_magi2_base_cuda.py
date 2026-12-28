# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CUDA paths of the released MAGI-2 transformer."""

from __future__ import annotations

import pytest
import torch

import vllm_omni.diffusion.models.magi2.modeling_magi2_base as modeling_module
from tests.diffusion.models.magi2.test_magi2_base_model import _initialize, _inputs, _tiny_config
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends.utils.fa import resolve_vllm_flash_attn_version
from vllm_omni.diffusion.models.magi2.base_weights import load_fp8_bank
from vllm_omni.diffusion.models.magi2.configuration_magi2_base import Magi2BaseMoEConfig
from vllm_omni.diffusion.models.magi2.layers.cuda import base_mhc_kernels as mhc_kernels
from vllm_omni.diffusion.models.magi2.layers.cuda import base_moe_kernels as kernels
from vllm_omni.diffusion.models.magi2.layers.cuda import base_row_kernels as row_kernels
from vllm_omni.diffusion.models.magi2.modeling_magi2_base import (
    Magi2BaseMultiHeadMoE,
    Magi2BaseTransformer,
    _freq_bands,
    apply_rope,
    rms_norm,
    swiglu7,
)
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]

_CUDA = {"cuda": ["B200", "H100", "H200", "L4"]}
_D_HEAD, _D_EXPERT, _HEADS, _EXPERTS, _TOP_K = 128, 256, 2, 8, 3


def _moe(seed: int = 0) -> Magi2BaseMultiHeadMoE:
    config = Magi2BaseMoEConfig(
        num_heads=_HEADS, num_experts=_EXPERTS, top_k=_TOP_K, expert_intermediate_size=_D_EXPERT
    )
    moe = Magi2BaseMultiHeadMoE(_HEADS * _D_HEAD, config, ep_group=Magi2ParallelGroup(None, 1, 0))
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        moe.router.weight.copy_(torch.randn(moe.router.weight.shape, generator=generator) / _D_HEAD**0.5)
        moe.router.expert_bias.copy_(torch.randn(moe.router.expert_bias.shape, generator=generator) * 0.1)
        moe.W_gate_up.copy_(torch.randn(moe.W_gate_up.shape, generator=generator) / _D_HEAD**0.5)
        moe.W_down.copy_(torch.randn(moe.W_down.shape, generator=generator) / _D_EXPERT**0.5)
    return moe.cuda().eval()


def _heads(tokens: int, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(tokens, _HEADS, _D_HEAD, generator=generator).to(torch.bfloat16).cuda()


def _exact(moe: Magi2BaseMultiHeadMoE, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """The routed experts of the BF16 weights and inputs, in FP64."""

    f = moe.d_expert
    out = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
    for head in range(moe.local_heads):
        bank = slice(head * moe.num_experts, (head + 1) * moe.num_experts)
        gate_up, down = moe.W_gate_up[bank].double(), moe.W_down[bank].double()
        inputs = x[:, head].double()
        for route in range(moe.top_k):
            expert = ids[head, :, route]
            hidden = torch.einsum("sd,sfd->sf", inputs, gate_up[expert])
            gate, linear = hidden[:, :f].clamp(max=7.0), hidden[:, f:].clamp(-7.0, 7.0)
            hidden = gate * torch.sigmoid(1.702 * gate) * (linear + 1)
            out[:, head] += torch.einsum("sf,sdf->sd", hidden, down[expert]) * probs[head, :, route, None].double()
    return out


def _relative_error(actual: torch.Tensor, exact: torch.Tensor) -> float:
    return ((actual.double() - exact).norm() / exact.norm()).item()


@hardware_test(res=_CUDA, num_cards=1)
def test_rope_bands_do_not_depend_on_the_default_device():
    # The pipeline is built under a CUDA default device, where ``pow`` rounds
    # some bands one ULP away from the host values the model was trained with.
    host = _freq_bands(12)
    with torch.device("cuda"):
        device = _freq_bands(12)
    assert device.is_cuda and host.device.type == "cpu"
    assert torch.equal(device.cpu(), host)
    exponent = torch.arange(12, dtype=torch.float32) / 12
    assert torch.equal(host, 1.0 / (10000.0**exponent))


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize("tokens", [1, 129, 4500])
def test_routed_kernels_are_at_least_as_accurate_as_the_expert_loop(tokens):
    moe, x = _moe(), _heads(tokens)
    with torch.inference_mode():
        probs, ids = moe._route(x)
        exact = _exact(moe, x, probs, ids)
        loop = moe._experts_reference(x, probs, ids)
        fused = kernels.routed_experts_bf16(x, probs, ids, moe.W_gate_up, moe.W_down)

    assert fused.dtype == x.dtype and fused.shape == x.shape
    loop_error, fused_error = _relative_error(loop, exact), _relative_error(fused, exact)
    # One BF16 rounding of the output is about 1.7e-3 relative.
    assert fused_error < 3e-3
    assert fused_error <= loop_error * 1.02


@hardware_test(res=_CUDA, num_cards=1)
def test_routed_fp8_kernels_match_dequantized_banks():
    moe, x = _moe(), _heads(137)
    with torch.inference_mode():
        probs, ids = moe._route(x)
        gate_up = torch.empty_like(moe.W_gate_up, dtype=torch.float8_e4m3fn)
        down = torch.empty_like(moe.W_down, dtype=torch.float8_e4m3fn)
        gate_up_scale = torch.empty(gate_up.shape[:-1], dtype=torch.float32, device=x.device)
        down_scale = torch.empty(down.shape[:-1], dtype=torch.float32, device=x.device)
        load_fp8_bank(gate_up, gate_up_scale, moe.W_gate_up)
        load_fp8_bank(down, down_scale, moe.W_down)
        with pytest.raises(ValueError, match="FP32 row scales"):
            kernels.routed_experts_bf16(x, probs, ids, gate_up, down)
        actual = kernels.routed_experts_bf16(
            x, probs, ids, gate_up, down, gate_up_scale=gate_up_scale, down_scale=down_scale
        )
        moe.W_gate_up.copy_(gate_up.float() * gate_up_scale[..., None])
        moe.W_down.copy_(down.float() * down_scale[..., None])
        reference = _exact(moe, x, probs, ids)
        assert _relative_error(actual, reference) < 0.01


@hardware_test(res=_CUDA, num_cards=1)
def test_routed_kernels_chunk_tokens_without_changing_the_result():
    moe, x = _moe(), _heads(700)
    with torch.inference_mode():
        probs, ids = moe._route(x)
        whole = kernels.routed_experts_bf16(x, probs, ids, moe.W_gate_up, moe.W_down)
        bytes_per_token = _HEADS * _TOP_K * _D_EXPERT * 2
        chunked = kernels.routed_experts_bf16(
            x, probs, ids, moe.W_gate_up, moe.W_down, max_intermediate_bytes=97 * bytes_per_token
        )
    assert torch.equal(whole, chunked)


@hardware_test(res=_CUDA, num_cards=1)
def test_routed_kernels_fall_back_to_a_smaller_tile(monkeypatch):
    moe, x = _moe(), _heads(300)
    launch, attempts = kernels._launch, []

    def reject_first_tile(*args, gather=False):
        assert not gather
        attempts.append(args[-1])
        if args[-1] == kernels._TILE_CANDIDATES[0]:
            raise kernels.triton.runtime.errors.OutOfResources(528, 512, "shared memory")
        return launch(*args)

    with torch.inference_mode():
        probs, ids = moe._route(x)
        expected = kernels.routed_experts_bf16(x, probs, ids, moe.W_gate_up, moe.W_down)
        monkeypatch.setattr(kernels, "_RESOLVED_TILES", {})
        monkeypatch.setattr(kernels, "_launch", reject_first_tile)
        first = kernels.routed_experts_bf16(x, probs, ids, moe.W_gate_up, moe.W_down)
        second = kernels.routed_experts_bf16(x, probs, ids, moe.W_gate_up, moe.W_down)

    assert attempts == [kernels._TILE_CANDIDATES[0], kernels._TILE_CANDIDATES[1], kernels._TILE_CANDIDATES[1]]
    # Tiles change how a row is blocked, not the order of its FP32 sum.
    torch.testing.assert_close(first.float(), expected.float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(first, second)


@pytest.mark.cpu
def test_sm103_gather_selection_and_chunk_bounds(monkeypatch):
    with torch.device("meta"):
        x = torch.empty(234248, 2, 512, dtype=torch.bfloat16)
        gate = torch.empty(512, 4096, 512, dtype=torch.bfloat16)
        down = torch.empty(512, 512, 2048, dtype=torch.bfloat16)
        probs = torch.empty(2, len(x), 8, dtype=torch.float32)
        ids = torch.empty_like(probs, dtype=torch.long)
    chunk = kernels._gather_chunk
    monkeypatch.setattr(kernels, "_gather_descriptor", lambda _: object())
    assert chunk(x, probs, ids, gate, down, None) == 0
    monkeypatch.setattr(kernels.base_sm103, "sm103_inference", lambda _: True)
    for size, rows in ((4, 61440), (16, len(x))):
        monkeypatch.setattr(kernels, "_gather_budget", lambda _, size=size: size << 30)
        assert chunk(x, probs, ids, gate, down, None) == rows
        assert chunk(x, probs, ids, gate, down, 4 << 30) == 61440
        assert chunk(x, probs, ids, gate, down, 32 << 20) == 0
        assert chunk(x[:129], probs[:, :129], ids[:, :129], gate, down, None) == 0
        assert chunk(x, probs, ids, gate[:256], down[:256], None) == 0
        assert chunk(x, probs, ids, gate.to(torch.float8_e4m3fn), down.to(torch.float8_e4m3fn), None) == 0
    monkeypatch.setattr(kernels, "_gather_descriptor", lambda _: None)
    assert chunk(x, probs, ids, gate, down, None) == 0


@hardware_test(res=_CUDA, num_cards=1)
def test_sm103_gather_matches_bf16_across_chunk_and_padding_boundaries(monkeypatch):
    device = torch.device("cuda", torch.accelerator.current_device_index())
    if kernels._gather_descriptor(device) is None:
        pytest.skip("Requires SM103 with TMA gather")
    rnd = torch.Generator(device=device).manual_seed(571)
    tokens = 61449
    with torch.inference_mode():
        x = torch.randn(tokens, 2, 512, dtype=torch.bfloat16, device=device, generator=rnd)
        gate = torch.empty(512, 4096, 512, dtype=x.dtype, device=device).normal_(std=0.04, generator=rnd)
        down = torch.empty(512, 512, 2048, dtype=x.dtype, device=device).normal_(std=0.02, generator=rnd)
        ids = torch.randint(256, (2, tokens, 8), device=device, generator=rnd)
        probs = torch.rand(2, tokens, 8, device=device, generator=rnd)
        with monkeypatch.context() as patch:
            patch.setattr(kernels, "_gather_descriptor", lambda _: None)
            expected = kernels.routed_experts_bf16(x, probs, ids, gate, down)
        monkeypatch.setattr(kernels.base_sm103, "experts", lambda *args: False)
        launch = kernels._launch
        lengths = []

        def record(*args, gather=False):
            assert gather
            lengths.append(args[0].shape[0] // 2)
            return launch(*args, gather=gather)

        monkeypatch.setattr(kernels, "_launch", record)
        for size, expected_lengths in ((4, [61440, 9]), (16, [tokens])):
            monkeypatch.setattr(kernels, "_gather_budget", lambda _, size=size: size << 30)
            lengths.clear()
            actual = kernels.routed_experts_bf16(x, probs, ids, gate, down)
            assert lengths == expected_lengths
            assert torch.isfinite(actual).all()
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@hardware_test(res=_CUDA, num_cards=1)
def test_deterministic_mode_keeps_the_reference_expert_loop(monkeypatch):
    moe, x = _moe(), _heads(64)
    monkeypatch.setattr(modeling_module, "_ROUTED_KERNEL_MIN_TOKENS", 1)
    monkeypatch.setattr(modeling_module.base_policy, "deterministic", lambda: False)
    assert moe._use_routed_kernels(x)
    with torch.inference_mode():
        probs, ids = moe._route(x)
        fused = moe._experts(x, probs, ids)
        assert torch.equal(fused, kernels.routed_experts_bf16(x, probs, ids, moe.W_gate_up, moe.W_down))
        with monkeypatch.context() as patch:
            patch.setattr(modeling_module.base_policy, "deterministic", lambda: True)
            assert not moe._use_routed_kernels(x)
            assert torch.equal(moe._experts(x, probs, ids), moe._experts_reference(x, probs, ids))

    monkeypatch.setattr(modeling_module, "_ROUTED_KERNEL_MIN_TOKENS", 4096)
    assert not moe._use_routed_kernels(x)
    assert not moe._use_routed_kernels(x.float())


def _bf16(*shape: int, seed: int = 0, scale: float = 1.0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=generator) * scale).to(torch.bfloat16).cuda()


def _fp32(*shape: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator).cuda()


def _assert_as_accurate(fused: torch.Tensor, eager: torch.Tensor, exact: torch.Tensor) -> None:
    """``fused`` rounds the same exact value as ``eager``: no further from it, and within a BF16 step of ``eager``."""

    assert fused.dtype == eager.dtype and fused.shape == eager.shape
    assert _relative_error(fused, exact) <= _relative_error(eager, exact) * 1.02
    torch.testing.assert_close(fused.float(), eager.float(), atol=1e-6, rtol=2**-7)


@hardware_test(res=_CUDA, num_cards=1)
def test_mhc_kernels_match_the_eager_stream_mixes():
    rows, streams, features = 301, 4, 4100
    s = _bf16(rows, streams, features, seed=1)
    weights, branch = _fp32(rows, streams, seed=2).sigmoid().bfloat16(), _bf16(rows, features, seed=3)
    h_post, h_res = _bf16(rows, streams, seed=4), _fp32(rows, streams, streams, seed=5).softmax(-1).bfloat16()
    assert mhc_kernels.mhc_kernels_supported(s)

    mean_square = mhc_kernels.mhc_mean_square(s)
    cast = torch.empty_like(s.flatten(1), dtype=torch.float32)
    assert torch.equal(mhc_kernels.mhc_mean_square(s, cast_out=cast), mean_square)
    assert torch.equal(cast, s.flatten(1).float())
    with pytest.raises(ValueError, match="FP32"):
        mhc_kernels.mhc_mean_square(s, cast_out=s.flatten(1))
    torch.testing.assert_close(mean_square.double(), s.double().pow(2).flatten(1).mean(-1), rtol=1e-6, atol=0)

    eager = torch.einsum("tn,tnc->tc", weights.float(), s.float()).to(s.dtype)
    exact = torch.einsum("tn,tnc->tc", weights.double(), s.double())
    _assert_as_accurate(mhc_kernels.mhc_pre_mix(s, weights), eager, exact)

    spread = torch.einsum("tn,tc->tnc", h_post.float(), branch.float())
    eager = (torch.einsum("tij,tjc->tic", h_res.float(), s.float()) + spread).to(s.dtype)
    exact = torch.einsum("tij,tjc->tic", h_res.double(), s.double())
    exact = exact + torch.einsum("tn,tc->tnc", h_post.double(), branch.double())
    _assert_as_accurate(mhc_kernels.mhc_post_mix(s, branch, h_post, h_res), eager, exact)


@hardware_test(res=_CUDA, num_cards=1)
def test_sinkhorn_kernel_matches_the_eager_normalization():
    rows, n, eps = 333, 4, 1e-12
    # The mixing logits are the last columns of the coefficient projection.
    logits = (_fp32(rows, 2 * n + n * n, seed=16) * 3)[:, 2 * n :]

    def sinkhorn(dtype: torch.dtype) -> torch.Tensor:
        m = torch.softmax(logits.to(dtype).view(rows, n, n), dim=-1) + eps
        for _ in range(20):
            m = m / (m.sum(dim=-2, keepdim=True) + eps)
            m = m / (m.sum(dim=-1, keepdim=True) + eps)
        return m

    fused = mhc_kernels.mhc_sinkhorn(logits, n, eps, 20, torch.bfloat16)
    _assert_as_accurate(fused, sinkhorn(torch.float32).bfloat16(), sinkhorn(torch.float64))
    torch.testing.assert_close(fused.float().sum(-1), torch.ones(rows, n, device="cuda"), atol=2e-2, rtol=0)


@hardware_test(res=_CUDA, num_cards=1)
def test_fused_routing_picks_the_reference_experts(monkeypatch):
    moe, x = _moe(), _heads(513)
    with torch.inference_mode():
        monkeypatch.setattr(modeling_module.base_policy, "deterministic", lambda: True)
        probs, ids = moe._route(x)
        monkeypatch.setattr(modeling_module.base_policy, "deterministic", lambda: False)
        fused_probs, fused_ids = moe._route(x)
    assert fused_ids.dtype == ids.dtype and fused_probs.dtype == probs.dtype
    assert torch.equal(fused_ids, ids)
    torch.testing.assert_close(fused_probs, probs, rtol=1e-5, atol=0)
    torch.testing.assert_close(fused_probs.sum(-1), torch.full_like(probs[..., 0], moe.route_scale), rtol=1e-5, atol=0)


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize("sizes", [[37, 0, 0], [20, 9, 8], [0, 30, 7]])
def test_rms_norm_kernel_matches_the_eager_norm(sizes):
    rows, dim = sum(sizes), 4100
    x = _bf16(rows, dim, seed=6, scale=3.0)
    for modalities in (1, 3):
        weight = _fp32(modalities * dim, seed=7)
        eager = rms_norm(x, weight, sizes, 1e-6, x.dtype)
        t = x.double()
        w = weight.double().view(modalities, dim)
        if modalities > 1:
            w = w.repeat_interleave(torch.tensor(sizes, device=x.device), dim=0)
        exact = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * w
        _assert_as_accurate(row_kernels.rms_norm_rows(x, weight, sizes, 1e-6), eager, exact)


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize("heads", [1, 8, 24])
@pytest.mark.parametrize("modalities", [1, 3])
def test_norm_rope_kernel_matches_norm_then_permute_then_rope(heads, modalities):
    sizes, dim, half = [20, 9, 8], 32, 12
    rows = sum(sizes)
    # Like the query slice of the fused qkv projection: rows are strided, features contiguous.
    x = _bf16(rows, heads * dim + 5, seed=8, scale=2.0)[:, : heads * dim].reshape(rows, heads, dim)
    weight, rope = _fp32(modalities * dim, seed=9), _fp32(rows, 2 * half, seed=10)
    groups = torch.repeat_interleave(torch.arange(3), torch.tensor(sizes)).to(torch.int32).cuda()
    index = torch.randperm(rows, generator=torch.Generator().manual_seed(11)).cuda()
    assert row_kernels.row_kernels_supported(x) and not x.is_contiguous()

    eager = apply_rope(rms_norm(x, weight, sizes, 1e-6, torch.float32)[index], rope)
    t = x.double()
    w = weight.double().view(modalities, 1, dim)
    if modalities > 1:
        w = w[groups.long()]
    normed = (t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * w)[index]
    sin, cos = rope.double()[:, None].tensor_split(2, -1)
    x1, x2, rest = normed[..., :half], normed[..., half : 2 * half], normed[..., 2 * half :]
    exact = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1)

    fused = row_kernels.norm_permute_rope(x, weight, groups, index, rope, 1e-6)
    assert _relative_error(fused, exact) <= _relative_error(eager, exact) * 1.02
    # A rotated feature is a difference of two products: compare on the scale of the head.
    assert (fused.float() - eager.float()).abs().max() <= 2**-7 * eager.float().abs().max()
    assert torch.equal(fused[..., 2 * half :], eager[..., 2 * half :])


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize("heads", [3, 8, 40])
def test_scale_kernel_is_bit_identical_to_the_eager_product(heads):
    rows, dim = 53, 16
    src, scale = _bf16(rows, heads, dim, seed=12), _fp32(rows, heads, seed=13).sigmoid()
    index = torch.randperm(rows, generator=torch.Generator().manual_seed(14)).cuda()

    assert torch.equal(row_kernels.scale_rows(src, scale), (src.float() * scale[..., None]).to(src.dtype))
    gathered = (src[index].float() * scale[..., None]).to(src.dtype)
    assert torch.equal(row_kernels.scale_rows(src, scale, index), gathered)
    # Fewer scale rows than source rows: the rows past them are left to the caller.
    out = torch.zeros_like(src)
    row_kernels.scale_rows(src, scale[:40], out=out)
    assert torch.equal(out[:40], (src[:40].float() * scale[:40, :, None]).to(src.dtype)) and not out[40:].any()


@hardware_test(res=_CUDA, num_cards=1)
def test_kernels_decline_layouts_they_do_not_run():
    assert row_kernels.row_kernels_supported(_bf16(4, 6, 32), _bf16(4, 100))
    # A head width the register tiles cannot hold, a wider dtype, a host tensor, strided features.
    assert not row_kernels.row_kernels_supported(_bf16(4, 6, 24))
    assert not row_kernels.row_kernels_supported(_bf16(4, 6, 32).float())
    assert not row_kernels.row_kernels_supported(_bf16(4, 6, 32).cpu())
    assert not row_kernels.row_kernels_supported(_bf16(4, 6, 32)[..., ::2])
    assert mhc_kernels.mhc_kernels_supported(_bf16(5, 4, 12))
    assert not mhc_kernels.mhc_kernels_supported(_bf16(5, 3, 12))
    assert not mhc_kernels.mhc_kernels_supported(_bf16(5, 4, 12).float())
    assert not kernels.routed_experts_supported(_bf16(5, 2, 96), _bf16(4, 512, 96), _bf16(4, 96, 256))


@hardware_test(res=_CUDA, num_cards=1)
def test_widen_rows_matches_float_for_partial_blocks_and_strided_views():
    data = _bf16(2311, 2, 63, seed=3)
    for x in (data, data[:15], data[::2], data[:, 0], data.float()):
        assert torch.equal(row_kernels.widen_rows(x).view(torch.int32), x.float().view(torch.int32))


@hardware_test(res=_CUDA, num_cards=1)
def test_swiglu_kernel_matches_the_eager_activation():
    x = _bf16(67, 2 * 2100, seed=15, scale=4.0)
    x[0, :8] = torch.tensor([9.0, -9.0, 7.0, -7.0, 0.0, 30.0, -30.0, 1.0])
    gate, linear = x.double().chunk(2, dim=-1)
    gate, linear = gate.clamp(max=7.0), linear.clamp(-7.0, 7.0)
    exact = gate * torch.sigmoid(1.702 * gate) * (linear + 1)
    _assert_as_accurate(row_kernels.swiglu7_rows(x), swiglu7(x).to(x.dtype), exact)


@hardware_test(res=_CUDA, num_cards=1)
def test_fused_kernels_keep_the_model_output_and_deterministic_mode_keeps_the_reference(monkeypatch):
    model = Magi2BaseTransformer(_tiny_config()).eval()
    _initialize(model)
    x, text, coords, modality, time_features, valid = _inputs()
    with torch.inference_mode():
        reference = model(x, text, coords, modality, time_features, valid)
        model = model.cuda()
        args = [tensor.cuda() for tensor in (x, text, coords, modality, time_features)]

        previous = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            eager = model(*args, valid)
            assert torch.equal(eager, model(*args, valid))
        finally:
            torch.use_deterministic_algorithms(previous, warn_only=warn_only)

        monkeypatch.setattr(modeling_module.base_policy, "deterministic", lambda: False)
        used: list[str] = []

        def track(module, name):
            kernel = getattr(module, name)

            def run(*args, **kwargs):
                used.append(name)
                return kernel(*args, **kwargs)

            monkeypatch.setattr(module, name, run)

        for name in ("rms_norm_rows", "norm_permute_rope", "scale_rows", "swiglu7_rows"):
            track(row_kernels, name)
        for name in ("mhc_mean_square", "mhc_sinkhorn", "mhc_pre_mix", "mhc_post_mix"):
            track(mhc_kernels, name)
        fused = model(*args, valid)
        assert torch.equal(fused, model(*args, valid))

        for layer in model.layers:
            monkeypatch.setattr(layer.attention, "_can_overlap_gate", True)
        assert torch.equal(fused, model(*args, valid))
        monkeypatch.setattr(modeling_module, "_optimized_kernels_enabled", lambda _: False)
        calls = len(used)
        unfused = model(*args, valid)
        assert len(used) == calls

    assert set(used) == {
        "rms_norm_rows",
        "norm_permute_rope",
        "scale_rows",
        "swiglu7_rows",
        "mhc_mean_square",
        "mhc_sinkhorn",
        "mhc_pre_mix",
        "mhc_post_mix",
    }
    # The kernels move a few BF16 roundings, which the routed layers amplify:
    # the same spread as between the host and the device arithmetic.
    spread = ((eager.cpu() - reference).norm() / reference.norm()).item()
    for output in (fused, unfused):
        assert ((output - eager).norm() / eager.norm()).item() <= max(2 * spread, 0.05)


@hardware_test(res=_CUDA, num_cards=1)
def test_single_sequence_fa4_matches_packed_attention_and_lse(monkeypatch):
    from vllm_omni.diffusion.models.magi2.layers.cuda.attention_ops import (
        _dense_fa4_kernel,
        single_sequence_fa4,
    )

    if resolve_vllm_flash_attn_version() != 4 or _dense_fa4_kernel(0) is None:
        pytest.skip("Requires SM103 and vLLM's dense FA4 kernel")
    generator = torch.Generator(device="cuda").manual_seed(4)
    qkv = torch.randn((65541, 10, 128), dtype=torch.bfloat16, generator=generator, device="cuda")
    q, k, v = qkv.split((8, 1, 1), dim=1)
    assert single_sequence_fa4(q[:5], k[:5], v[:5]) is None
    assert single_sequence_fa4(q, k[:-1], v[:-1]) is None
    with monkeypatch.context() as patch:
        patch.setattr(modeling_module, "_optimized_kernels_enabled", lambda _: False)
        reference = modeling_module._attention_block(q, k, v)
    dense = single_sequence_fa4(q, k, v)
    assert dense is not None
    actual = modeling_module._attention_block(q, k, v)
    for a, b, c in zip(actual, dense, reference):
        assert torch.equal(a, b)
        torch.testing.assert_close(a, c, atol=1e-4, rtol=1e-3)


@hardware_test(res=_CUDA, num_cards=1)
@torch.inference_mode()
def test_sm103_schedule_preserves_dense_attention_and_sink_bits(monkeypatch):
    from vllm_omni.diffusion.models.magi2.layers.cuda import attention_ops

    rows = 65543
    if attention_ops._dense_fa4_kernel(0) is None or attention_ops._sm103_schedule(rows, 0) is None:
        pytest.skip("Requires SM103 and vLLM FA4 forward configuration")
    gen = torch.Generator(device="cuda").manual_seed(12)
    qkv = torch.randn((rows, 10, 128), device="cuda", dtype=torch.bfloat16, generator=gen)
    inputs = tuple(x.contiguous() for x in qkv.split([8, 1, 1], dim=1))
    with monkeypatch.context() as patch:
        patch.setattr(attention_ops, "_sm103_schedule", lambda *_: None)
        reference = attention_ops.single_sequence_fa4(*inputs)
    actual = attention_ops.single_sequence_fa4(*inputs)
    assert reference is not None and actual is not None
    for out, expected in zip(actual, reference):
        assert torch.equal(out.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
    monkeypatch.setattr(attention_ops, "_sm103_schedule", lambda *_: None)
    fallback = attention_ops.single_sequence_fa4(*inputs)
    assert fallback is not None
    for out, expected in zip(fallback, reference):
        assert torch.equal(out, expected)


@hardware_test(res=_CUDA, num_cards=1)
def test_pinned_video_to_host_matches_synchronous_transfer():
    from vllm_omni.diffusion.models.magi2.pipeline_magi2_base import _video_to_host

    x = torch.linspace(-1.2, 1.2, 3 * 33 * 64 * 48, device="cuda", dtype=torch.float32).reshape(3, 33, 64, 48)
    expected = _video_to_host(x, pin_memory=False)
    actual = _video_to_host(x, pin_memory=True)
    assert actual.flags.c_contiguous
    assert (actual == expected).all()


@hardware_test(res=_CUDA, num_cards=1)
@torch.inference_mode()
def test_u4_dense_fa4_preserves_packed_output_and_lse():
    from vllm_omni.diffusion.models.magi2.layers.cuda import attention_ops as ops
    from vllm_omni.diffusion.models.magi2.layers.cuda.base_query_shift import DenseU4, _supported

    dev = torch.device("cuda", torch.accelerator.current_device_index())
    n = 65543
    if resolve_vllm_flash_attn_version() != 4 or ops._dense_fa4_kernel(dev.index) is None:
        pytest.skip("Requires SM103 and vLLM FA4")
    if ops._sm103_schedule(n, dev.index, kv_heads=2) is None:
        pytest.skip("Requires the SM103 FA4 configuration interface")
    gen = torch.Generator(device=dev).manual_seed(21)
    q, k, v = [
        torch.randint(-128, 128, (n, h, 128), device=dev, dtype=torch.int16, generator=gen).bfloat16().div_(64)
        for h in (16, 2, 2)
    ]
    if not _supported(q, k):
        pytest.skip("Requires the supported SM103 schedule")
    ref = modeling_module._attention_block
    policy = DenseU4()
    for first in (True, False):
        if not first:
            q.neg_()
        expected = ref(q, k, v)
        actual = policy.run(ref, q, k, v)
        for a, b, t in zip(actual, expected, (torch.int16, torch.int32), strict=True):
            assert torch.equal(a.view(t), b.view(t))
        assert policy.counts["verified"] == 1 and policy.counts["dense"] == int(not first)
        assert policy.counts["qk_shifted"] == (1 if first else 2)
    q[-1, -1, -1] = 512.0
    expected = ref(q, k, v)
    actual = policy.run(ref, q, k, v)
    assert policy.counts["qk_rejected"] == 1
    for a, b, t in zip(actual, expected, (torch.int16, torch.int32), strict=True):
        assert torch.equal(a.view(t), b.view(t))
