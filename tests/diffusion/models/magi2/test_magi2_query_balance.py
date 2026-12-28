# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shape, collective agreement, exactness and scratch ownership for MAGI-2 query balance."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.attention.parallel import ulysses_ce_overlap as ce
from vllm_omni.diffusion.models.magi2 import base_parallel
from vllm_omni.diffusion.models.magi2 import modeling_magi2_base as model
from vllm_omni.diffusion.models.magi2.layers.cuda import base_query_balance as balance
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@pytest.mark.parametrize("sms", [120, 132, 148, 152])
def test_partition(sms):
    wave = sms // 2 * 64
    for n in range(60000, 280000, 37):
        split = balance._partition(n, sms)
        if split is not None:
            prefix, tail = split
            assert prefix % wave == 0 and prefix + 8 * wave + tail == n
            assert (tail + 63) // 64 * 2 <= sms // 2
            assert prefix * 2048 >= tail * 2048 + 2 * n * 256
    assert balance._partition(wave * 30, sms) is None
    assert balance._partition(wave * 30 + wave // 2 + 1, sms) is None


def test_pair_vote():
    rows: list[list[float]] = [[229126, 189440, 1798, 0, v] for v in [5, 6, 6, 7, 3, 2, 1, 4]]
    for rank in range(8):
        pair = balance._pair(rows, rank)
        assert pair is not None
        peer, assist = pair
        assert balance._pair(rows, peer) == (rank, not assist)
        assert (rows[rank][-1] < rows[peer][-1]) == assist
    for field, value in [(1, 0), (2, 22), (3, 1), (4, float("nan")), (4, 0)]:
        bad = [list(r) for r in rows]
        bad[3][field] = value
        assert all(balance._pair(bad, r) is None for r in range(8))


def test_cpu_dispatch(monkeypatch):
    ref = Mock(return_value=object())
    state = balance.QueryBalance(object())
    x = torch.zeros(2, 8, 128)
    assert state.run(ref, x, x, x) is ref.return_value
    assert state.counts["ineligible"] == 1
    assert ref.call_count == 1
    q, k, v = [torch.randn(7, h, 128).bfloat16() for h in (8, 1, 1)]
    sink = torch.zeros(8)
    expected = model.attention_with_sinks(q, k, v, sink, 5)

    class Route:
        def run(self, base, a, b, c):
            assert a.shape[0] == b.shape[0] == c.shape[0] == 5
            return base(a, b, c)

    result = model.attention_with_sinks(q, k, v, sink, 5, balance=Route())
    assert torch.equal(result, expected) and not result[5:].count_nonzero()


class _Input:
    is_cuda = True
    device = torch.device("cpu")
    dtype = torch.bfloat16

    def __init__(self, n, h):
        self.shape = (n, h, 128)

    def __len__(self):
        return self.shape[0]

    def size(self, i):
        return self.shape[i]

    def is_contiguous(self):
        return True


@pytest.mark.parametrize("veto", [None, "remote", "local", "stale", "mode"])
@torch.no_grad()
def test_no_replay_and_collective_fallback(monkeypatch, veto):
    state = balance.QueryBalance(object())
    monkeypatch.setattr(balance.current_omni_platform, "is_graph_capturing", lambda: False)
    event = SimpleNamespace(record=lambda: None, synchronize=lambda: None, elapsed_time=lambda other: 1.0)
    monkeypatch.setattr(torch, "Event", lambda **kw: event)
    transport = Mock()
    monkeypatch.setattr(balance.CEQueryPair, "current", lambda group, device: transport)

    def candidate(q, k, v, result):
        if veto == "local":
            raise ValueError("unsupported FA4 configuration")
        return transport, object(), 30, 2, None

    monkeypatch.setattr(state, "_prepare", candidate)

    def gather(out, own, *, group):
        for tensor in out:
            tensor.copy_(own)
        if veto == "remote":
            out[6][1] = 0
        elif veto == "stale":
            out[6][3] = 1 - out[6][3]
        elif veto == "mode":
            out[6][4] = 1 - out[6][4]

    monkeypatch.setattr(balance.dist, "all_gather", gather)
    monkeypatch.setattr(balance.dist, "get_rank", lambda group: 0)
    ref = Mock()
    for n in (229126, 234247):
        q, k = _Input(n, 8), _Input(n, 1)
        for i in range(40):
            out = state.run(ref, q, k, k)
            if i < 8 or veto:
                assert out is ref.return_value
            else:
                assert out is transport.run_pair.return_value
    assert state.counts["agreements"] == 2
    assert state.counts["sampled"] == 16
    assert ref.call_count == (80 if veto else 16)
    assert transport.run_pair.call_count == (0 if veto else 64)
    assert state.counts["fallback"] == (64 if veto else 0)


@pytest.mark.parametrize("flip", [None, 0, 1])
def test_tail_gate_uses_integer_bits(monkeypatch, flip):
    monkeypatch.setattr(balance, "_partition", lambda n, sms: (64, 16))
    monkeypatch.setattr(balance.current_platform, "num_compute_units", lambda d: 148, raising=False)
    monkeypatch.setattr(
        balance.CEQueryPair,
        "current",
        lambda group, device: SimpleNamespace(device=device, workspace=lambda q: object()),
    )
    q, k = [torch.zeros(100, h, 128, dtype=torch.bfloat16) for h in (8, 1)]
    ref = (q, torch.zeros(8, 100))

    def fwd(a, b, c):
        assert len(b) == len(c) == 100 and len(a) == 16
        result = (a.clone(), torch.zeros(8, len(a)))
        if flip is not None:
            result[flip].flatten()[0] = -0.0
        return result

    monkeypatch.setattr(balance, "_sm103_schedule", lambda *a: fwd)
    plan = balance.QueryBalance(object())._prepare(q, k, k, ref)
    assert (plan is None) == (flip is not None)


@pytest.mark.parametrize("tail", [1, 83, 211])
def test_pair_scratch_lifetime(monkeypatch, tail):
    n, prefix = 640, 384
    group = [ce.CEQueryPair.__new__(ce.CEQueryPair) for _ in range(2)]
    slots = [torch.randint(-8, 9, (n, 8, 128)).bfloat16() for _ in group]
    flags = {name: Event() for name in ("ready", "in", "out")}
    storage = {}
    stream = Mock()
    stream.__enter__ = Mock()
    stream.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda d: stream)

    def publish(x):
        storage[x.data_ptr()] = x.flatten().view(torch.uint8)

    def evaluate(q, k, v, out=None, lse=None):
        y = q + k[0, 0] + v[-1, 0]
        z = q[:, :, 0].float().T.contiguous() + k[-1, 0, 1]
        if out is not None:
            out.copy_(y)
            lse.copy_(z)
        else:
            publish(y)
            publish(z)
        return y, z

    def worker(i):
        peer = 1 - i
        op = group[i]
        op.epoch, op.t_in = 0, [stream] * 2
        q = slots[i]
        k, v = torch.randint(-8, 9, (2, n, 1, 128)).bfloat16()
        clean = [x.clone() for x in (q, k, v)]
        expected = evaluate(q, k, v)
        for x in (q[-tail:], k, v):
            publish(x)
        ws = SimpleNamespace(allocation=q.view(torch.uint8).flatten(), handle=SimpleNamespace(buffer_ptrs=[0, 0]))
        op.workspace = lambda x: ws
        op._signal = lambda s, p, name: flags[name].set()

        def wait(s, p, name):
            assert flags[name].wait(10)

        op._wait = wait

        def copy(s, dst, pitch, src, src_pitch, width, height):
            assert pitch == src_pitch == width and height == 1
            assert dst + width <= prefix * 2048
            slots[peer].view(torch.uint8).flatten()[dst : dst + width].copy_(storage[src])

        op._copy = copy
        actual = op.run_pair(q, k, v, (peer, i == 0), prefix, tail, evaluate)
        assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
        assert torch.equal(q[prefix:], clean[0][prefix:])
        assert torch.equal(k, clean[1]) and torch.equal(v, clean[2])

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker, range(2)))


def test_scratch_requires_the_active_ce_buffer_and_stream(monkeypatch):
    pair = ce.CEQueryPair.__new__(ce.CEQueryPair)
    pair.group = SimpleNamespace(group_name="fixture")
    q = torch.zeros((32, 8, 128), dtype=torch.bfloat16)
    base = SimpleNamespace(allocation=q.view(torch.uint8).flatten(), stream_id=12)
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda dev: SimpleNamespace(native_handle=12))
    monkeypatch.setitem(ce._SYMM_WORKSPACES, (q.device, "fixture"), base)
    assert pair.workspace(q) is base
    assert pair.workspace(q.clone()) is None
    assert pair.workspace(q[1:]) is None
    base.stream_id = 13
    assert pair.workspace(q) is None


@pytest.mark.parametrize(("sparse", "optimized", "balanced"), [(0, True, True), (8, True, False), (0, False, False)])
def test_balance_never_intercepts_sparse_or_reference(monkeypatch, sparse, optimized, balanced):
    from vllm_omni.diffusion.models.magi2 import base_sparse

    monkeypatch.setattr(base_sparse, "get_sparse_attention", lambda *args, **kwargs: None)
    monkeypatch.setattr(model, "_optimized_kernels_enabled", lambda query: optimized)
    monkeypatch.setattr(model, "_use_row_kernels", lambda *args: False)
    q, k, v = [torch.randn(7, h, 128).bfloat16() for h in (8, 1, 1)]
    mask = SimpleNamespace(extra={"magi2_sinks": torch.zeros(8), "magi2_valid": 6, "magi2_video_rows": 5})
    single = Magi2ParallelGroup(None, 1, 0)
    policy = Mock(spec=balance.QueryBalance)
    policy.exchange.return_value = None
    policy.run.side_effect = lambda fn, *a: fn(*a)
    cfg = base_parallel.BaseParallel(single, single, query_balance=policy)
    layer = model.Magi2BaseAttentionKernel(cfg)
    layer.sparse_window = sparse
    result = layer(q, k, v, mask)
    assert result.shape == q.shape and not result[6:].count_nonzero()
    assert policy.run.call_count == policy.exchange.call_count == int(balanced)


def test_query_pair_released_with_ce_workspace(monkeypatch):
    import weakref

    monkeypatch.setattr(ce, "_RUNNERS", {})
    monkeypatch.setattr(ce, "VERDICTS", {})
    sync = Mock()
    monkeypatch.setattr(torch.accelerator, "synchronize", sync)
    group = SimpleNamespace(group_name="cleanup")
    dev = torch.device("cpu")
    owner = ce.CEQueryPair.__new__(ce.CEQueryPair)
    owner.device, owner.group, owner.alloc = dev, group, None
    owner._flags = torch.zeros(4096, dtype=torch.uint8)
    owner._bind = Mock()
    owner.connect()
    owner.alloc = owner._flags
    owner.connect()
    assert owner._bind.call_count == 1
    assert ce.CEQueryPair.current(group, dev) is owner
    handle = weakref.ref(owner)
    del owner
    assert handle() is not None
    ce.clear_ulysses_ce_overlap_runners()
    sync.assert_called_once_with(dev)
    assert ce.CEQueryPair.current(group, dev) is None
    assert handle() is None


@pytest.mark.parametrize("sms", [120, 132, 148, 152])
def test_compact_shape_coverage(sms):
    wave = sms // 2 * 64
    for n in range(66000, 340000, 317):
        layout = balance._partition(n, sms)
        if layout is None:
            continue
        p, t = layout
        cuts = balance._stripes(n, p, t)
        if cuts is None:
            continue
        a, b, c = cuts
        assert (a, c - b - t, n - c) == (4 * wave, 3 * wave, 2 * wave)
        assert b % wave == 0 and (b - t) * 8 >= 2 * n
        rows = (n + 7) // 8
        for last in range(8):
            spans, sends = ce._query_stripes(8, rows, n, last, cuts)
            assert min(start for start, count in spans) == 0
            assert sends[-1] == ((last, 0, spans[last][1] - (n - c), n - c),)
            for start, stop, parts in zip((0, *cuts), (*cuts, n), sends, strict=True):
                cursor = 0
                for r, src, dst, length in sorted(parts, key=lambda item: item[1]):
                    origin, count = spans[r]
                    assert src == cursor and 0 <= dst < dst + length <= count
                    assert start + src == origin + dst
                    cursor += length
                assert cursor == stop - start


@torch.no_grad()
def test_compact_dispatch_and_fallback(monkeypatch):
    state = balance.QueryBalance(object())
    monkeypatch.setattr(balance.current_omni_platform, "is_graph_capturing", lambda: False)
    n = 229126
    state._rows = n
    state._link = (1, True)
    state._execute = Mock()
    state._cuts = (18944, 203648, 219654)
    q, k = _Input((n + 7) // 8, 64), _Input((n + 7) // 8, 8)
    args = q, k, k, torch.zeros(64), n, Mock()
    op = Mock(rank=0)
    monkeypatch.setattr(balance.CEQueryPair, "current", lambda group, device: op)
    assert state.exchange(*args) == op.run_compact.return_value
    assert state.counts["compact"] == 1
    assert state.exchange(q, k, k, args[3], n - 1, args[5]) is None
    monkeypatch.setattr(balance.CEQueryPair, "current", lambda group, device: None)
    assert state.exchange(*args) is None
    assert state.counts["compact"] == 1


def test_compact_ce_protocol(monkeypatch):
    """Simulate the actual pitched CE copies for eight ranks and repeated signal epochs."""
    from threading import Condition

    rows, dim, unit = 55, 8, 1 << 32
    storage = [torch.zeros(rows * 80 * dim * 2, dtype=torch.uint8) for _ in range(8)]
    flags = {}
    condition = Condition()
    stream = Mock(native_handle=9)
    stream.__enter__ = Mock()
    stream.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda device: stream)
    operators = []
    for r in range(8):
        op = ce.CEQueryPair.__new__(ce.CEQueryPair)
        op.rank, op.n, op.epoch = r, 8, 0
        op.group = SimpleNamespace(group_name=f"cpu-{r}")
        op.peers = [p for p in range(8) if p != r]
        op.t_in = [stream] * 8
        handle = SimpleNamespace(buffer_ptrs=[unit * i for i in range(8)])
        slot = SimpleNamespace(handle=handle, stream_id=9, capacity_bytes=len(storage[r]), allocation=storage[r])
        monkeypatch.setitem(ce._SYMM_WORKSPACES, (torch.device("cpu"), op.group.group_name), slot)
        operators.append(op)

    def worker(r):
        op = operators[r]
        sources = [storage[r]]

        def keep(t):
            sources.append(t.flatten().view(torch.uint8))
            return t

        def publish(stream, peer, kind, chunk=0):
            with condition:
                flags[peer, r, kind, chunk] = op.epoch
                condition.notify_all()

        def wait(stream, peer, kind, chunk=0):
            with condition:
                assert condition.wait_for(lambda: flags.get((r, peer, kind, chunk), 0) >= op.epoch, timeout=10)

        def copy(stream, dst, pitch, src, stride, width, count):
            p, offset = divmod(dst, unit)
            b = next(t for t in sources if t.data_ptr() <= src < t.data_ptr() + t.nbytes)
            x = b[src - b.data_ptr() :].as_strided((count, width), (stride, 1))
            storage[p][offset:].as_strided((count, width), (pitch, 1)).copy_(x)

        op._signal, op._wait, op._copy = publish, wait, copy
        sl = slice(r * rows, (r + 1) * rows)
        local_q, local_k, local_v = [keep(t[sl]) for t in (q, k, v)]

        def attend(a, b, c, out=None, lse=None):
            y = a + b[0, 0] + c[-1, 0]
            z = a[:, :, 0].float().T.contiguous() + b[-1, 0, 0]
            if out is not None:
                out.copy_(y)
                lse.copy_(z)
            else:
                keep(y)
                keep(z)
            return y, z

        def scale(y, z):
            return keep((y + z.T[:, :, None] + r).bfloat16())

        rank_cuts = cuts if r < 4 or not last % 2 else (*cuts[:2], cuts[2] + 8)

        def body(piece, key, value, rank, epoch):
            assert rank == r and epoch == 3 * last + 1
            i = (r + last) % 8
            return attend(piece, key, value), ((7 - i - last) % 8, i < 4), tail + 8 * (last % 2)

        ans = op.run_compact(local_q, local_k, local_v, n, last, rank_cuts, attend, scale, body)
        kv = storage[r][local_q.nbytes :].view(torch.bfloat16).view(2, 8 * rows, 1, dim)
        assert torch.equal(kv[0], k[:, r : r + 1]) and torch.equal(kv[1], v[:, r : r + 1])
        return ans

    with ThreadPoolExecutor(max_workers=8) as pool:
        for last in range(8):
            n = rows * 8 - last
            tail = n % 8 or 4
            cuts = (32, n - 40 - tail, n - 16)
            q, k, v = [torch.randint(-8, 9, (rows * 8, h, dim)).bfloat16() for h in (64, 8, 8)]
            parts = list(pool.map(worker, range(8)))
            for x in storage:
                x.fill_(123)
            expected = torch.zeros_like(q)
            for r in range(8):
                sl = slice(r * 8, r * 8 + 8)
                y = q[:n, sl] + k[0, r] + v[n - 1, r]
                z = q[:n, sl, 0].float() + k[n - 1, r, 0]
                expected[:n, sl] = (y + z[:, :, None] + r).bfloat16()
            assert torch.equal(torch.cat(parts), expected)


def test_live_pairs():
    n, wave, tail = 229126, 4736, 1798
    speeds = [90.0, 90.0, 91.0, 91.5, 91.75, 92.0, 94.0, 99.0]
    reports = [[i, n, wave, tail, 6, 32 * wave, t] for i, t in enumerate(speeds)]
    for r in range(8):
        (peer, helper), count = balance._live_pair(reports[::-1], r)
        assert (peer, helper) == (7 - r, r < 4)
        assert balance._live_pair(reports, peer) == ((r, not helper), count)
        assert count == (tail + wave if r in (0, 1, 6, 7) else tail)
    for field, value in ((0, 1), (1, n + 1), (2, wave + 1), (3, tail - 1), (4, 7), (5, 0), (6, 0), (6, float("nan"))):
        bad = [row.copy() for row in reports]
        bad[0][field] = value
        with pytest.raises(RuntimeError):
            balance._live_pair(bad, 0)


@pytest.mark.parametrize("accepted", [False, True])
def test_adaptive_body_queues_before_vote(monkeypatch, accepted):
    state = balance.QueryBalance(object())
    state._cuts = (32, 344, 371)
    state._tail = 3
    state._cpu_group = object()
    calls: list[str | int] = []
    event = SimpleNamespace(
        record=lambda: calls.append("event"), synchronize=lambda: calls.append("sync"), elapsed_time=lambda other: 100.0
    )
    monkeypatch.setattr(torch, "Event", lambda **kw: event)

    def execute(x, k, v, out, lse):
        calls.append(len(x))
        out.copy_(x)
        lse.copy_(x[:, :, 0].float().T)

    def vote(out, value, *, group):
        assert group is state._cpu_group
        calls.append("gather")
        for i, row in enumerate(out):
            row.copy_(value)
            row[0] = 7 - i
            row[-1] = 100.0 + 7 - i

    state._execute = execute
    monkeypatch.setattr(balance.dist, "all_gather", vote)
    q = torch.randn(312, 8, 4).bfloat16()
    kv = torch.randn(387, 1, 4).bfloat16()
    shifted = q.neg(), kv.neg(), execute
    monkeypatch.setattr(balance, "scaled_attention", Mock(return_value=shifted if accepted else None))
    with torch.inference_mode():
        (y, z), link, count = state._body(q, kv, kv, 0, 1)
    assert state.counts["qk_rejected"] == int(not accepted)
    assert state.counts["qk_shifted"] == int(accepted)
    expected = shifted[0] if accepted else q
    assert calls == ["event", 256, "event", 56, "sync", "gather"]
    assert link == (7, True) and count == 11
    assert torch.equal(y.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(z.view(torch.int32), expected[:, :, 0].float().T.view(torch.int32))
    assert state.counts["extended"] == 1


@pytest.mark.parametrize("fault", [None, "short", "long", "backend", "members"])
def test_adaptive_gates_both_tail_lengths(monkeypatch, fault):
    from vllm_omni.diffusion.distributed import parallel_state

    dev_group = object()
    cpu_group = object()
    state = balance.QueryBalance(dev_group)
    monkeypatch.setattr(parallel_state, "get_world_group", lambda: SimpleNamespace(cpu_group=cpu_group))
    monkeypatch.setattr(balance.dist, "get_backend", lambda _: "nccl" if fault == "backend" else "gloo")
    monkeypatch.setattr(balance.dist, "get_world_size", lambda _: 8)
    monkeypatch.setattr(
        balance.dist,
        "get_process_group_ranks",
        lambda g: list(range(1, 9)) if g is cpu_group and fault == "members" else list(range(8)),
        raising=False,
    )
    monkeypatch.setattr(balance, "_partition", lambda n, sms: (320, 3))
    monkeypatch.setattr(balance.current_platform, "num_compute_units", lambda _: 148, raising=False)
    monkeypatch.setattr(
        balance.CEQueryPair,
        "current",
        lambda group, device: SimpleNamespace(device=device, workspace=lambda q: object()),
    )
    q = torch.zeros(387, 8, 128, dtype=torch.bfloat16)
    kv = torch.zeros(387, 1, 128, dtype=torch.bfloat16)
    called = []

    def fwd(a, b, c):
        m = len(a)
        called.append(m)
        out = a.clone()
        z = torch.zeros(8, m)
        if fault == "short" and m == 3:
            out[0, 0, 0] = -0.0
        if fault == "long" and m == 11:
            z[0, 0] = -0.0
        return out, z

    monkeypatch.setattr(balance, "_sm103_schedule", lambda *a: fwd)

    def scaled(a, b, c, out, lse):
        out.copy_(a)
        lse.zero_()

    monkeypatch.setattr(balance, "scaled_attention", lambda a, b, fn: (a, b, scaled))
    result = state._prepare(q, kv, kv, (q, torch.zeros(8, 387)))
    assert (result is not None) == (fault is None)
    assert called == ([] if fault in ("backend", "members") else [3] if fault == "short" else [3, 11])


@pytest.mark.parametrize("fault", [None, "input", "raw", "lse"])
def test_query_shift_verifies_body_on_unmodified_output(monkeypatch, fault):
    from vllm_omni.diffusion.distributed import parallel_state

    state = balance.QueryBalance(object())
    monkeypatch.setattr(parallel_state, "get_world_group", lambda: SimpleNamespace(cpu_group=object()))
    monkeypatch.setattr(balance.dist, "get_backend", lambda _: "gloo")
    monkeypatch.setattr(balance.dist, "get_world_size", lambda _: 8)
    monkeypatch.setattr(balance.dist, "get_process_group_ranks", lambda _: list(range(8)), raising=False)
    monkeypatch.setattr(balance, "_partition", lambda n, sms: (320, 3))
    monkeypatch.setattr(balance.current_platform, "num_compute_units", lambda _: 148, raising=False)
    monkeypatch.setattr(
        balance.CEQueryPair,
        "current",
        lambda group, device: SimpleNamespace(device=device, workspace=lambda q: object()),
    )
    q = torch.zeros(387, 8, 128, dtype=torch.bfloat16)
    k, v = [torch.zeros(387, 1, 128, dtype=torch.bfloat16) for _ in range(2)]
    calls = []

    def recode(body, keys, execute):
        assert len(body) == 312 and keys is k
        if fault == "input":
            return None
        return body.clone(), keys.clone(), lambda *args: execute(*args, softmax_scale=128**-0.5 * 2**-24)

    def fwd(a, b, c, out=None, lse=None, *, softmax_scale=128**-0.5):
        m = len(a)
        calls.append(m)
        assert c.data_ptr() == v.data_ptr()
        scaled = softmax_scale != 128**-0.5
        assert scaled == (m > 11)
        if scaled:
            assert softmax_scale == 128**-0.5 * 2**-24
        if out is None:
            out, lse = a.clone(), torch.zeros(8, m)
        else:
            out.copy_(a)
            lse.zero_()
        if scaled and m == 56:
            if fault == "raw":
                out[0, 0, 0] = -0.0
            if fault == "lse":
                lse[0, 0] = -0.0
        return out, lse

    monkeypatch.setattr(balance, "_sm103_schedule", lambda *a: fwd)
    monkeypatch.setattr(balance, "scaled_attention", recode)
    result = state._prepare(q, k, v, (q, torch.zeros(8, 387)))
    assert (result is not None) == (fault is None)
    assert not q.view(torch.int16).count_nonzero()
    assert state.counts["qk_verified"] == int(fault is None)
    assert calls == [3, 11] + ([] if fault == "input" else [256, 56])


def test_query_shift_requires_dense_fa4_and_active_inference(monkeypatch):
    from vllm_omni.diffusion.models.magi2.layers.cuda import base_query_shift as shift

    class Input(_Input):
        device = torch.device("cuda", 0)

        def numel(self):
            return self.shape[0] * self.shape[1] * self.shape[2]

    q, k = Input(4736, 8), Input(234247, 1)
    monkeypatch.setattr(shift, "HAS_TRITON", True)
    monkeypatch.setattr(shift.current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(shift.current_omni_platform, "is_graph_capturing", lambda: False)
    monkeypatch.setattr(shift, "_dense_fa4_kernel", lambda _: object())
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    assert not shift._supported(q, k)
    with torch.inference_mode():
        assert shift._supported(q, k)
        assert not shift._supported(k, q)
        assert shift._supported(Input(229126, 16), Input(229126, 2))
        assert not shift._supported(Input(229126, 16), Input(229126, 1))
        assert not shift._supported(Input(229126, 8), Input(229126, 2))
        assert not shift._supported(Input(2**20, 16), Input(2**20, 2))
        assert not shift._supported(Input(2**21, 8), Input(2**21, 1))
        monkeypatch.setattr(shift, "_dense_fa4_kernel", lambda _: None)
        assert not shift._supported(q, k)
