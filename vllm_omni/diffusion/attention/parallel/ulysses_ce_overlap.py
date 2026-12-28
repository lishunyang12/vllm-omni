# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Strict Ulysses attention with copy-engine head-chunk overlap and SM-free cross-GPU signalling.

Plain strict Ulysses exchanges Q/K/V, runs attention and exchanges the output back to back. Here the rank-local heads
are split into ``chunks`` groups and every transfer runs on copy engines (cudaMemcpy2DAsync into peers' symmetric
memory), ordered across GPUs with CUDA stream memory operations (cuStreamWriteValue32 / cuStreamWaitValue32) instead
of kernels. Nothing in the exchange occupies an SM, so it hides behind attention, which runs on the compute stream:
chunk c+1's inputs arrive and chunk c-1's outputs leave while chunk c is computing.

Copies that stay on one GPU (a rank's own rows) are SM work: the driver runs device-to-device memcpy as kernels, which
cannot start while attention holds every SM, so they run on the compute stream (inputs once up front as one strided
copy per tensor, each output chunk right after its attention). Only peer transfers go to copy engines, one stream per
peer so the engines' per-operation latency overlaps across peers.

Each rank keeps the standard Ulysses head assignment (rank r owns heads [r*H/N, (r+1)*H/N)) and computes every head
with the same attention kernel over the same K/V, so the result is bit-identical to plain Ulysses whenever the kernel's
per-head result does not depend on how many heads one call covers. Attention reads its inputs from, and the caller
reads the output from, the symmetric workspace (no copy-out): the output view stays valid until the next call, whose
first action publishes READY only after earlier work on the compute stream has finished.

Flags (uint32, monotonic epochs, one slot per writer rank) live at the start of each rank's workspace:
``READY[N]``: writer's regions are free for this epoch; ``IN[chunks][N]``: writer's chunk inputs landed here;
``OUT[N]``: writer's outputs for every chunk landed here.
"""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable
from functools import cache, lru_cache

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from vllm_omni.diffusion.distributed.a2a_permute import _SYMM_WORKSPACES, _ce_runtime

_WAIT_GEQ = 0x0
_COPY_DEFAULT = 4  # cudaMemcpyDefault: peer pointers come from the symmetric-memory mappings
_ALIGN = 4096


@cache
def _driver() -> ctypes.CDLL:
    lib = ctypes.CDLL("libcuda.so.1")
    for name in ("cuStreamWriteValue32_v2", "cuStreamWaitValue32_v2"):
        fn = getattr(lib, name)
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
    return lib


def _check(result: int, what: str) -> None:
    if result != 0:
        raise RuntimeError(f"{what} failed with error {result}")


class CEOverlapUlysses:
    """One grow-only workspace per (group, device); call ``run`` once per attention layer, from one stream.

    The workspace is sized for the largest local shape seen and smaller shapes reuse it, so mixed resolutions and
    durations do not add allocations. Growth is collective (every rank sees the same shapes in lockstep).
    """

    def __init__(self, group: dist.ProcessGroup, *, device: torch.device) -> None:
        self.group = group
        self.n, self.rank = dist.get_world_size(group), dist.get_rank(group)
        self.device = device
        self.alloc: torch.Tensor | None = None
        self.capacity = 0
        self.max_chunks = 0
        self.layout: tuple | None = None
        self.epoch = 0
        self.peers = [(self.rank + i) % self.n for i in range(1, self.n)]
        self.t_in = {p: torch.cuda.Stream(device=device) for p in self.peers}
        self.t_out = {p: torch.cuda.Stream(device=device) for p in self.peers}
        self.ev_inputs = torch.cuda.Event()
        self.ev_attn: list[torch.cuda.Event] = []
        self.ev_in_done = {p: torch.cuda.Event() for p in self.peers}
        self.ev_out_done = {p: torch.cuda.Event() for p in self.peers}
        _driver()
        _ce_runtime()

    def _flag_bytes(self, chunks: int) -> int:
        # READY[N], OUT[N], IN[chunks][N] at the start of the workspace, so their addresses never hold data.
        return -(-4 * self.n * (chunks + 2) // _ALIGN) * _ALIGN

    def _configure(
        self, seq_local: int, heads: int, head_dim: int, chunks: int, dtype: torch.dtype, kv_heads: int | None = None
    ) -> None:
        kv_heads = heads if kv_heads is None else kv_heads
        layout = (seq_local, heads, head_dim, chunks, dtype, kv_heads)
        if layout == self.layout:
            return
        n, rank = self.n, self.rank
        if chunks < 1 or heads % (n * chunks):
            raise ValueError(f"heads {heads} not divisible by world size {n} x chunks {chunks}")
        if kv_heads <= 0 or heads % kv_heads or kv_heads % n:
            raise ValueError("Ulysses overlap needs complete GQA groups on each rank")
        kv_chunks = min(chunks, kv_heads // n)
        if kv_heads % (n * kv_chunks) or chunks % kv_chunks:
            raise ValueError("Ulysses overlap chunks must align with KV head groups")
        es = torch.empty((), dtype=dtype).element_size()
        hc = heads // (n * chunks)
        data_bytes = 2 * seq_local * (heads + kv_heads) * head_dim * es
        max_chunks = max(chunks, self.max_chunks)
        required = self._flag_bytes(max_chunks) + data_bytes
        if self.alloc is None or required > self.capacity or max_chunks > self.max_chunks:
            self._grow(max(required, self.capacity), max_chunks)
        self.s, self.h, self.d, self.k, self.hc, self.es, self.dtype = seq_local, heads, head_dim, chunks, hc, es, dtype
        self.data_off = self._flag_bytes(self.max_chunks)
        alloc = self.alloc
        assert alloc is not None
        offset = self.data_off
        self.head_counts = (heads, kv_heads, kv_heads)
        self.banks = []
        self.self_inputs = []
        views = []
        for h, count in zip(self.head_counts, (chunks, kv_chunks, kv_chunks)):
            width = h // (n * count)
            bank_bytes = seq_local * h * head_dim * es
            bank = alloc[offset : offset + bank_bytes].view(dtype).view(count, n, seq_local, width, head_dim)
            self.banks.append((offset, width, chunks // count))
            self.self_inputs.append(bank[:, rank])
            views.append(bank.view(count, 1, n * seq_local, width, head_dim))
            offset += bank_bytes
        self.inputs = [
            (views[0][c], views[1][c * kv_chunks // chunks], views[2][c * kv_chunks // chunks]) for c in range(chunks)
        ]
        self.out_off = offset
        self.output = (
            alloc[self.out_off : self.out_off + seq_local * heads * head_dim * es]
            .view(dtype)
            .view(1, seq_local, heads, head_dim)
        )
        while len(self.ev_attn) < chunks:
            self.ev_attn.append(torch.cuda.Event())
        self.layout = layout

    def _grow(self, capacity: int, max_chunks: int) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "ulysses_ce_overlap: cannot grow the symmetric-memory workspace during CUDA graph capture; "
                "warm up the maximum request shape before capture"
            )
        # Like a2a_permute's grow-only workspace: nothing may still use the previous allocation when it is released.
        torch.accelerator.synchronize(self.device)
        # cuMemCreate cannot reuse free blocks held by PyTorch's caching allocator.
        torch.accelerator.empty_cache()
        alloc = symm_mem._SymmetricMemory.empty_strided_p2p((capacity,), (1,), torch.uint8, self.device)
        alloc.zero_()  # flags start below every epoch
        self._bind(alloc, max_chunks)

    def _bind(self, alloc: torch.Tensor, max_chunks: int) -> None:
        capacity = alloc.numel()
        handle = symm_mem.rendezvous(alloc, self.group.group_name)
        torch.accelerator.synchronize(self.device)
        dist.barrier(group=self.group)
        self.alloc, self.handle, self.capacity, self.max_chunks = alloc, handle, capacity, max_chunks
        self.peer_base = [int(p) for p in handle.buffer_ptrs]
        self.local_base = alloc.data_ptr()
        self.epoch = 0
        self.layout = None

    def _slot(self, kind: str, writer: int, chunk: int = 0) -> int:
        n = self.n
        return 4 * {"ready": writer, "out": n + writer, "in": 2 * n + chunk * n + writer}[kind]

    def _signal(self, stream: torch.Stream, peer: int, kind: str, chunk: int = 0) -> None:
        address = self.peer_base[peer] + self._slot(kind, self.rank, chunk)
        ptr = stream.native_handle if hasattr(stream, "native_handle") else stream.cuda_stream
        _check(_driver().cuStreamWriteValue32_v2(ptr, address, self.epoch, 0), "cuStreamWriteValue32")

    def _wait(self, stream: torch.Stream, writer: int, kind: str, chunk: int = 0) -> None:
        address = self.local_base + self._slot(kind, writer, chunk)
        ptr = stream.native_handle if hasattr(stream, "native_handle") else stream.cuda_stream
        _check(
            _driver().cuStreamWaitValue32_v2(ptr, address, self.epoch, _WAIT_GEQ),
            "cuStreamWaitValue32",
        )

    def _copy(self, stream, dst, dpitch, src, spitch, width, height) -> None:
        runtime = _ce_runtime()
        runtime.CUDART_CHECK(
            runtime.lib.cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, _COPY_DEFAULT, stream.cuda_stream)
        )

    @torch.compiler.disable
    def run(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """(1, s, H, D) local Q/K/V -> (1, s, H, D) attention output (a view into the workspace)."""
        n, rank, s, h, d, k, hc, es = self.n, self.rank, self.s, self.h, self.d, self.k, self.hc, self.es
        for x, heads in zip((query, key, value), self.head_counts):
            expected = (1, s, heads, d)
            if tuple(x.shape) != expected or x.dtype != self.dtype or x.stride(-1) != 1 or x.stride(-2) != d:
                raise ValueError(
                    f"expected {expected} {self.dtype} with dense heads, got {tuple(x.shape)} {x.stride()}"
                )
        compute = torch.cuda.current_stream(self.device)
        self.epoch += 1
        width, hpr = hc * d * es, h // n

        # Publish READY: everything earlier on this stream (previous attention and output consumers) has finished.
        for p in self.peers:
            self._signal(compute, p, "ready")
        self.ev_inputs.record(compute)

        # Peer inputs: each peer's stream pushes this rank's rows of every chunk, then raises IN for that chunk.
        sources = [(x.data_ptr(), x.stride(1) * es) for x in (query, key, value)]
        for p in self.peers:
            stream = self.t_in[p]
            stream.wait_event(self.ev_inputs)
            self._wait(stream, p, "ready")
            for c in range(k):
                for (ptr, pitch), heads, (offset, group_heads, reuse) in zip(sources, self.head_counts, self.banks):
                    if c % reuse:
                        continue
                    part = c // reuse
                    nbytes = group_heads * d * es
                    head0 = p * (heads // n) + part * group_heads
                    dst = self.peer_base[p] + offset + (part * n + rank) * s * nbytes
                    self._copy(stream, dst, nbytes, ptr + head0 * d * es, pitch, nbytes, s)
                self._signal(stream, p, "in", c)
            self.ev_in_done[p].record(stream)

        # Own input rows: one strided SM copy per tensor while the first peer chunk is in flight.
        for dst, x in zip(self.self_inputs, (query, key, value)):
            owned = x.shape[2] // n
            rows = x[0, :, rank * owned : (rank + 1) * owned]
            dst.copy_(rows.view(s, dst.shape[0], dst.shape[2], d).permute(1, 0, 2, 3))

        for p in self.peers:
            self.t_out[p].wait_event(self.ev_inputs)
            self._wait(self.t_out[p], p, "ready")
        pending = []
        for c in range(k):
            for p in self.peers:
                self._wait(compute, p, "in", c)
            q, kk, v = self.inputs[c]
            out = attn_fn(q, kk, v)  # (1, N*s, hc, D)
            if out.stride(-1) != 1 or out.stride(-2) != d or out.stride(1) != hc * d:
                out = out.contiguous()
            pending.append(out)
            self.ev_attn[c].record(compute)
            col0 = rank * hpr + c * hc
            for p in self.peers:
                stream = self.t_out[p]
                stream.wait_event(self.ev_attn[c])
                dst = self.peer_base[p] + self.out_off + col0 * d * es
                self._copy(stream, dst, h * d * es, out.data_ptr() + p * s * width, width, width, s)
            self.output[0, :, col0 : col0 + hc].copy_(out[0, rank * s : (rank + 1) * s])
        for p in self.peers:
            self._signal(self.t_out[p], p, "out")
            self.ev_out_done[p].record(self.t_out[p])

        # Every peer's output rows have landed; sources and chunk outputs may be released afterwards.
        for p in self.peers:
            compute.wait_event(self.ev_in_done[p])
            compute.wait_event(self.ev_out_done[p])
            self._wait(compute, p, "out")
        del pending
        return self.output


@lru_cache(maxsize=32)
def _query_stripes(size: int, rows: int, valid: int, last: int, cuts: tuple[int, ...]):
    """Rotate only valid Q rows. Return the inverse scatter for every contiguous output interval."""
    pivot = (last + 1) % size * rows
    spans = tuple(((p * rows - pivot) % valid, min(rows, valid - p * rows)) for p in range(size))
    sends = []
    for start, stop in zip((0, *cuts), (*cuts, valid), strict=True):
        pieces = []
        for p, (origin, count) in enumerate(spans):
            a, b = max(start, origin), min(stop, origin + count)
            if a < b:
                pieces.append((p, a - start, a - origin, b - a))
        sends.append(tuple(pieces))
    return spans, tuple(sends)


class CEQueryPair(CEOverlapUlysses):
    """Share a query suffix with one peer after consuming a zero-copy Ulysses Q prefix.

    Both peers finish reading the prefix before any remote write to it. The helper uses
    this space for the incoming Q tail and full K/V. Its partner uses the same space
    for the returned output and LSE. All accesses finish before the next CE exchange.
    """

    def __init__(self, group: dist.ProcessGroup, *, device: torch.device):
        super().__init__(group, device=device)
        self._flags = symm_mem._SymmetricMemory.empty_strided_p2p((self._flag_bytes(2),), (1,), torch.uint8, device)
        self._flags.zero_()

    @classmethod
    def current(cls, group: dist.ProcessGroup, device: torch.device) -> CEQueryPair | None:
        runner = _RUNNERS.get(("pair", group.group_name, device))
        return runner if isinstance(runner, cls) else None

    def workspace(self, q: torch.Tensor):
        ws = _SYMM_WORKSPACES.get((q.device, self.group.group_name))
        if ws is None or ws.stream_id != torch.accelerator.current_stream(q.device).native_handle:
            return None
        return ws if q.data_ptr() == ws.allocation.data_ptr() else None

    def connect(self) -> None:
        """Enter rendezvous only after every rank has accepted the allocation and local checks."""
        if self.alloc is None:
            self._bind(self._flags, 2)
            _RUNNERS[("pair", self.group.group_name, self.device)] = self

    def run_pair(
        self,
        q,
        k,
        v,
        link: tuple[int, bool],
        prefix: int,
        tail: int,
        attend: Callable,
        *,
        consumed: torch.Tensor | None = None,
    ):
        prior = q[:prefix] if consumed is None else consumed
        if consumed is not None and prior.data_ptr() + prior.nbytes != q.data_ptr():
            raise ValueError("The borrowed Q prefix must immediately precede the active queries")
        ws = self.workspace(prior)
        if ws is None:
            raise RuntimeError("The active CE query pair lost ownership of its zero-copy input")
        peer, helper = link
        stream = self.t_in[peer]
        main = torch.accelerator.current_stream(q.device)
        target = int(ws.handle.buffer_ptrs[peer])
        scratch = ws.allocation[: prior.nbytes]
        split = q[-tail:].nbytes
        if split + k.nbytes + v.nbytes > scratch.numel():
            raise ValueError("The consumed Q prefix is too small for the peer payload")

        def push(offset, x):
            if not x.is_contiguous() or offset + x.nbytes > scratch.numel():
                raise ValueError("Invalid Ulysses query-pair payload")
            self._copy(stream, target + offset, x.nbytes, x.data_ptr(), x.nbytes, x.nbytes, 1)

        y = torch.empty_like(q)
        z = torch.empty((q.size(1), len(q)), device=q.device, dtype=torch.float32)
        if prefix:
            attend(q[:prefix], k, v, y[:prefix], z[:, :prefix])
        self.epoch += 1
        stream.wait_stream(main)
        if helper:
            self._signal(stream, peer, "ready")
            self._wait(stream, peer, "in")
            attend(q[prefix:], k, v, y[prefix:], z[:, prefix:])
            a = scratch[:split].view(q.dtype).view_as(q[-tail:])
            b = scratch[split : split + k.nbytes].view(k.dtype).view_as(k)
            c = scratch[split + k.nbytes : split + k.nbytes + v.nbytes].view(v.dtype).view_as(v)
            with stream:
                out, lse = attend(a, b, c)
            push(0, out)
            push(split, lse)
            self._signal(stream, peer, "out")
        else:
            self._wait(stream, peer, "ready")
            push(0, q[-tail:])
            push(split, k)
            push(split + k.nbytes, v)
            self._signal(stream, peer, "in")
            attend(q[prefix:-tail], k, v, y[prefix:-tail], z[:, prefix:-tail])
            self._wait(stream, peer, "out")
        main.wait_stream(stream)
        if not helper:
            y[-tail:].copy_(scratch[:split].view(y.dtype).view_as(y[-tail:]))
            end = split + z[:, -tail:].nbytes
            z[:, -tail:].copy_(scratch[split:end].view(z.dtype).view_as(z[:, -tail:]))
        return y, z

    def run_compact(self, q, k, v, valid, last, cuts, attend, scale, body):
        """Reuse the existing zero-copy CE allocation across three ordered signal epochs.

        The first publishes KV and a prefix of Q ahead of the remaining Q rows. The pair
        exchange borrows completed Q rows in the second. The last allows peer writes of O
        only after every remaining local Q read is independent of the shared allocation.
        """
        rows, heads, dim = q.shape
        size, rank = self.n, self.rank
        main = torch.accelerator.current_stream(q.device)
        ws = _SYMM_WORKSPACES.get((q.device, self.group.group_name))
        if ws is None or ws.stream_id != main.native_handle or ws.capacity_bytes < q.nbytes + k.nbytes + v.nbytes:
            raise RuntimeError("The compact Ulysses exchange requires the calibrated CE workspace and stream")
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        spans, sends = _query_stripes(size, rows, valid, last, cuts)
        origin, count = spans[rank]
        front = max(0, min(count, cuts[0] - origin))
        stripe = heads // size
        width = dim * q.element_size()
        ptrs = ws.handle.buffer_ptrs
        base = ws.allocation
        x = base[: q.nbytes].view(q.dtype).view(size * rows, stripe, dim)
        kv = base[q.nbytes : q.nbytes + k.nbytes + v.nbytes].view(q.dtype).view(2, size * rows, 1, dim)
        self.epoch += 1
        for p in self.peers:
            self._signal(main, p, "ready")
        for p in self.peers:
            s = self.t_in[p]
            s.wait_stream(main)
            self._wait(s, p, "ready")
            for i, t in enumerate((k, v)):
                dst = int(ptrs[p]) + q.nbytes + i * k.nbytes + rank * rows * width
                self._copy(s, dst, width, t.data_ptr() + p * width, size * width, width, rows)
            pitch = heads * width
            span = stripe * width
            for i, (start, end) in enumerate(((0, front), (front, count))):
                if end > start:
                    dst = int(ptrs[p]) + (origin + start) * span
                    src = q.data_ptr() + start * pitch + p * span
                    self._copy(s, dst, span, src, pitch, span, end - start)
                self._signal(s, p, "in", i)
        x[origin : origin + count].copy_(q[:count, rank * stripe : (rank + 1) * stripe])
        for dst, t in zip(kv.unbind(), (k, v), strict=True):
            dst[rank * rows : (rank + 1) * rows].copy_(t[:, rank : rank + 1])

        key, value = kv[0, :valid], kv[1, :valid]
        a, b, c = cuts
        for p in self.peers:
            self._wait(main, p, "in", 0)
        pending = [scale(*attend(x[:a], key, value))]
        for p in self.peers:
            self._wait(main, p, "in", 1)
        middle, link, tail = body(x[a:b], key, value, rank, self.epoch)
        pending.append(scale(*middle))
        del middle
        pair = self.run_pair(x[b:c], key, value, link, 0, tail, attend, consumed=x[:b])
        pending.append(scale(*pair))
        del pair
        final = x[c:valid].clone()

        self.epoch += 1
        for p in self.peers:
            self._signal(main, p, "ready")
        for p in self.peers:
            self._wait(self.t_in[p], p, "ready")
        output = x.view(rows, heads, dim)
        output[count:].zero_()
        for i, pieces in enumerate(sends):
            if i == 3:
                pending.append(scale(*attend(final, key, value)))
            out = pending[i]
            for p, src, start, length in pieces:
                data = out[src : src + length]
                if p == rank:
                    output[start : start + length, rank * stripe : (rank + 1) * stripe].copy_(data)
                else:
                    s = self.t_in[p]
                    s.wait_stream(main)
                    dst = int(ptrs[p]) + (start * heads + rank * stripe) * width
                    self._copy(
                        s,
                        dst,
                        heads * width,
                        data.data_ptr(),
                        data.stride(0) * data.element_size(),
                        stripe * width,
                        length,
                    )
        for p in self.peers:
            self._signal(self.t_in[p], p, "out")
        for p in self.peers:
            main.wait_stream(self.t_in[p])
            self._wait(main, p, "out")
        pending.clear()
        return output.clone()


_RUNNERS: dict[tuple, CEOverlapUlysses] = {}
# Whether the overlap is bit-identical to the standard exchange, per (group, attention kernel, shape, dtype, chunks).
# Shared by every layer; all ranks run the layers in the same order, so they fill it identically.
VERDICTS: dict[tuple, bool] = {}


def run_ulysses_ce_overlap(
    pg,
    query,
    key,
    value,
    attn_fn,
    *,
    chunks: int,
    chunk_sizes: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Overlap QKV exchange with attn_fn and return the runner's reusable output.

    CUDA workspace growth is collective across ranks. Explicit chunk_sizes
    select the ordered NPU layout and raise ValueError on other devices.
    """
    if query.device.type == "npu":
        # Ascend has no copy engines, so the same pipeline is built from asynchronous HCCL collectives.
        from vllm_omni.diffusion.attention.parallel.ulysses_overlap_npu import run_ulysses_overlap_npu

        return run_ulysses_overlap_npu(pg, query, key, value, attn_fn, chunks=chunks, chunk_sizes=chunk_sizes)
    if chunk_sizes is not None:
        raise ValueError("explicit chunk sizes require NPU HCCL overlap")
    _, s, h, d = query.shape
    cache_key = (pg.group_name, query.device)
    runner = _RUNNERS.get(cache_key)
    if runner is None:
        runner = _RUNNERS[cache_key] = CEOverlapUlysses(pg, device=query.device)
    runner._configure(s, h, d, chunks, query.dtype, kv_heads=key.size(2))
    return runner.run(query, key, value, attn_fn)


def clear_ulysses_ce_overlap_runners() -> None:
    """Release the runners' symmetric-memory workspaces during worker shutdown (called by
    ``a2a_permute.clear_a2a_permute_workspaces``)."""
    VERDICTS.clear()
    npu = sys.modules.get("vllm_omni.diffusion.attention.parallel.ulysses_overlap_npu")
    if npu is not None:
        npu.clear_ulysses_overlap_npu_runners()
    if not _RUNNERS:
        return
    for device in {runner.device for runner in _RUNNERS.values()}:
        torch.accelerator.synchronize(device)
    _RUNNERS.clear()
