# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Dense Ulysses-8 query-tail balancing for the tuned MAGI-2 SM103 FA4 path."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from statistics import median

import torch
import torch.distributed as dist
from vllm.logger import init_logger
from vllm.platforms import current_platform

from vllm_omni.diffusion.attention.parallel.ulysses_ce_overlap import CEQueryPair
from vllm_omni.platforms import current_omni_platform

from .attention_ops import MIN_DENSE_ROWS, _sm103_schedule
from .base_query_shift import scaled_attention

logger = init_logger(__name__)


def _partition(rows: int, sms: int) -> tuple[int, int] | None:
    """A 2-CTA cluster processes two stages of 128 rows per CTA over eight packed Q heads.

    Move a partial final wave only if two tails fit in one wave. Keep eight waves
    on the sender to overlap the transfers and enough completed Q for the largest
    payload (tail Q and full K/V).
    """
    clusters = sms // 2
    if rows < MIN_DENSE_ROWS or clusters < 2:
        return None
    wave = 64 * clusters
    tail = rows % wave
    prefix = rows - tail - 8 * wave
    if not tail or 2 * math.ceil(tail / 64) > clusters or (prefix - tail) * 8 < rows * 2:
        return None
    return prefix, tail


def _stripes(n: int, prefix: int, tail: int) -> tuple[int, int, int] | None:
    """Keep a whole number of waves around the interior partial stripe."""
    wave = (n - prefix - tail) // 8
    first, end = 4 * wave, n - 2 * wave
    assist = end - 3 * wave - tail
    if assist <= first + 7 * wave or assist < 7 * ((n + 7) // 8) or (assist - tail - wave) * 8 < 2 * n:
        return None
    return first, assist, end


def _pair(records: list[list[float]], rank: int) -> tuple[int, bool] | None:
    """A veto, geometry mismatch or unusable timing keeps the ordinary path on every rank."""
    if any(row[:-1] != records[0][:-1] or row[1] <= 0 or not 0 < row[-1] < math.inf for row in records):
        return None
    order = sorted(range(len(records)), key=lambda i: records[i][-1])
    i = order.index(rank)
    return order[-1 - i], i < len(order) // 2


def _live_pair(records: list[list[float]], rank: int) -> tuple[tuple[int, bool], int]:
    """Extend a donation when the estimated time for the slower member of a pair decreases."""
    rows = sorted(records, key=lambda item: item[0])
    if [row[0] for row in rows] != list(range(8)):
        raise RuntimeError("Invalid MAGI-2 query ownership")
    pair = _pair([row[1:] for row in rows], rank)
    if pair is None:
        raise RuntimeError("MAGI-2 workers disagree on query geometry or timing")
    peer, _ = pair
    _, n, wave, tail, _, _, local = rows[rank]
    waves = math.ceil(n / wave)
    fast, slow = sorted((local, rows[peer][-1]))
    return pair, int(tail + wave if (waves - 1) * slow > (waves + 1) * fast else tail)


class QueryBalance:
    """Per-model state shared by the layers on a single CE stream.

    Calibrate on the first eight normal calls of each new shape. Check the
    donated suffix and, for adaptive pairings, the scaled body against the
    last result before the group vote. When the interior is large enough,
    gather timings while the next seven waves run. Otherwise keep fixed pairs.
    Only the current shape is retained.
    """

    def __init__(self, group: dist.ProcessGroup) -> None:
        self.group = group
        self._cpu_group: dist.ProcessGroup | None = None
        self._cuts: tuple[int, int, int] | None = None
        self._last = 0
        self.counts: Counter[str] = Counter()
        self._rows = 0
        self._events: list[tuple[torch.Event, torch.Event]] = []
        self._link: tuple[int, bool] | None = None
        self._execute: Callable | None = None
        self._prefix = self._tail = 0

    def _prepare(self, q, k, v, result):
        n, device = q.size(0), q.device
        partition = _partition(n, current_platform.num_compute_units(device.index))
        if partition is None:
            return None
        prefix, tail = partition
        sizes: tuple[int, ...] = (prefix, n - prefix, n - prefix - tail, tail)
        cuts = _stripes(n, prefix, tail)
        if cuts is not None:
            from vllm_omni.diffusion.distributed.parallel_state import get_world_group

            cpu = get_world_group().cpu_group
            if cpu is None or dist.get_backend(cpu) != "gloo" or dist.get_world_size(cpu) != 8:
                return None
            if set(dist.get_process_group_ranks(cpu)) != set(dist.get_process_group_ranks(self.group)):
                return None
            self._cpu_group = cpu
            a, b, c = cuts
            wave = a // 4
            sizes += (a, c - b, c - b - tail, n - c)
            sizes += (b - a - 7 * wave, 7 * wave, c - b - tail - wave, tail + wave)
        execute = _sm103_schedule(n, device.index, sizes)
        if execute is None:
            return None
        transport = CEQueryPair.current(self.group, device) or CEQueryPair(self.group, device=device)
        if transport.device != device or transport.workspace(q) is None:
            return None

        for length in (tail, tail + cuts[0] // 4) if cuts is not None else (tail,):
            y, z = execute(q[-length:], k, v)
            if not torch.equal(y.view(torch.int16), result[0][-length:].view(torch.int16)):
                return None
            if not torch.equal(z.view(torch.int32), result[1][:, -length:].view(torch.int32)):
                return None
        if cuts is not None:
            width = cuts[1] - cuts[0]
            trial = scaled_attention(q[:width], k, execute)
            if trial is None:
                return None
            x, key, scaled = trial
            split = width - 7 * (cuts[0] // 4)
            y = torch.empty_like(x)
            z = torch.empty((x.size(1), width), device=device, dtype=torch.float32)
            scaled(x[:split], key, v, y[:split], z[:, :split])
            scaled(x[split:], key, v, y[split:], z[:, split:])
            if not torch.equal(y.view(torch.int16), result[0][:width].view(torch.int16)):
                return None
            if not torch.equal(z.view(torch.int32), result[1][:, :width].view(torch.int32)):
                return None
            self.counts["qk_verified"] += 1
        return transport, execute, prefix, tail, cuts

    def _agree(self, q, k, v, result):
        try:
            plan = self._prepare(q, k, v, result)
        except (ImportError, AttributeError, OSError, RuntimeError, AssertionError, ValueError, TypeError) as exc:
            logger.warning_once("MAGI-2 FA4 query balance failed its local check (%s)", exc)
            plan = None
        self._events[-1][1].synchronize()
        speed = median(a.elapsed_time(b) for a, b in self._events)
        with torch.inference_mode(False):
            layout = (
                (0, 0, 0, 0)
                if plan is None
                else (plan[2], plan[3], int(plan[0].alloc is not None), int(plan[4] is not None))
            )
            own = torch.tensor(
                [len(q), *layout, speed],
                dtype=torch.float64,
                device=q.device,
            )
            gathered = [torch.empty_like(own) for _ in range(8)]
            dist.all_gather(gathered, own, group=self.group)
            records = torch.stack(gathered).tolist()
            self._link = _pair(records, dist.get_rank(self.group))
        self.counts["agreements"] += 1
        if self._link is not None:
            assert plan is not None
            transport, self._execute, self._prefix, self._tail, self._cuts = plan
            if self._cuts is not None:
                fastest = sorted(range(8), key=lambda i: records[i][-1])[:3]
                self._last = min(fastest, key=lambda i: records[i][-1] + records[(i + 1) % 8][-1])
            transport.connect()

    def _body(self, q, k, v, rank: int, epoch: int):
        """Measure the interior before issuing the paired suffix. Share only rank and timing metadata."""
        assert self._execute is not None and self._cuts is not None
        attend = self._execute
        shifted = scaled_attention(q, k, attend)
        if shifted is None:
            self.counts["qk_rejected"] += 1
        else:
            q, k, attend = shifted
            self.counts["qk_shifted"] += 1
        assert self._cpu_group is not None
        wave = self._cuts[0] // 4
        split = len(q) - 7 * wave
        y = torch.empty_like(q)
        z = torch.empty((q.size(1), len(q)), device=q.device, dtype=torch.float32)
        start, end = torch.Event(enable_timing=True), torch.Event(enable_timing=True)
        start.record()
        attend(q[:split], k, v, y[:split], z[:, :split])
        end.record()
        attend(q[split:], k, v, y[split:], z[:, split:])
        end.synchronize()
        with torch.inference_mode(False):
            record = torch.tensor(
                [rank, len(k), wave, self._tail, epoch, split, start.elapsed_time(end)],
                device="cpu",
                dtype=torch.float64,
            )
            reports = [torch.empty_like(record) for _ in range(8)]
            dist.all_gather(reports, record, group=self._cpu_group)
            link, count = _live_pair(torch.stack(reports).tolist(), rank)
        if count > self._tail:
            self.counts["extended"] += 1
        return (y, z), link, count

    def exchange(self, q, k, v, sinks, valid, scale):
        if (
            self._cuts is None
            or self._rows != valid
            or self._execute is None
            or self._link is None
            or not q.is_cuda
            or q.shape != ((valid + 7) // 8, 64, 128)
            or k.shape != v.shape
            or k.shape != (len(q), 8, 128)
            or any(t.dtype != torch.bfloat16 or t.device != q.device for t in (q, k, v))
            or sinks.numel() != 64
            or torch.is_grad_enabled()
            or current_omni_platform.is_graph_capturing()
        ):
            return None
        transport = CEQueryPair.current(self.group, q.device)
        if transport is None:
            return None
        local = sinks.chunk(8)[transport.rank]

        def correct(out, lse):
            return scale(out, lse, local, out)

        self.counts["assisted"] += 1
        self.counts["compact"] += 1
        return transport.run_compact(q, k, v, valid, self._last, self._cuts, self._execute, correct, self._body)

    def run(self, reference, q, k, v):
        if (
            not q.is_cuda
            or torch.is_grad_enabled()
            or current_omni_platform.is_graph_capturing()
            or q.shape[1:] != (8, 128)
            or q.size(0) < MIN_DENSE_ROWS
            or k.shape != v.shape
            or k.shape != (len(q), 1, 128)
            or any(not x.is_contiguous() or x.dtype != torch.bfloat16 for x in (q, k, v))
        ):
            self.counts["ineligible"] += 1
            return reference(q, k, v)
        transport = CEQueryPair.current(self.group, q.device)
        if self._rows != len(q) or (self._execute is not None and transport is None):
            self._rows = len(q)
            self._cuts = None
            self._cpu_group = None
            self._events.clear()
            self._execute = None
        if len(self._events) < 8:
            a, b = torch.Event(enable_timing=True), torch.Event(enable_timing=True)
            a.record()
            value = reference(q, k, v)
            b.record()
            self._events.append((a, b))
            self.counts["sampled"] += 1
            if len(self._events) == 8:
                self._agree(q, k, v, value)
            return value
        if self._execute is None or self._link is None or transport is None:
            self.counts["fallback"] += 1
            return reference(q, k, v)
        self.counts["assisted"] += 1
        return transport.run_pair(q, k, v, self._link, self._prefix, self._tail, self._execute)
