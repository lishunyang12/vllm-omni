"""Instrumentation for this four-rank paired serving experiment only."""
import json
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist

active = False
calls = 0
mode = None
verify = False
splits = ()
workspaces = {}

def get_workspace(layer, x):
    from flashinfer.fused_moe import MultiHeadLatentMoEEP
    assert len(splits) == 4 and splits[layer.ep_group.rank] == x.shape[0]
    if splits not in workspaces:
        workspaces[splits] = MultiHeadLatentMoEEP(
            layer.ep_group.group, tokens_per_rank=x.shape[0], heads=layer.num_heads,
            head_dim=layer.d_head, chunks=1, return_mode="direct",
        )
    return workspaces[splits]

@contextmanager
def request():
    global active, calls, mode, verify
    label, mode, verify_code = Path("/out/request-mode").read_text().split()
    assert mode in ("ep","nccl") and not active
    active, calls, verify = True, 0, verify_code == "verify"
    torch.cuda.synchronize()
    then = time.monotonic()
    try:
        yield
        assert calls > 0
    finally:
        for w in workspaces.values():
            w.close()
        workspaces.clear()
        torch.cuda.synchronize()
        print("EP_AB_RESULT " + json.dumps(dict(label=label, mode=mode, rank=dist.get_rank(),
              calls=calls, sampler_seconds=time.monotonic()-then)), flush=True)
        active = False
