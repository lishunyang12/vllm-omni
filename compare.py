"""Two PR tips, full local forward, real checkpoint weights and paired seeded inputs."""
import json
import statistics as st
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from flashinfer.fused_moe import prepare_multi_head_latent_moe_weights, multi_head_latent_moe
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import Magi2MultiHeadMoEConfig
from vllm_omni.diffusion.models.magi2.layers.cuda import mh_moe as omni

if '--proxy' not in sys.argv:
    import os
    root = Path(os.environ['MAGI2_PREVIEW_CHECKPOINT'])
    idx=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
torch.manual_seed(10199)
torch.set_num_threads(4)
pro6000 = "--pro6000" in sys.argv
if pro6000:
    assert torch.cuda.get_device_capability() == (12, 0) and "RTX PRO 6000 Blackwell Server Edition" in torch.cuda.get_device_name(), torch.cuda.get_device_name()
proxy="--proxy" in sys.argv
h,d,inter,k=(4,512,2048,8) if proxy else (3,256,1280,6)
config=Magi2MultiHeadMoEConfig(hidden_size=h*d,num_heads=h,num_experts=256,top_k=k,
    expert_intermediate_size=inter,params_dtype=torch.bfloat16,route_scale=4.9)
with torch.device('cuda'):
    layer=omni.Magi2MultiHeadMoE(config,ep_group=Magi2ParallelGroup(None,1,0))
layer.requires_grad_(False).eval()

def proxy_reference_error(x, output):
    rows = torch.linspace(0, x.size(0) - 1, 4, device=x.device).long()
    selected = x[rows]
    scores, ids = layer._route(selected)
    assert tuple(ids.shape) == (h, len(rows), k)
    values = torch.zeros_like(selected, dtype=torch.float32)
    for token in range(len(rows)):
        for head in range(h):
            experts = head * 256 + ids[head, token].long()
            v = selected[token, head].float()
            g = torch.matmul(v, layer.W_gate[experts].float()).clamp(max=7)
            u = torch.matmul(v, layer.W_up[experts].float()).clamp(-7,7)
            z = (g * torch.sigmoid(1.702 * g) * (u + 1)).bfloat16()
            y = torch.bmm(z.float().unsqueeze(1), layer.W_down[experts].float()).squeeze(1)
            values[token, head] = (y * scores[head, token, :, None]).sum(0)
    return ((values-output[rows].float()).norm()/values.norm()).item()


@torch.inference_mode()
def run():
    for name,param in layer.named_parameters():
        if proxy:
            if name.startswith("router."):
                param.zero_()
            else:
                param.normal_(0,(inter if name=="W_down" else d)**-.5)
            continue
        key='block.layers.19.mlp.moe_mlp.'+name
        with safe_open(root/idx[key],framework='pt',device='cpu') as f:
            param.copy_(f.get_slice(key)[:h*256])
    unsupported = None
    try:
        w=prepare_multi_head_latent_moe_weights(layer.W_gate,layer.W_up,layer.W_down,layer.gate.view(h,256,d))
    except ValueError as exc:
        if not (pro6000 and proxy and "sm120" in str(exc) and "does not support D=512" in str(exc)):
            raise
        unsupported = str(exc)
        print("FLASHINFER_SHAPE_UNSUPPORTED", unsupported, flush=True)
        w = None
    bias=layer.router.expert_bias_ema.view(h,256)
    layer.prepare_bf16_weights()
    cache=torch.zeros(256*1024*1024,device="cuda",dtype=torch.uint8)
    result=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,backend=w.backend if w is not None else None,flashinfer_error=unsupported,weight_layer=None if proxy else 19,shape=[h,d,inter,256,k],
                source=dict(omni="ab463392524972837a256e170a29c08606454fca",flashinfer="d32020a583a51c5a2ff03a624e8a6dfd813f98a5"),
                modes="eager, 256 MiB flush before each call, seeded Gaussian x, BF16 experts (checkpoint for Preview, random for proxy)",rows=[])
    for t in ([1024,4096,58000,115600] if proxy else [256,1024,4096,14500,58000,115600]):
        assert omni._bf16_twopass_v3_supported(t,h,256,k)
        x=torch.randn((t,h,d),device='cuda',dtype=torch.bfloat16)
        funcs=[lambda:layer._local_forward(x),lambda:multi_head_latent_moe(x,w,bias,top_k=k,route_scale=4.9)]
        output=funcs[0]().view(t,h,d)
        assert torch.isfinite(output).all()
        if w is None:
            funcs = funcs[:1]
            err = proxy_reference_error(x,output)
            row = dict(T=t,omni_sampled_reference_rel_l2=err)
        else:
            fi,fi_idx,_=multi_head_latent_moe(x,w,bias,top_k=k,route_scale=4.9,return_routing=True)
            _,om_idx=layer._route(x)
            if om_idx.shape==(h,t,k):
                om_idx=om_idx.permute(1,0,2)
            assert om_idx.numel()==t*h*k
            sample=output[::max(1,t//4096)].float()
            other=fi[::max(1,t//4096)].float()
            err=(sample-other).norm().item()/max(sample.norm().item(),1e-12)
            assert torch.isfinite(fi).all()
            row=dict(T=t,rel_l2=err,exact_topk_fraction=(om_idx.reshape_as(fi_idx)==fi_idx).all(-1).float().mean().item())
            del fi
        assert err<.05,err
        del output
        for _ in range(5):
            for f in funcs: f()
        torch.cuda.synchronize()
        times=[[],[]]
        for i in range(16):
            for impl in (range(len(funcs)) if i%2==0 else reversed(range(len(funcs)))):
                cache.add_(1)
                a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                a.record()
                y=funcs[impl]()
                b.record()
                b.synchronize()
                times[impl].append(a.elapsed_time(b))
                del y
        row.update(omni_ms=st.median(times[0]),fi_ms=None,paired_speedup=None,samples_ms=times)
        if times[1]:
            row.update(fi_ms=st.median(times[1]),paired_speedup=st.median(a/b for a,b in zip(*times)))
        result['rows'].append(row)
        name = 'proxy.json' if pro6000 and proxy else 'compare.json'
        (Path('.')/name).write_text(json.dumps(result,indent=2))
        print('MEASURED', {k:v for k,v in row.items() if k!='samples_ms'},flush=True)

run()
