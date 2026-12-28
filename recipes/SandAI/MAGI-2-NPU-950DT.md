# MAGI-2 on Ascend 950DT

> Generate video with synchronized stereo audio on eight Ascend 950DT devices
> in BF16 with a pinned rank-local checkpoint cache.

## Summary

- **Vendor** — SandAI
- **Model** — [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2) with `Magi2BasePipeline`
- **Tasks** — T2VA, I2VA, Ref2VA and experimental local editing
- **Mode** — Asynchronous `/v1/videos`
- **Hardware** — Eight Ascend 950DT devices on one host
- **Maintainer** — Community

## Supported model contract

| Request mode | What the model receives |
| --- | --- |
| T2VA | Text or a structured caption |
| I2VA | A locked first frame, optionally with references |
| Ref2VA | Ordered images, videos and audio, separately or grouped |
| Local edit (experimental) | Source video or audio and one or both noise masks |

Use one nonempty prompt with every mode. The HTTP examples request
4 seconds at 1280×720, 25 fps, 16 steps and seed 42. The result has 102
frames (4.08 seconds) and stereo 44.1 kHz audio. See the [input limits
and output sizes](MAGI-2-B300.md#supported-model-contract).

## Prerequisites

Use a compatible Ascend 950DT environment with HCCL, vLLM 0.35.0,
a matching `torch_npu` build and FFmpeg. Mount this checkout at `/work`.
Make the [assembled checkpoint](MAGI-2-B300.md#prepare-the-checkpoint)
and all symlink targets visible at `/models/MAGI-2`.

Keep CANN, PyTorch and `torch_npu` from the same compatible image. A
reference 950DT environment used CANN `9.3.0.P253`, PyTorch `2.13.0+cpu`
and `torch_npu` `2.13.0.post1` on Python 3.12.13.

### Optional MindIE-SD operators

For the TP1/HP8 configuration below, MAGI-2 selects BF16 MHMoE at
startup if every head-parallel rank supports the two-stage MindIE-SD API
and the D512 operator. Otherwise all ranks use native MoE. Check the
`MAGI-2 MoE backend` log entry to see which path was selected.

Use a build compatible with [MindIE-SD #1235](https://gitcode.com/Ascend/MindIE-SD/pull/1235/discuss)
at `afd096a`, including the PyTorch plugin, `prepare_mhmoe_weights`,
`fused_mhmoe`, `mindie_moe_gating_top_k` and `local_moe_ffn_bf16_d512`.
If needed, mount the host's HCCL topology file read-only. In the server
shell, expose the custom operators before initializing the NPUs.

```bash
sd_ops=$(python -c 'from importlib.util import find_spec
from pathlib import Path
print(Path(find_spec("mindiesd").origin).parent / "ops/vendors/aie_ascendc")')
export ASCEND_CUSTOM_OPP_PATH="$sd_ops${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$sd_ops/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Eagle V2 QKV fusion requires FP32 gamma support. Without that extension,
the optimized NPU path uses separate RMSNorm and RoPE operations.

## Expert precision

The [general Ascend MoE backend](../../vllm_omni/platforms/npu/layers/moe/online_moe.py)
supports W8A8 MXFP8 on A5 hardware. MAGI-2 uses a separate
[multi-head expert path](../../vllm_omni/diffusion/models/magi2/layers/npu/mh_moe.py).
Keep this launch in BF16. The [model checks](../../vllm_omni/diffusion/models/magi2/base_weights.py)
route the `moe` MXFP8 option to CUDA FlashInfer and the `transformer`
MXFP8 option to Intel XPU. Neither enables MXFP8 experts on Ascend.

The `mix` setting in [RainFusion](#optional-rainfusion-attention) applies
to attention. It leaves the expert weights in BF16.

## Start a server

Use DiT TP1, Ulysses 8 and eight-way expert head parallelism. Each worker
streams its own experts through
[distributed layerwise offload](../../docs/user_guide/diffusion/offloader/distributed_layerwise_offload.md)
with zero resident layers. Keep AllGather disabled because workers hold
different experts. Each worker needs 16 GiB of pinned host memory for
its checkpoint cache (`magi2_dlo_cache_gib`). Allow 128 GiB across all
eight workers for the cache alone. Keep `pin_cpu_memory` enabled.

MAGI-2 enables mHC fusion by default on supported Ascend 950 inputs.
Fusion can change the generated output. For a native mHC comparison,
set `MAGI2_BASE_MHC_FUSION=0` before starting the server. The previous
`MAGI2_BASE_FUSED_KERNELS` switch no longer controls the MAGI-2 NPU path.

Select the eight allocated devices. Long requests can exceed the default
600-second timeouts. This example allows 7,200 seconds for execution,
background output and synchronous video requests.

```bash
cd /work
MODEL_PATH=/models/MAGI-2
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
VLLM_TARGET_DEVICE=npu \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200 \
VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200 \
VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT=7200 \
vllm serve "$MODEL_PATH" --omni --model-class-name Magi2BasePipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 8 --ring-degree 1 \
  --text-encoder-tp-size 8 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather --dlo-resident-layers 0 \
  --custom-pipeline-args '{"magi2_dlo_cache_gib":16}' \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --init-timeout 7200 --stage-init-timeout 7200
```

The text encoder shards its language projections across all eight workers.
The command requests eight-way Turbo VAE patch parallelism (VPP8).
At 25 fps, a four-second request has only four temporal chunks. Use a
ten-second request with nine chunks to test all eight decoder workers.
Audio decoding stays on rank 0.

Native MoE and MHMoE default to 250,000 rows per chunk after head exchange.
To change this limit, add `"magi2_moe_chunk_rows":125000` to the existing
`--custom-pipeline-args` JSON object. Use a positive integer for the limit
or `0` to disable chunking.

### Optional RainFusion attention

Add the following option to the server command to enable RainFusion.
Omit it to keep the default path. RainFusion
requires eager BF16, pure Ulysses and [MindIE-SD with GQA and LSE](https://gitcode.com/Ascend/MindIE-SD/pull/1299).

```bash
--diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"precision":"mix","sparsity":0.8}}}'
```

| `block_sparse` parameter | Values |
| --- | --- |
| `precision` | A2/A3 use `bf16`. Ascend 950 uses `mix` with [mode 6 support](https://gitcode.com/Ascend/MindIE-SD/pull/1295). |
| `sparse_type` | BF16 defaults to `rf_v2` and also accepts `rf_v3`. Mixed precision requires `rf_v3`. |
| `sparsity` | Video block drop rate in [0, 1). Default 0.8. Use 0 for full attention. |
| `image_sparsity` | Default 0 keeps references dense. A positive rate enables sparse images and clips when video sparsity is positive. Clips use the video rate. |

Leave `start_step` and `end_step` at zero. MAGI-2 applies the same
RainFusion settings to every step in this revision.

## HTTP API examples

Try a text prompt first. Run this command in Bash with curl 7.76+ and jq.
It prints the job ID and saves the JSON response to `t2va.job.json`.
Use FFmpeg to check the downloaded video.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Wind moves the branches in a blue forest. Leaves rustle and a bird calls.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -o t2va.job.json &&
jq -er '.id' t2va.job.json
```

Browse the [shared examples](MAGI-2-requests.md).
[Prepare the files](MAGI-2-requests.md#prepare-example-files) before submitting a media request.

[Text](MAGI-2-requests.md#text) · [First frame](MAGI-2-requests.md#first-frame) · [Image ref](MAGI-2-requests.md#image-ref) · [Audio ref](MAGI-2-requests.md#audio-ref) · [Video ref](MAGI-2-requests.md#video-ref) · [Mixed refs](MAGI-2-requests.md#mixed-refs) · [Edit](MAGI-2-requests.md#edit)

### Poll and download

The POST request returns before generation finishes. For other examples,
replace `t2va.job.json` with the job file saved by the command. You can
resume polling while the same server is running. Once the job completes,
the helper prints the server time and downloads `<job-id>.mp4`.

```bash
magi2_download() {
  local url=http://localhost:8000/v1/videos id job
  id=$(jq -er '.id' "$1") || return 1
  while true; do
    job=$(curl -sS --noproxy localhost --fail-with-body "$url/$id") || {
      printf '%s\n' "$job" >&2
      return 1
    }
    case $(jq -r '.status' <<< "$job") in
      queued|in_progress) sleep 5 ;;
      completed)
        jq '{id, inference_time_s, num_frames, fps}' <<< "$job"
        curl -fsS --noproxy localhost "$url/$id/content" -o "$id.mp4"
        return ;;
      *) printf '%s\n' "$job" >&2; return 1 ;;
    esac
  done
}
magi2_download t2va.job.json
```

### Check the output

Use the same job file you passed to `magi2_download`. For the
four-second examples, expect 102 frames at 25 fps (4.08 seconds),
1280×720 video and 44.1 kHz stereo audio.

```bash
id=$(jq -er '.id' t2va.job.json) &&
ffprobe -v error -count_frames \
  -show_entries stream=codec_name,width,height,r_frame_rate,nb_read_frames,sample_rate,channels \
  -of json "$id.mp4"
```

See [benchmark setup and commands](MAGI-2-requests.md#benchmark-the-selected-mode) for the **Bench** examples.

## Verification

Check the [stream metadata](#check-the-output). To compare against the
[three reference videos](../../tests/e2e/accuracy/magi2/README.md), rerun
those ten-second cases with their original inputs and settings. The
four-second example above only checks that the service works.

### Historical T2VA measurement

One run at source revision `ee39b4a` used eight 950DT devices, native
BF16 MoE, DiT TP1, Ulysses 8, HP8 and a 16 GiB DLO cache per worker.
It used **text TP1 and single-rank video decoding**. The prompt was
“A red fox walks through fresh snow while wind moves the pine branches.”
With seed 42 and 16 denoising steps, it produced 250 frames at 1280×720
and 25 fps with stereo audio.

| Metric | Single request |
| --- | ---: |
| Generation including conditioning and decoding | 816.13 s |
| Denoising within generation | ≈798 s |
| Postprocessing, MP4 encoding and writing | 46.82 s |
| Start of generation to completed MP4 | 862.94 s |
| Peak reserved memory reported by the framework | 73.46 GiB |
| Highest sampled HBM usage on one NPU | 79.82 GiB |

Timings exclude engine initialization. The denoising estimate uses
whole-second progress logs. Device samples can miss brief memory peaks.

## Known limitations

Earlier runs used eight 950DT devices with the default text encoder and
decoder settings. The TP8/VPP8 command and HTTP examples on this page
still need end-to-end validation on this hardware.

If the host cannot pin memory for the checkpoint cache, omit
`magi2_dlo_cache_gib`.

## Additional resources

- [Ascend installation](../../docs/getting_started/installation/npu.md)
- [Video API](../../docs/serving/videos_api.md)
- [MAGI-2 accuracy cases and reference videos](../../tests/e2e/accuracy/magi2/README.md)
- [Supported models](../../docs/models/supported_models.md) and [diffusion features](../../docs/user_guide/diffusion_features.md)
