# MAGI-2 on Intel XPU

> Generate video with synchronized stereo audio on eight Intel XPUs using
> online MXFP8 or BF16 with distributed layerwise offload (DLO).

## Summary

- **Vendor** — SandAI
- **Model** — [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2) with `Magi2BasePipeline`
- **Tasks** — Text to video with audio (T2VA). The other six request modes have not been validated on XPU.
- **Mode** — Asynchronous `/v1/videos`
- **Hardware** — Eight Intel® GPU D-series cards with 160 GB each on one host
- **Maintainer** — Community

## Prerequisites

- vLLM 0.35.0 with the XPU backend and FFmpeg.
- `vllm-xpu-kernels` with the fused gate/up MoE kernel for Xe3P, tested at
  `f1b5315e9`. The first request fails with an error when the kernel is missing.
- [DeepSymm](https://github.com/intel/DeepSymm) when `--ring-degree` is above 1.
  Tested with a build whose Ring code matches public commit `098adaf`.
- The [assembled checkpoint](MAGI-2-B300.md#prepare-the-checkpoint).

The launch command sets two environment variables for the tested oneCCL
build. `CCL_SYCL_CCL_BARRIER=1` prevents hangs in large collectives.
`VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200` raises the worker timeout from
600 seconds to two hours. This timeout also applies when offload is disabled.

## Start a server

Choose one of the two launches below. Both use the original BF16 checkpoint,
text encoder TP1 and one VAE decoder. Stop the server before switching.

### Online MXFP8 without DiT offload

MAGI-2 quantizes the routed expert weights at load time and their activations
at run time. All other weights stay in BF16. The first card runs the text encoder and VAE decoder.

```bash
MODEL_PATH=/models/MAGI-2
CCL_SYCL_CCL_BARRIER=1 VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200 \
vllm serve "$MODEL_PATH" --omni --model-class-name Magi2BasePipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 4 --ring-degree 2 \
  --text-encoder-tp-size 1 --vae-patch-parallel-size 1 \
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}' \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --init-timeout 3600 --stage-init-timeout 3500
```

Without DeepSymm, replace `--ulysses-degree 4 --ring-degree 2` with
`--ulysses-degree 8 --ulysses-a2a-backend auto`. The MXFP8 results below
use DeepSymm with Ring 2.

### BF16 with distributed layerwise offload

Use Ulysses 8 with no Ring or MXFP8. Each worker keeps 24 of 40 DiT
layers on its card and streams the other 16 from host memory. The pinned
checkpoint cache uses 48 GiB per worker (384 GiB across eight workers).
Reserve additional host memory for weights and staging buffers.

```bash
MODEL_PATH=/models/MAGI-2
CCL_SYCL_CCL_BARRIER=1 VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200 \
vllm serve "$MODEL_PATH" --omni --model-class-name Magi2BasePipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 8 --ulysses-a2a-backend auto \
  --text-encoder-tp-size 1 --vae-patch-parallel-size 1 \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather --dlo-resident-layers 24 \
  --custom-pipeline-args '{"magi2_dlo_cache_gib":48}' \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --init-timeout 3600 --stage-init-timeout 3500
```

## Send a request

The **Text** example requests four seconds. For either precision, reproduce
[D05](../../tests/e2e/accuracy/magi2/README.md) by running this command from
the repository root. It submits a ten-second structured caption to the
same asynchronous endpoint and saves the job ID in `t2va.job.json`.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  --form-string "prompt=$(cat tests/e2e/accuracy/magi2/inputs/sample_enhanced_t2v.json)" \
  -F 'seconds=10' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  --form-string 'extra_params={"resolution":"720p","aspect_ratio":"16:9"}' \
  -o t2va.job.json &&
jq -er '.id' t2va.job.json
```

Use the [polling helper](MAGI-2-requests.md#poll-and-download) to download
the MP4. For D05, expect 250 frames at 1280×720 and 25 fps with stereo AAC.
The shared four-second examples produce 102 frames.

## Verification

[PR #22](https://github.com/Inferact/vllm-omni-sm2/pull/22) reports the
following D05 results on eight Intel GPU D-series cards. Both runs used
the original BF16 checkpoint, 16 steps and seed 42.

| Routed experts | Layout | Peak on busiest card |
| --- | --- | ---: |
| Online MXFP8 | Ulysses 4 × Ring 2, no DiT offload | 139 GiB |
| BF16 | Ulysses 8, 24 resident layers and 16 streamed via DLO | 127 GiB |

Both runs produced H.264 video with 250 frames and stereo AAC. The two outputs had
30.4 dB average video PSNR and 0.99 audio correlation. They used different
parallel layouts and are not bit-identical.

## Known limitations

- Repeated MXFP8 requests with the same seed can produce different pixels.
- Online MXFP8 rejects DiT offload. HSDP is not tested on XPU.
- Keep `--vae-patch-parallel-size 1`. Tiled decode over eight cards failed in
  some requests on the tested oneCCL build.
