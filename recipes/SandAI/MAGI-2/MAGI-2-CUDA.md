# MAGI-2 on CUDA

## Recommended setup

Use GPUs of the same model on one machine. For [one, two or four GPUs](#one-two-or-four-gpus),
check the FlashInfer requirements first. For eight GPUs, choose a launch
command below. The server handles one request at a time.

| GPU | Expert format | Layers kept on each GPU | Peak GPU memory with Dense |
| --- | --- | --- | ---: |
| [H100 80 GB](MAGI-2-H100.md#start-a-server) | FlashInfer FP8 W8A8 | 8 of 40 | 38.53 GiB |
| [H200](MAGI-2-H200.md#start-a-server) | FlashInfer FP8 W8A8 | 8 of 40 | 38.52 GiB |
| [RTX PRO 6000 Blackwell Server Edition](MAGI-2-RTX-PRO-6000.md#start-a-server) | FlashInfer NVFP4 W4A4 | 8 of 40 | 32.74 GiB |
| [B200](MAGI-2-B200.md#start-a-server) | FlashInfer BF16 | 40 of 40 | 173.14 GiB |
| [B300](MAGI-2-B300.md#online-serving) | Native BF16 | 40 of 40 | 183.78 GiB |

With 8 layers on each GPU, the server loads the other 32 from host memory
during each denoising step. The table reports the highest memory reading
on any GPU during the [three requests](#four-second-serving-measurements).
We sampled once per second on B300 and every 200 ms on the other cards.
Startup can use more memory.

### Open the interactive recipe

Select `sand-ai/MAGI-2` in [vLLM Recipes](https://recipes.vllm.ai/) or
[open the local preview](../../README.md#open-the-interactive-recipe).
Choose a model under **Hardware**, then select **GPU count**. Keep the
recommended **Variant** and choose **Text**. Changing the count updates
the parallel sizes and the number of layers kept on each GPU.

### One, two or four GPUs

These profiles require a build that runs multiple pairs of MoE heads per
GPU with FlashInfer. If your build requires Ulysses 8, use the eight-GPU
commands above. Reducing the GPU count increases host memory pressure.
The full BF16 checkpoint still has to be loaded before packing.

| GPU | Expert format | 1 GPU | 2 GPUs | 4 GPUs |
| --- | --- | ---: | ---: | ---: |
| H100 80 GB | FP8 | 0 | 3 | 8 |
| H200 | FP8 | 4 | 10 | 24 |
| B200 | NVFP4 | 8 | 20 | 40 |
| B300 | NVFP4 | 16 | 40 | 40 |
| RTX PRO 6000 Blackwell Server Edition | NVFP4 | 3 | 8 | 20 |

The numbers are resident layers per GPU for a four-second 720p text
request. At 40, omit all three layer-offload flags. At 0, keep offload
enabled and set `--dlo-resident-layers 0`. For longer clips, reduce the
resident count if you run out of memory.

For example, on four H200 GPUs, [prepare the checkpoint](README.md#prepare-the-checkpoint)
and install Sol-Attn 0.5.0 and CuTe DSL. Then run the following command.

```console
VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=3600 PYTORCH_ALLOC_CONF=pinned_use_cuda_host_register:True,pinned_num_register_threads:4 \
  vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 \
  --num-gpus 4 --tensor-parallel-size 1 --text-encoder-tp-size 4 \
  --ulysses-degree 4 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 4 --vae-parallel-mode tile --vae-use-tiling \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --diffusion-quantization-config '{"moe":"fp8_per_channel"}' \
  --diffusion-attention-config.per_role.self.backend SOL_ATTN \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather --dlo-resident-layers 24 \
  --init-timeout 3200 --stage-init-timeout 2800
```

For other counts, set `--num-gpus`, `--ulysses-degree`, `--text-encoder-tp-size`
and `--vae-patch-parallel-size` to the GPU count. Keep tensor parallelism
at 1. For NVFP4, replace `fp8_per_channel` with `nvfp4_per_token`.

## Start a server

FlashInfer requires CuTe DSL and `--enforce-eager`. Before downloading
the weights, run this check in the server environment, including inside
the container if you use Docker. Skip it for native BF16.

```console
python -c "from inspect import signature; from flashinfer.fused_moe.multi_head_latent_moe import prepare_multi_head_latent_moe_weights as prepare; print('quantization' in signature(prepare).parameters)"
```

Expect `True`, even for FlashInfer BF16. If the import fails or the result
is `False`, [install FlashInfer from source](https://docs.flashinfer.ai/installation.html#install-from-source)
and repeat the check.

[Prepare the checkpoint](README.md#prepare-the-checkpoint) on the host.
Reserve 955 GiB for the downloads. FlashInfer stages about 108 GiB of BF16
experts per worker in host RAM before packing (864 GiB across eight workers).
Allow additional memory for buffers and layer offload.

### Run with Docker

This command opens a shell in the container. If you downloaded the model
elsewhere, change only the path after `src=`. The container still sees
`/models/MAGI-2`. You need Linux and NVIDIA Container Toolkit.

```console
docker run --rm -it --gpus all --network host \
  --shm-size=64g --ulimit memlock=-1:-1 \
  --mount "type=bind,src=/models/MAGI-2,dst=/models/MAGI-2,readonly" \
  --entrypoint /bin/bash vllm/vllm-omni:magi-2
```

### Install from source

Follow the [CUDA installation guide](../../../docs/getting_started/installation/gpu/cuda.inc.md)
using a checkout with `Magi2VideoPipeline` and the matching vLLM version.

### Start serving

Run the command for your GPU in the [setup table](#recommended-setup).
B300 uses native BF16. Its transformer runs eagerly
even if you omit the flag.

### Check the server

In a second terminal on the same host, wait for HTTP 200.

```console
curl --noproxy 127.0.0.1 -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/health
```

## Generate your first video

[Submit a text prompt](MAGI-2-requests.md#text), then use the job ID in
`t2va.job.json` to [download the video](MAGI-2-requests.md#poll-and-download).
[Check both streams](MAGI-2-requests.md#check-the-output) before trying
a [first frame](MAGI-2-requests.md#first-frame) or [mixed references](MAGI-2-requests.md#mixed-refs).

## Four-second serving measurements

On eight B300 GPUs, the server took **34.34 seconds** to turn a text prompt
into a four-second video. Adding an image, a video and an audio clip as
references brought that to **57.11 seconds**.

Each pair in the table shows **Dense → Sol-Attn** in seconds.
We tested only Dense on B300.

| Eight GPUs | Text (s) | First frame (s) | Mixed references (s) |
| --- | ---: | ---: | ---: |
| H100 | 62.04 → **51.08** | 62.39 → **58.56** | **99.63** → 109.24 |
| H200 | 62.30 → **50.73** | 63.06 → **58.23** | **99.42** → 107.22 |
| RTX PRO 6000 | 128.97 → **79.32** | 145.56 → **84.33** | 229.60 → **180.46** |
| B200 | 31.72 → **25.12** | 32.10 → **30.68** | **54.48** → 79.76 |
| B300 (Dense only) | 34.34 | 35.08 | 57.11 |

We ran each example once after a one-step warmup on eight GPUs using
**MAGI-2-Dev**. Each request used 1280×720, 25 fps, 16 steps and seed 42.
The times include generating and saving the MP4. They exclude server
startup, warmup and download time.

We used vLLM 0.35.0 and PyTorch 2.14.0+cu132. For each GPU model, both
attention backends used the same launch settings. The runs could be on
different machines.

### SOL serving results

On RTX PRO 6000, Sol-Attn saved 49–61 seconds per video across all three
inputs. On H100, H200 and B200 it reduced text latency, but mixed references
finished faster with Dense. For example, B200 took 54.48 s with Dense and
79.76 s with Sol-Attn for the mixed request.

To reproduce the sparse runs, install Sol-Attn 0.5.0 and CuTe DSL.
Append `--diffusion-attention-config.per_role.self.backend SOL_ATTN` to
the launch command. Keep `--fa-deterministic` off. Look for
`MAGI-2 approximate DiT self-attention enabled (sol_attention)` in the log.
