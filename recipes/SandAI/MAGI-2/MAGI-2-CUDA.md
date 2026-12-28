# MAGI-2 on CUDA

## Recommended setup

Choose your GPU to open a complete server command. All five configurations
use **eight matching GPUs on one host**, the original BF16 checkpoint and
one active request. Start with Dense attention. Only the routed experts
change precision.

| GPU | Expert format | Layers on each GPU during denoising | Peak GPU memory with Dense |
| --- | --- | --- | ---: |
| [H100 80 GB](MAGI-2-H100.md#start-a-server) | FlashInfer FP8 W8A8 | 8 resident, 32 streamed | 38.53 GiB |
| [H200](MAGI-2-H200.md#start-a-server) | FlashInfer FP8 W8A8 | 8 resident, 32 streamed | 38.52 GiB |
| [RTX PRO 6000 Blackwell Server Edition](MAGI-2-RTX-PRO-6000.md#start-a-server) | FlashInfer NVFP4 W4A4 | 8 resident, 32 streamed | 32.74 GiB |
| [B200](MAGI-2-B200.md#start-a-server) | FlashInfer BF16 | All 40 resident | 173.14 GiB |
| [B300](MAGI-2-B300.md#online-serving) | Native BF16 | All 40 resident | — |

Each peak is the largest device memory sample on any of the eight GPUs
during the [three four-second requests](#four-second-serving-measurements)
with MAGI-2-Dev. The table has no peak measurement for B300.
Loading can require more memory. Measure both startup and your longest
request before choosing a GPU capacity.

- **Disk** — Reserve about 955 GiB for the shared checkpoint.
- **Host RAM** — FlashInfer stages about 108 GiB of BF16 experts per worker
  (864 GiB across eight GPUs) before packing. Allow additional RAM for
  buffers and [distributed layerwise offload](#precision-and-memory) (DLO).
- **GPU memory** — The three offloaded profiles stream 32 layers from
  the host. B200 and B300 keep all 40 layers on the GPUs.

Keep `--enforce-eager` when using FlashInfer experts, including BF16.
The native BF16 configuration can omit the flag. The MAGI-2 transformer
still runs eagerly in that configuration. Keep `--fa-deterministic` off
when using FlashInfer.

For one service handling all three inputs, use Dense on H100, H200, B200
and B300. On RTX PRO 6000, [try Sol-Attn](#sol-serving-results) after the
first successful run. In the [four-second comparison](#four-second-serving-measurements),
it saved **at least 49 seconds per video** for every input type tested.
Check motion and audio timing before using sparse attention in production.

### Open the interactive recipe

Search [vLLM Recipes](https://recipes.vllm.ai/) for `sand-ai/MAGI-2`.
Select **Hardware**, then check **Variant** against the table above.
A compatible choice can carry over when switching GPUs. Set **Request Mode**
to **Text**. Use the generated server command and the **cURL** example.
If the recipe is not in the catalog yet, use the GPU links above or
[preview the selector locally](../../README.md#open-the-interactive-recipe).

## Start a server

1. [Prepare the checkpoint](README.md#prepare-the-checkpoint) on the host.
2. Choose [Docker](#run-with-docker) or a [source installation](#install-from-source).
3. [Check the runtime and launch the server](#start-serving). Use Bash,
   curl 7.76 or newer, jq and FFmpeg for the client examples.

### Run with Docker

Start with the [assembled checkpoint](README.md#prepare-the-checkpoint).

On a Linux host with eight matching NVIDIA GPUs and the NVIDIA Container
Toolkit, open a shell in the MAGI-2 image. Set `MODEL_DIR` to the assembled
checkpoint on the host. Keep the path inside the container unchanged.

```bash
MODEL_DIR=/models/MAGI-2
docker pull vllm/vllm-omni:magi-2
docker run --rm -it --gpus all --network host \
  --shm-size=64g --ulimit memlock=-1:-1 \
  --mount "type=bind,src=$MODEL_DIR,dst=/models/MAGI-2,readonly" \
  --entrypoint /bin/bash vllm/vllm-omni:magi-2
```

The model directory is read-only. If it contains symlinks to other
directories, mount those targets too. Host networking lets the per-GPU
commands listen on `127.0.0.1:8000` for clients on the same machine.
Continue with [Start serving](#start-serving) inside the container.

### Install from source

For a native environment, follow the source build instructions in the
[CUDA installation guide](../../../docs/getting_started/installation/gpu/cuda.inc.md).
Use a vLLM-Omni checkout that includes `Magi2BasePipeline` and its matching
vLLM version. Adjust the model path in the launch command if needed.

### Start serving

First, check that the serving environment includes the released pipeline.

```bash
python3 -c 'from vllm_omni.diffusion.models.magi2 import Magi2BasePipeline'
```

The recommended H100, H200, RTX PRO 6000 and B200 configurations use
FlashInfer with CuTe DSL. Check both entry points in the serving environment
before loading the weights. B300 uses native BF16 by default and can skip this check.

```bash
python3 -c 'from flashinfer.fused_moe.multi_head_latent_moe import multi_head_latent_moe, prepare_multi_head_latent_moe_weights'
```

In the same terminal, run the command for
[H100](MAGI-2-H100.md#start-a-server), [H200](MAGI-2-H200.md#start-a-server),
[RTX PRO 6000](MAGI-2-RTX-PRO-6000.md#start-a-server),
[B200](MAGI-2-B200.md#start-a-server) or [B300](MAGI-2-B300.md#online-serving).
Keep the server running while you send requests. Allow up to 40 minutes
for initialization.

### Check the server

In a second terminal on the same host, wait for HTTP 200.

```bash
curl --noproxy 127.0.0.1 -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/health
```

## Validate before tuning

1. [Submit a text prompt](MAGI-2-requests.md#text). The response contains a job ID.
2. [Poll and download](MAGI-2-requests.md#poll-and-download) using `t2va.job.json` in the same directory.
3. [Check both streams](MAGI-2-requests.md#check-the-output). Expect 102 frames at 1280×720, 25 fps and 44.1 kHz stereo audio. The [decoder frame grid](MAGI-2-B300.md#output-sizes-and-timing) makes the actual duration 4.08 seconds.

Try a [first frame](MAGI-2-requests.md#first-frame) or
[mixed references](MAGI-2-requests.md#mixed-refs) on the same server.
The [request table](MAGI-2-requests.md#request-modes) lists the files for each example.

## Tune for your workload

Choose attention for the requests your server handles most often.
Changing the input needs no restart. Changing attention, expert precision
or layer placement requires restarting the server.

### SOL serving results

| Eight GPUs | Text | First frame | Mixed references |
| --- | --- | --- | --- |
| H100 / H200 | Sol-Attn | Sol-Attn | Dense |
| RTX PRO 6000 | Sol-Attn | Sol-Attn | Sol-Attn |
| B200 | Sol-Attn | Sol-Attn | Dense |

Use the table to choose which backend to test first. Compare the outputs
at the same seed and check that the sparse result meets your quality requirements.
For example, on B200, Sol-Attn saved **6.60 s** on a text request.
For mixed references, Dense saved **25.28 s** over Sol-Attn. Choose one
backend for a shared service or deploy separate endpoints for each workload.

To enable Sol-Attn, check that the serving environment has Sol-Attn 0.5.0
and CuTe DSL. Append
`--diffusion-attention-config.per_role.self.backend SOL_ATTN` to the
[recommended command](#recommended-setup). Restart the server and look for
`MAGI-2 approximate DiT self-attention enabled (sol_attention)` in the logs.
Repeat the request with the same seed. Remove the flag and restart to restore
Dense. Sol-Attn and FlashInfer experts both require `--fa-deterministic` to be off.

## Four-second serving measurements

These results use **MAGI-2-Dev**. Each value is one server measurement
in seconds after warmup. Each pair shows **Dense → Sol-Attn** with the same
GPU model, software build, expert format, placement and input. Paired runs
could use different hosts.

| Eight GPUs | Text (s) | First frame (s) | Mixed references (s) |
| --- | ---: | ---: | ---: |
| H100 | 62.04 → **51.08** | 62.39 → **58.56** | **99.63** → 109.24 |
| H200 | 62.30 → **50.73** | 63.06 → **58.23** | **99.42** → 107.22 |
| RTX PRO 6000 | 128.97 → **79.32** | 145.56 → **84.33** | 229.60 → **180.46** |
| B200 | 31.72 → **25.12** | 32.10 → **30.68** | **54.48** → 79.76 |

On RTX PRO 6000, the geometric mean across the three requests fell from
162.74 s to 106.47 s, a **34.6% reduction**. On H100 and H200, Sol-Attn
saved about 11 seconds per text request, while Dense was faster for mixed
references.

The measurement environment used vLLM 0.35.0 and PyTorch 2.14.0+cu132. Each
server used DiT TP1, text encoder TP8 and Ulysses 8, and requested tiled
VAE decoding with patch parallel size 8. After a one-step warmup, it processed
one request per input type at 1280×720, 25 fps, 16 steps and seed 42.

Server time (`inference_time_s`) includes MP4 encoding and saving. It excludes
startup, warmup and client transfers. Device memory was sampled every 200 ms.
Close timing differences can fall within run-to-run variation.

To compare on your own checkpoint, use the same [text](MAGI-2-requests.md#text),
[first-frame](MAGI-2-requests.md#first-frame) and [mixed](MAGI-2-requests.md#mixed-refs)
inputs. Repeat each request and compare median server times.
[Bench](MAGI-2-requests.md#benchmark-the-selected-mode) reports client latency
including polling and download. It uses a different warmup and media encoding.

## Tune memory and transfers

- **H100** — Keep FP8 with eight layers resident. A fully resident FP8 transformer needs about 89 GiB per GPU, more than the 80 GB device can hold.
- **H200 and RTX PRO 6000** — Offload leaves room for longer clips and reference inputs. If your largest request fits, compare [resident FP8 on H200](MAGI-2-H200.md#resident-alternative) or [resident NVFP4 on RTX PRO 6000](MAGI-2-RTX-PRO-6000.md#resident-alternative) on the same host.
- **B200 and B300** — Start with resident BF16. For more memory headroom, compare [expert formats](#switch-precision) using the longest intended input.

In the three recommended offload configurations, eight layers stay resident
during denoising. The other 32 layers stream from host memory. If device
memory is tight during denoising, reduce `--dlo-resident-layers` and check
both host RAM and full request latency. Keep weight AllGather disabled
because each worker owns different experts.

## Switch precision

The [B200 command](MAGI-2-B200.md) selects FlashInfer BF16 with
`--moe-backend flashinfer_cutedsl`. For online quantization, replace
that flag and its value with one option below. The vLLM online MoE spec selects
FlashInfer automatically. Leave both options unset for native BF16.

| Routed experts | Serve option |
| --- | --- |
| FP8 W8A8 | `--diffusion-quantization-config '{"moe":"fp8_per_channel"}'` |
| MXFP8 W8A8 | `--diffusion-quantization-config '{"moe":"mxfp8"}'` |
| NVFP4 W4A4 | `--diffusion-quantization-config '{"moe":"nvfp4_per_token"}'` |

Restart the server to switch formats. There is no automatic downgrade.

On Hopper, use FP8 for eight-bit inference. MXFP8 applies scales in
software. NVFP4 requires Blackwell. On B200 and B300, benchmark FP8 against BF16. On RTX PRO 6000,
compare NVFP4 with FP8. Check
quality and latency at your target clip length.

## Optional DiT self-attention

The [serving measurements](#four-second-serving-measurements) cover Dense
and Sol-Attn. SageAttention is another option for evaluating lower-precision
dense attention. Use the default Dense output as your quality reference.

Append **one** of the flags below and restart the server. Keep the MoE
precision, GPU count and offload settings fixed during the comparison.

| Serve option | CUDA dependency | Computation |
| --- | --- | --- |
| `--diffusion-attention-config.per_role.self.backend SAGE_ATTN` | SageAttention 2.2 with the QK INT8 / PV FP8 CUDA kernel built for the GPU | Dense attention with quantized Q, K and V |
| `--diffusion-attention-config.per_role.self.backend SOL_ATTN` | Sol-Attn 0.5.0 and CuTe DSL | Sparse BF16 video attention with the diagonal threshold set to 1.0 |

These settings apply to MAGI-2 self-attention. Use pure Ulysses.
Disable deterministic mode and the local video window. For SageAttention,
build the SM90 extension on Hopper or the SM89 kernel family for the
target Blackwell architecture.
Both paths remove padding and apply the learned sink. Sol-Attn keeps the
blocks containing audio, text and reference tokens dense.

Warm up each backend, then run the same [16-step text
request](MAGI-2-requests.md#text) with seed 42. Compare server time
across repeated requests. Review fine detail, motion and audio alignment
alongside the dense result. Keep the default unless the full request
gets faster and the output meets your quality requirements.

## Precision and memory

For capacity planning with eight workers, TP1 and Ulysses 8, each worker
owns two expert heads. The BF16 DiT uses about 108 GiB of routed weights
and 34.81 GiB of other parameters per worker. The estimates below change
only the routed weights and omit alignment, workspaces, encoder, codecs,
activations and temporary copies during loading.

| Expert format | Estimated DiT GiB per worker | Candidate devices in this guide |
| --- | ---: | --- |
| BF16 | 142.81 | B200, B300 with sufficient headroom |
| E4M3 W8A8 | ~89 | H200, B200, B300, RTX PRO 6000 with sufficient headroom |
| MXFP8 W8A8 | ~91 | H200, B200, B300, RTX PRO 6000 with sufficient headroom |
| NVFP4 W4A4 | ~65 | B200, B300, RTX PRO 6000 |

Use the original BF16 checkpoint. The loader stages local expert banks on
the CPU (about 108 GiB per worker, 864 GiB total before other allocations),
copies one layer at a time to the GPU and releases each source bank after
packing. With DLO the packed tensors return to pinned host memory.
Budget additional RAM for pinned staging. Allow headroom for the current BF16 layer and packing workspaces.
Measure both loading and generation peaks.

## Supported configurations

The following restrictions apply to the FlashInfer backend.

Both 8-bit profiles support SM90/100/103/120. NVFP4 requires
SM100/103/120. Only routed experts use the new kernels. Exchange,
shared experts and modality-specific experts stay on the native path.

Use eager execution, TP1, Ulysses 8 and immutable weights.
Disable deterministic mode, HSDP, checkpoint mmap caching, LoRA, weight updates,
broadcast loading, host weight sharing and sleep mode. Restart workers
to switch formats. Use the MoE-only specs above. The separate
[online MXFP8 implementation](MAGI-2-XPU.md) targets Intel XPU.

Validate FlashInfer on your target host and checkpoint. Compare motion,
fine detail and audio against native BF16 at a fixed seed. Routing ties
can change even in BF16, and lower precision can affect the output.
