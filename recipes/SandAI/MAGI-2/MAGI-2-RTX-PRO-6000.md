# MAGI-2 on NVIDIA RTX PRO 6000 Blackwell Server Edition

Start with FlashInfer NVFP4, Dense attention and eight resident layers.
Once you have a reference video, [enable Sol-Attn](#enable-sol-attn)
to compare latency, motion and audio timing with the same inputs.

## Start a server

On one host with eight matching GPUs, [prepare the checkpoint](README.md#prepare-the-checkpoint)
and [check the serving environment](MAGI-2-CUDA.md#start-serving).
Run this command in the [Docker shell](MAGI-2-CUDA.md#run-with-docker)
or your [source environment](MAGI-2-CUDA.md#install-from-source).

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=1800 \
  vllm serve /models/MAGI-2 --omni --model-class-name Magi2BasePipeline \
  --host 127.0.0.1 --port 8000 \
  --num-gpus 8 --tensor-parallel-size 1 --text-encoder-tp-size 8 \
  --ulysses-degree 8 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --diffusion-quantization-config '{"moe":"nvfp4_per_token"}' \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather \
  --dlo-resident-layers 8 --init-timeout 2400 --stage-init-timeout 1800
```

## Send a request

In a second terminal on this host, [check the server](MAGI-2-CUDA.md#check-the-server).
Run the [text example](MAGI-2-requests.md#text)
and [download the MP4](MAGI-2-requests.md#poll-and-download). Then
[check the streams and try media inputs](MAGI-2-CUDA.md#validate-before-tuning).

## Four-second requests on eight GPUs

With NVFP4 and eight resident layers, Sol-Attn shortened all three
[four-second MAGI-2-Dev runs](MAGI-2-CUDA.md#four-second-serving-measurements).
Peak sampled memory on the busiest GPU was 32.74 GiB with either backend.

| Request | Dense | Sol-Attn | Time saved per video |
| --- | ---: | ---: | ---: |
| Text | 128.97 s | 79.32 s | **49.65 s** |
| First frame | 145.56 s | 84.33 s | **61.23 s** |
| Mixed references | 229.60 s | 180.46 s | **49.14 s** |

### Enable Sol-Attn

Check for [Sol-Attn 0.5.0 and CuTe DSL](MAGI-2-CUDA.md#sol-serving-results)
before enabling sparse self-attention. Stop the Dense server, then start the
server below. Keep the same inputs and seed to compare motion, detail and
audio timing.

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=1800 \
  vllm serve /models/MAGI-2 --omni --model-class-name Magi2BasePipeline \
  --host 127.0.0.1 --port 8000 \
  --num-gpus 8 --tensor-parallel-size 1 --text-encoder-tp-size 8 \
  --ulysses-degree 8 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --diffusion-quantization-config '{"moe":"nvfp4_per_token"}' \
  --diffusion-attention-config.per_role.self.backend SOL_ATTN \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather \
  --dlo-resident-layers 8 --init-timeout 2400 --stage-init-timeout 1800
```

## Resident alternative

For workloads with enough [memory headroom](MAGI-2-CUDA.md#tune-memory-and-transfers),
this command keeps NVFP4 weights on the GPUs and disables CPU pinning.
Check peak memory during loading and your longest request before switching.

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm serve /models/MAGI-2 --omni --model-class-name Magi2BasePipeline \
  --host 127.0.0.1 --port 8000 \
  --num-gpus 8 --tensor-parallel-size 1 --text-encoder-tp-size 8 \
  --ulysses-degree 8 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --diffusion-quantization-config '{"moe":"nvfp4_per_token"}' \
  --stage-overrides '{"0":{"pin_cpu_memory":false}}' \
  --init-timeout 2400 --stage-init-timeout 1800
```

## Switch formats

For FP8 W8A8, replace only the quantization argument in the first Dense
command with `--diffusion-quantization-config '{"moe":"fp8_per_channel"}'`.
Keep DLO enabled.

For other eight-card options, see the [CUDA variants](MAGI-2-CUDA.md#switch-precision).
On two or four cards, choose the matching hardware profile before copying
the command. These profiles use native BF16 with all layers streamed.
The eight-card FlashInfer commands require Ulysses 8.
