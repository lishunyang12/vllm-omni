# MAGI-2 on NVIDIA H200

Start with FlashInfer FP8 (E4M3), Dense attention and layer offload for activation headroom.
If the full workload fits, try [resident FP8](#resident-alternative)
to avoid host transfers.
Hopper runs FP8 directly. MXFP8 adds software scaling overhead.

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
  --diffusion-quantization-config '{"moe":"fp8_per_channel"}' \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather \
  --dlo-resident-layers 8 --init-timeout 2400 --stage-init-timeout 1800
```

## Send a request

In a second terminal on this host, [check the server](MAGI-2-CUDA.md#check-the-server).
Run the [text example](MAGI-2-requests.md#text)
and [download the MP4](MAGI-2-requests.md#poll-and-download). Then
[check the streams and try media inputs](MAGI-2-CUDA.md#validate-before-tuning).

## Choose attention for your workload

Keep eight layers resident to leave room for references. The
[four-second MAGI-2-Dev runs](MAGI-2-CUDA.md#four-second-serving-measurements)
peaked at 38.52 GiB per GPU with Dense. Sol-Attn brought text generation
from **62.30 s to 50.73 s** and first-frame generation from 63.06 s to
58.23 s. Dense was faster for mixed references (99.42 s versus 107.22 s).

[Enable Sol-Attn and verify the backend](MAGI-2-CUDA.md#sol-serving-results)
before repeating the same request. Keep the Dense output for comparison.

## Resident alternative

Use this configuration when the full FP8 transformer fits alongside your
largest request. The [offloaded configuration](#start-a-server) leaves
more memory for activations. Compare both on the same host with the same
inputs before switching.

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm serve /models/MAGI-2 --omni --model-class-name Magi2BasePipeline \
  --host 127.0.0.1 --port 8000 \
  --num-gpus 8 --tensor-parallel-size 1 --text-encoder-tp-size 8 \
  --ulysses-degree 8 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --diffusion-quantization-config '{"moe":"fp8_per_channel"}' \
  --init-timeout 2400 --stage-init-timeout 1800
```
