# MAGI-2 on NVIDIA H100 80 GB

Use FlashInfer FP8 (E4M3) for the routed experts and Dense attention. The resident FP8 DiT alone
needs about 89 GiB per worker, so keep layer offload enabled.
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

FP8 with eight resident layers lets the model run on 80 GB GPUs. Keep
offload enabled. The [four-second MAGI-2-Dev runs](MAGI-2-CUDA.md#four-second-serving-measurements)
peaked at 38.53 GiB per GPU with Dense. For a service handling text and
first frames, Sol-Attn reduced text generation from **62.04 s to 51.08 s**.
Use Dense for mixed references (99.63 s versus 109.24 s with Sol-Attn).

[Enable Sol-Attn and verify the backend](MAGI-2-CUDA.md#sol-serving-results)
before repeating the same request. Keep the Dense output for comparison.
