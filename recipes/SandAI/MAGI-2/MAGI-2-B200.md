# MAGI-2 on NVIDIA B200

Start with resident FlashInfer BF16 and Dense attention. If you need
more room for long clips, [compare FP8 or NVFP4 experts](MAGI-2-CUDA.md#switch-precision)
using the same input and seed.

## Start a server

On one host with eight matching GPUs, [prepare the checkpoint](README.md#prepare-the-checkpoint)
and [check the serving environment](MAGI-2-CUDA.md#start-serving).
Run this command in the [Docker shell](MAGI-2-CUDA.md#run-with-docker)
or your [source environment](MAGI-2-CUDA.md#install-from-source).

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm serve /models/MAGI-2 --omni --model-class-name Magi2BasePipeline \
  --host 127.0.0.1 --port 8000 \
  --num-gpus 8 --tensor-parallel-size 1 --text-encoder-tp-size 8 \
  --ulysses-degree 8 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --moe-backend flashinfer_cutedsl --init-timeout 2400 --stage-init-timeout 1800
```

## Send a request

In a second terminal on this host, [check the server](MAGI-2-CUDA.md#check-the-server).
Run the [text example](MAGI-2-requests.md#text)
and [download the MP4](MAGI-2-requests.md#poll-and-download). Then
[check the streams and try media inputs](MAGI-2-CUDA.md#validate-before-tuning).

## Choose attention for your workload

With FlashInfer BF16, the [four-second MAGI-2-Dev runs](MAGI-2-CUDA.md#four-second-serving-measurements)
peaked at 173.14 GiB per GPU with Dense. For a text service, Sol-Attn
reduced latency from **31.72 s to 25.12 s**. For mixed references, use
Dense (54.48 s versus 79.76 s). Check available memory before increasing
clip length.

[Enable Sol-Attn and verify the backend](MAGI-2-CUDA.md#sol-serving-results)
before repeating the same request. Keep the Dense output for comparison.
