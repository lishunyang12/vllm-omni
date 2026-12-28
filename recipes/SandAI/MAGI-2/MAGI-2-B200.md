# MAGI-2 on NVIDIA B200

Start with resident FlashInfer BF16 and Dense attention. If you need
more room for long clips, [compare FP8 or NVFP4 experts](MAGI-2-CUDA.md#switch-precision)
using the same input and seed.

## Start a server

Use the [MAGI-2 Docker image](MAGI-2-CUDA.md#run-with-docker) or
[install from source](MAGI-2-CUDA.md#install-from-source). Run on
eight matching GPUs. Use the path visible to the serving process.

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

With FlashInfer BF16, the [four-second examples](MAGI-2-CUDA.md#four-second-serving-measurements)
peaked at 173.14 GiB per GPU with Dense. For a text service, Sol-Attn
reduced latency from **31.72 s to 25.12 s**. For mixed references, use
Dense (54.48 s versus 79.76 s). Check available memory before increasing
clip length.

To try [Sol-Attn 0.5.0 with CuTe DSL](MAGI-2-CUDA.md#sol-serving-results),
append `--diffusion-attention-config.per_role.self.backend SOL_ATTN` to
the first command and restart the server. Compare with Dense at the same seed.
