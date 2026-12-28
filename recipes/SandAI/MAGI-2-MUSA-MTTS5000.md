# MAGI-2 on Moore Threads MUSA

> Generate video with synchronized stereo audio on eight MTT S5000 GPUs using
> the BF16 or W8A8-FP8 (Block-128) checkpoint.

## Summary

- **Vendor** — SandAI
- **Model** — [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2) with `Magi2BasePipeline`
- **Tasks** — T2VA validated; other request modes use the same pipeline and are not validated on MUSA
- **Mode** — Asynchronous `/v1/videos` and offline generation
- **Hardware** — Eight Moore Threads MTT S5000 GPUs on one host
- **Recommended server configuration** — Ulysses 8, DiT TP1, and distributed layerwise offload
- **Weights** — BF16 or W8A8-FP8 (Block-128)
- **Maintainer** — Community

The generation modes, request fields, input limits, and output contract match
[the MAGI-2 recipe](MAGI-2-B300.md#supported-model-contract).

## Prerequisites

- A MUSA environment with `torch-musa` and vLLM-Omni with MAGI-2 support.
- Triton for the default MUSA row, SwiGLU, and mHC kernels.
- Optional: MATE/FlashAttention-3 for attention, TileLang for packed QKV and
  token-major routing, and `deep_gemm`/`vllm_musa` for grouped BF16 routed
  experts. Without an optional provider the corresponding path uses the
  model's reference implementation.
- The W8A8-FP8 (Block-128) path additionally uses MATE grouped GEMM for
  attention projections and routed experts, plus SageAttention/Ulysses. Each
  provider falls back to the reference path when unavailable.
- All workers must see the assembled checkpoint
  ([prepare the checkpoint](MAGI-2-B300.md#prepare-the-checkpoint)).

## Start a server

The recommended topology is eight GPUs with Ulysses 8, DiT tensor parallelism
one, and distributed layerwise offload. Raise the DLO wave timeout so a
10-second generation does not hit the default wave limit.

```bash
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=21600
export VLLM_WORKER_MULTIPROC_METHOD=spawn
MODEL_PATH=/path/to/MAGI-2

vllm serve "$MODEL_PATH" --omni --model-class-name Magi2BasePipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 8 \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --stage-init-timeout 1200 --init-timeout 1800
```

BF16 is the default precision for this checkpoint. The MUSA implementation
selects its attention, row, SwiGLU, mHC, packed-QKV, token-major routing, and
grouped routed-expert kernels from the active platform and tensor dtype. No
MUSA-specific environment switch is required, and each optional kernel falls
back to its reference path when its provider is unavailable. Setting
`MAGI2_DETERMINISTIC=1` restores reference arithmetic.

## W8A8-FP8 (Block-128)

To use the W8A8-FP8 (Block-128) checkpoint, point `MODEL_PATH` at
that assembled checkpoint and add the transformer quantization config to the
same eight-GPU command:

```bash
--diffusion-quantization-config \
  '{"transformer":{"method":"fp8","is_checkpoint_fp8_serialized":true,"activation_scheme":"dynamic","weight_block_size":[128,128]}}'
```

W8A8-FP8 (Block-128) is selected by this quantization config; there is no
separate runtime switch. It requires DiT tensor parallelism one. On MUSA, attention
QKV/output projections and routed experts use MATE FP8 grouped GEMM when
available; dense MLP and other 2D MoE projections dequantize block-128 weights
through the reference path. SageAttention and Sage Ulysses are enabled for the
W8A8-FP8 (Block-128) path and fall back when unavailable. Set
`MAGI2_DETERMINISTIC=1` to force the reference arithmetic.

## Send a request

This is case D05 of the
[MAGI-2 accuracy demos](../../tests/e2e/accuracy/magi2/README.md): a structured
caption, 10 seconds at 1280×720 and 25 fps. Run it from the repository root.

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

[Poll and download](MAGI-2-requests.md#poll-and-download) the result. The
[shared examples](MAGI-2-requests.md) list the other request modes.

## Verification

The [ten-second BF16 run](https://github.com/Inferact/vllm-omni-sm2/pull/28)
used DLO with 72 GiB of pinned host cache per worker. It produced 250 frames
at 1280×720 with 44.1 kHz stereo audio. The server command above leaves that
cache off. The full ten-second run without the cache remains unverified.

Compare a MUSA BF16 run with the [B300 verification](MAGI-2-B300.md#verification)
under the same prompts and request settings. The serving example above uses
the eight-GPU topology and request contract described in the B300 recipe.

## Additional resources

- [MAGI-2 contract](MAGI-2-B300.md)
- [Video API](../../docs/serving/videos_api.md)
- [Supported models](../../docs/models/supported_models.md)
