# MAGI-2 on Ascend 910B (64 GB)

> Generate video with synchronized stereo audio on eight Ascend 910B NPUs in
> BF16 with unpinned host staging and bounded MoE chunks.

## Summary

- **Vendor** — SandAI
- **Model** — [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2) with `Magi2BasePipeline`
- **Tasks** — T2VA, I2VA, Ref2VA and experimental local editing
- **Mode** — Asynchronous `/v1/videos`
- **Hardware** — Eight Ascend 910B NPUs with 64 GB each on one host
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

Use this checkout in an Ascend environment with HCCL and FFmpeg.
Run the server from the repository root. Set `MODEL_PATH` to the
[assembled checkpoint](MAGI-2-B300.md#prepare-the-checkpoint) containing
`base/`, `turbo_vae/`, `text_encoder/`, `vae/` and `ear_vae/`.
Make the weights and any symlink targets visible to every worker.

## Start a server

| Component | Configuration |
| --- | --- |
| Runtime | vLLM 0.35.0, PyTorch 2.13.0, torch-npu 2.13.0.post1, Transformers 5.17.0 |
| Transformer | BF16, DiT TP1, Ulysses 8, ring degree 1 |
| Text and video | Text encoder TP8, Turbo decoder with eight-way tile parallelism |
| Weight placement | [Distributed layerwise offload](../../../docs/user_guide/diffusion/offloader/distributed_layerwise_offload.md), zero resident layers, no AllGather |

Limit MoE chunks to 16,384 rows with `magi2_moe_chunk_rows` to bound
temporary allocations. This launch keeps host staging buffers unpinned by
setting `pin_cpu_memory` to `false` and leaves `magi2_dlo_cache_gib` at 0
because a positive rank-local checkpoint cache requires pinned host memory.

```bash
MODEL_PATH=/models/MAGI-2
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200 \
vllm serve "$MODEL_PATH" --omni --model-class-name Magi2BasePipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 8 --ring-degree 1 \
  --text-encoder-tp-size 8 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather --dlo-resident-layers 0 \
  --custom-pipeline-args '{"magi2_moe_chunk_rows":16384}' \
  --stage-overrides '{"0":{"pin_cpu_memory":false}}' \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --init-timeout 7200 --stage-init-timeout 7200
```

The text encoder shards its language projections across all eight workers.
The command requests eight-way Turbo VAE patch parallelism (VPP8).
At 25 fps, a four-second request has only four temporal chunks. Use a
ten-second request with nine chunks to test all eight decoder workers.

### Optional RainFusion attention

Add the following option to the server command to enable RainFusion.
Omit it to keep the default path. RainFusion
requires eager BF16, pure Ulysses and [MindIE-SD with GQA and LSE](https://gitcode.com/Ascend/MindIE-SD/pull/1299).

```bash
--diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"precision":"bf16","sparsity":0.8}}}'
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
[three reference videos](../../../tests/e2e/accuracy/magi2/README.md), rerun
those ten-second cases with their original inputs and settings. The
four-second example above only checks that the service works.

## Known limitations

The 64 GB profile covers multiple 910B subtypes. The earlier offline D05
run used eight 910B2 devices on an Atlas 800T A2 with text encoder TP4
and VPP4. The TP8/VPP8 command, HTTP media requests and other 910B
subtypes still need hardware validation.

## Additional resources

- [Ascend installation](../../../docs/getting_started/installation/npu.md)
- [Video API](../../../docs/serving/videos_api.md)
- [MAGI-2 accuracy cases and reference videos](../../../tests/e2e/accuracy/magi2/README.md)
- [Supported models](../../../docs/models/supported_models.md) and [diffusion features](../../../docs/user_guide/diffusion_features.md)
