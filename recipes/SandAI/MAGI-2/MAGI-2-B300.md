# MAGI-2 on NVIDIA B300

Start with [eight B300 GPUs](#online-serving), native BF16 experts,
Dense attention and a resident transformer. Submit a [text request](#http-api-examples)
before adding image, video or audio references. Use the
[CUDA comparison](MAGI-2-CUDA.md#recommended-setup) for other NVIDIA GPUs.

## Summary

- **Vendor** — SandAI
- **Model** — [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2) with `Magi2BasePipeline`
- **Tasks** — T2VA, I2VA, Ref2VA and experimental local editing
- **Mode** — Asynchronous `/v1/videos` and offline generation
- **Hardware** — Eight NVIDIA B300 GPUs on one host
- **Recommended server configuration** — Ulysses 8, DiT TP1, text encoder TP8 and Turbo decoding
- **Maintainer** — Community

Use [offline generation](#offline-generation) to run on local prompts and files.
[MAGI-2 Preview](../MAGI-2-preview/README.md) uses a different pipeline.

## Supported model contract

![MAGI-2 architecture, parameter counts and weight sizes for a 10-second 720p example](./magi-2-architecture.svg)

### Tasks and inputs

| Source | Shape and limits |
| --- | --- |
| Prompt | One nonempty prompt. The Qwen3.5 encoder checks a 16,384-token prompt budget. |
| Image | One optional locked first frame and up to 50 ordinary reference images in the model. HTTP mixed uploads accept JPEG, PNG or WebP up to 30 MiB each. |
| Video | Up to 10 references, 2–30 s each and 60 s combined. HTTP mixed uploads accept MP4 or MOV up to 50 MiB each. |
| Audio | Up to 10 standalone tracks, 2–30 s each and 60 s combined. A track attached to a video follows that video. HTTP mixed uploads accept WAV or MP3 up to 15 MiB each. |
| Mixed upload | At most 12 files across all types in the repeated multipart field `input_references`. Use the smaller of the HTTP and model limits. |
| Output | One 720p or 540p video at 25 or 12.5 fps with 44.1 kHz stereo audio. |
| Duration | The pipeline accepts positive durations through 30 s by default. Use integer seconds in HTTP requests. The default is 10 s. |

The distilled sampler defaults to 16 steps without classifier-free guidance,
with shifts of 7 for video and 3 for audio.

### Output sizes and timing

The default is **720p, 16:9, 25 fps**. Choose the resolution and frame rate
independently for each request. The table lists the exact pixel dimensions
(width × height) from the [pipeline configuration](../../../vllm_omni/diffusion/models/magi2/configuration_magi2_base.py).

| Aspect ratio | 720p | 540p |
| --- | --- | --- |
| `16:9` | 1280×720 | 896×512 |
| `9:16` | 720×1280 | 512×896 |
| `4:3` | 1120×832 | 832×624 |
| `3:4` | 832×1120 | 624×832 |
| `1:1` | 960×960 | 720×720 |
| `21:9` | 1472×640 | 1120×480 |

The video VAE decodes `1 + 4k` frames. At **25 fps**, the pipeline appends
one copy of the last decoded frame. At **12.5 fps**, it saves the decoded
frames directly. It chooses the smallest nonnegative `k` that covers the
requested duration.

| Requested seconds | Frames at 25 fps | Frames at 12.5 fps |
| --- | --- | --- |
| 3 | 78 | 41 |
| 4 | 102 | 53 |
| 5 | 126 | 65 |
| 10 | 250 | 125 |
| 15 | 378 | 189 |
| 30 | 750 | 377 |

For a saved frame count `F`, the video lasts `F / fps` seconds. The raw
waveform has `1024 * ceil((F / fps) * 44100 / 1024)` samples per channel.
A 10-second example has 441,344 samples per channel. Container padding
can change the decoded audio sample count. The reference video VAE still
samples its inputs at 12.5 fps for either output rate.

### Request fields

Use `--extra-body` with the shared offline example, `extra_args` with
`OmniDiffusionSamplingParams` or multipart `extra_params` with the API.

| Field | Meaning |
| --- | --- |
| `seconds` or `duration` | Clip length in seconds. The API also accepts `seconds` as a form field. |
| `resolution` | `720p` (default) or `540p`. Use with `aspect_ratio` or supply the matching dimensions directly. |
| `aspect_ratio` | One of the six ratios in the table above. Defaults to `16:9`. |
| `fps` | `25` (default) or `12.5`. Use `--fps` offline, `OmniDiffusionSamplingParams(fps=...)` in Python, or the `fps` form field over HTTP. |
| `first_frame` | Image index for the locked first frame. Set `false` to disable the single-image default. |
| `reference_groups` | Ordered media slots corresponding to `ref_1`, `ref_2` and subsequent references. |
| `edit_region`, `edit_feather_px` | Optional region and inner edge blend for [masked edits](MAGI-2-requests.md#local-editing-requirements). Send sources and masks as multipart files. |
| `deterministic` | If supplied, this value must match the [worker mode](#arithmetic-and-component-residency). |

## Prerequisites

For serving, use the [MAGI-2 Docker image](MAGI-2-CUDA.md#run-with-docker)
or [install from source](MAGI-2-CUDA.md#install-from-source).
Install FFmpeg for reference media and output inspection. The HTTP examples
use Bash, curl 7.76 or newer and jq.

### Prepare the checkpoint

Use the Hugging Face CLI (`hf`) to download the official [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2)
checkpoint and the three companion models below. The pipeline expects
one local directory visible to every worker. Reserve about 955 GiB of
storage and use a clean directory for each checkpoint.

```bash
hf download sand-ai/MAGI-2 --local-dir /models/MAGI-2
hf download Qwen/Qwen3.5-27B --local-dir /models/MAGI-2/text_encoder
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir /models/MAGI-2/vae
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir /models/MAGI-2/ear_vae
```

## Online serving

Run the command in the container shell or your CUDA environment.
Use the checkpoint path visible to that environment. The transformer
stays on the GPUs. Each Ulysses rank owns two of the 16 expert heads.
Of the 40 transformer layers, 36 use MoE. Each head routes to 8 of 256
experts. The text encoder and codecs use separate
[residency settings](#arithmetic-and-component-residency).

### Eight B300 workers with a resident transformer

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm serve /models/MAGI-2 --omni --model-class-name Magi2BasePipeline \
  --host 127.0.0.1 --port 8000 \
  --num-gpus 8 --tensor-parallel-size 1 \
  --text-encoder-tp-size 8 --ulysses-degree 8 --ulysses-a2a-backend auto \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --init-timeout 2400 --stage-init-timeout 1800
```

In another terminal on the same host, [submit a request](#http-api-examples).
The server handles all seven modes without a restart.

### Choose attention for your workload

Keep native BF16 and Dense for all three inputs. In the
[four-second examples](MAGI-2-CUDA.md#four-second-serving-measurements),
text and first-frame generation each took **under 30 seconds** (28.84 s
and 29.62 s). Mixed references took 49.46 s. Peak sampled device memory
was 191.21 GiB per GPU. Measure your longest input before serving it.

### How the eight workers share the model

The text encoder shards Qwen's language weights across the eight workers
and gathers each projection before applying it. The command requests
eight-way VAE patch parallelism (VPP8). When every CUDA worker has at least
200 GiB of total memory, the pipeline disables distributed tiling at decode
time. On eight B300s, each rank decoded all nine chunks of the 10-second
D05 example. Only rank zero kept the video and decoded the audio.

[Reference parallelism and Wan VAE encoding](#parallel-encoding-for-one-request)
default to one rank each, independently of VPP. Supported B300 installations
default to FA4. See [reference arithmetic](#arithmetic-and-component-residency)
for FA2 parity checks.

### Request and step modes

The server starts in request mode. Add `--step-execution` to yield to the
scheduler between denoising steps. Keep one active request. Both modes
check for cancellation at safe boundaries, so an in-flight encode, step
or decode can finish before cancellation takes effect.

## HTTP API examples

Wait for the [health check](MAGI-2-CUDA.md#check-the-server), then run
the [text example](MAGI-2-requests.md#text). It saves the response as
`t2va.job.json`. [Prepare sample files](MAGI-2-requests.md#prepare-example-files)
before trying a [locked first frame](MAGI-2-requests.md#first-frame)
or [mixed references](MAGI-2-requests.md#mixed-refs).

### Poll and download

Use the [polling helper](MAGI-2-requests.md#poll-and-download) with the
saved job file. Keep the same server running until the MP4 downloads.

### Check the output

[Inspect both streams](MAGI-2-requests.md#check-the-output). The four-second
examples produce 102 frames at 25 fps and 44.1 kHz stereo audio. See the
[benchmark commands](MAGI-2-requests.md#benchmark-the-selected-mode)
for repeated measurements.

### Cancel a job

To cancel a queued or running job instead of downloading it, supply its
saved JSON file. Deleting a completed job removes the stored result.

```bash
id=$(jq -er '.id' t2va.job.json) &&
curl -sS --noproxy localhost --fail-with-body -X DELETE "http://localhost:8000/v1/videos/$id"
```

A follow-up GET should return 404. This confirms that the API removed
the job. For a running job, check the worker logs to verify that generation
stopped. Submit a new job and check both streams to verify recovery.

## Write the prompt with the official harness

The pipeline accepts a plain prompt as written. For text-to-video or a
locked first frame, SandAI's official templates describe the clip as a
structured JSON caption. Use the
[`magi2-prompt-writing` skill](../../../.agents/skills/magi2-prompt-writing/SKILL.md)
to prepare a text-to-video or image-to-video caption before calling the
pipeline. The server does not run a prompt-rewriting LLM.

```text
Use $magi2-prompt-writing to rewrite my prompt for a 5-second MAGI-2 clip
and save the caption as caption.json. My prompt is "Snow falls over the river."
```

```bash
python .agents/skills/magi2-prompt-writing/scripts/check_caption.py caption.json
```

Send the caption itself and set `seconds` to match. The official templates
describe 10 seconds. The skill adapts them for other durations. For
reference-conditioned generation, send the original prompt with the ordered
`ref_N` names.

## Offline generation

These examples keep the transformer resident across eight GPUs with
Ulysses 8. Offline generation defaults to text encoder TP1 and a single
VAE decoder rank. The serving command requests text encoder TP8 and VPP8.

From the checkout root, prepare a five-second `caption.json` using the
[prompt harness](#write-the-prompt-with-the-official-harness). For the image
example, save your opening image as `first.jpeg` or copy
[the sample still](../../../tests/e2e/accuracy/magi2/inputs/sample_000.jpeg).

The text example uses the default 720p and 25 fps. The image example
generates the same duration at 540p and 12.5 fps.
Use `--fps` to set both the generation and MP4 playback rates. If you also
supply `--frame-rate`, the values must agree.

```bash
python examples/offline_inference/text_to_video/text_to_video.py \
  --model /models/MAGI-2 \
  --model-class-name Magi2BasePipeline \
  --prompt "$(cat caption.json)" \
  --enforce-eager --ulysses-degree 8 \
  --seed 42 \
  --extra-body '{"seconds":5}' \
  --output magi2_t2va.mp4

python examples/offline_inference/image_to_video/image_to_video.py \
  --model /models/MAGI-2 --model-class-name Magi2BasePipeline \
  --image first.jpeg --prompt "$(cat caption.json)" \
  --enforce-eager --ulysses-degree 8 --seed 42 --fps 12.5 \
  --extra-body '{"seconds":5,"resolution":"540p"}' \
  --output magi2_i2va.mp4
```

For mixed references, use `Omni.generate`. Pass the original video and
audio file paths in `multi_modal_data` so the pipeline can read each
track. Set the resolution, duration and reference layout in `extra_args`.
Save the MP4 using the returned frame rate and audio sample rate.

```python
from pathlib import Path

from PIL import Image

from vllm_omni.diffusion.utils.media_utils import mux_video_audio_bytes
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

if __name__ == "__main__":
    omni = Omni(model="/models/MAGI-2", model_class_name="Magi2BasePipeline", enforce_eager=True, ulysses_degree=8)
    request = {
        "prompt": "Start at the gate. Follow the colors of ref_1, the motion of ref_2 and the music of ref_3.",
        "multi_modal_data": {
            "image": [Image.open(path).convert("RGB") for path in ("first.jpeg", "palette.jpeg")],
            "video": ["motion.mp4"],
            "audio": ["tones.wav"],
        },
    }
    params = OmniDiffusionSamplingParams(
        num_inference_steps=16,
        seed=42,
        fps=12.5,
        extra_args={
            "seconds": 10,
            "resolution": "540p",
            "first_frame": 0,
            "reference_groups": [{"image": 1}, {"video": 0, "audio": "track"}, {"audio": 0}],
        },
    )
    result = omni.generate(request, params)[0]
    media = result.multimodal_output
    mp4 = mux_video_audio_bytes(
        result.images[0], media["audio"], fps=media["fps"], audio_sample_rate=media["audio_sample_rate"]
    )
    Path("magi2_mixed.mp4").write_bytes(mp4)
```

### Verify the result

```bash
for video in magi2_t2va.mp4 magi2_i2va.mp4 magi2_mixed.mp4; do
  ffprobe -v error \
    -show_entries stream=codec_type,width,height,avg_frame_rate,nb_frames,sample_rate,channels \
    -of json "$video"
done
```

The text example produces 126 frames at 1280×720 and 25 fps. The image
and mixed examples produce 65 and 125 frames respectively at 896×512
and 12.5 fps. All three include stereo 44.1 kHz audio.

## Runtime selection

On strict U8 with DiT TP1, the workers
probe for full NVLink connectivity, peer access and symmetric memory
on a single CUDA host. Eligible workers use copy-engine all-to-all.
Otherwise they use NCCL. To test the ordinary transport, pass
`--ulysses-a2a-backend nccl` with overlap disabled. Requesting
`--ulysses-a2a-backend copy_engine` explicitly makes missing transport
support an error.

### Adaptive FA4 query scheduling on B300

The default CUDA path uses the shared FlashAttention resolver. For eligible
long BF16 sequences, the SM103 path checks the installed FA4 interface,
device geometry, head layout and kernel schedule. With unchunked copy-engine
exchange, a U8 worker can share a suffix of its local queries with a faster peer.
The [sequence parallel contract](../../../docs/design/feature/sequence_parallel.md#magi-2-ownership)
describes the numerical checks and rank agreement. Unsupported shapes use
ordinary attention.

### Routed experts

The U8 layout uses two local expert heads of width 512, eight
routes per head, contiguous BF16 weights and Triton tensor memory accelerator
(TMA) gather support on SM103. The rank estimates usable memory from free
device memory, its allocator pool and its process limit. At least 25 GiB of
headroom permits a 16 GiB padded intermediate. At least 7 GiB permits 4 GiB.
These limits leave room for FP32 outputs and sorting. Below that threshold,
or on an incompatible layout, the regular grouped kernels remain available.

A compatible `nvcc` can build native kernels at first use. The fused expert
bank verifies its activation once per device before using a shared tile for
both projections. If verification fails, separate projections remain available.
Missing native build support keeps the Triton fallback. Initial compilation
and numerical checks can affect the first request.

### Arithmetic and component residency

Workers stage the text encoder and codecs onto the GPU on demand. By
default, CUDA devices with at least 200 GiB of total memory keep them
resident after use, and smaller devices offload them back to the CPU. With
text encoder TP greater than one, each worker gathers one projection at a
time. The extra transfers reduce memory use on the text encoder rank and
avoid summing partial projection results.

The serving command leaves deterministic mode off. FA4 reductions can
round differently from FA2, even with the same seed. For a separate
reference run, start the workers with `--fa-deterministic`, strict
unchunked Ulysses, DiT TP 1, dense attention, original BF16 weights and
no cache. This mode lasts for the worker's lifetime and enables PyTorch
deterministic algorithms in warn-only mode if they were off.

- The CUDA denoiser requests vLLM's bundled FA2. If unavailable, it logs
  a warning and falls back to the platform default.
- The Turbo decoder divides by the FP32 reciprocal standard deviation
  before rounding the latents to BF16.
- The audio decoder requires a **separately installed** compatible
  `flash-attn` 2.x package for its fixed-length FP16 reference kernel.
  Without it, the decoder falls back to PyTorch SDPA.

Check for fallback warnings before interpreting a parity test. Match
the PyTorch and FFmpeg versions and compare raw video and audio before
MP4 encoding. Different AAC decoders can change reference audio lengths.

## Select an eight-GPU topology

All rows use eight GPUs. U4 in a hybrid layout describes one dimension
of the eight-worker group. Use U8 for the serving example.

| Configuration | DiT parallel settings | Constraint |
| --- | --- | --- |
| U8 | `--ulysses-degree 8` | One KV head and eight query heads per rank. |
| TP2 × U4 | `--tensor-parallel-size 2 --ulysses-degree 4` | TP shards dense projection rows or columns and the local expert heads. |
| U4 × Ring2 | `--ulysses-degree 4 --ring 2` | Merge partition softmax statistics in FP32 and apply the sink once. |
| U4 × AllGather-KV2 | `--ulysses-degree 4 --allgather-degree 2` | Gather full keys and values for local queries. Budget the extra buffers. |
| Advanced UAA | `--ulysses-degree 8 --ulysses-mode advanced_uaa` | Nondivisible Ulysses layouts can pad whole GQA groups and expert heads. U8 divides the released heads exactly. |

In ordinary layouts `world = TP × SP` and `SP = U × Ring × AllGather`.
Choose at most one of Ring and AllGather above 1. Strict layouts require
`TP × U` to divide eight KV heads and `TP × SP` to divide sixteen MoE
heads. TP must divide both real head counts even with UAA. The model
distributes routed experts internally. Leave the framework's independent
expert parallelism disabled.

## Supported features and controls

| Feature | Option | Limits |
| --- | --- | --- |
| Overlap | Add `--ulysses-overlap-chunks 2` | Requires strict pure Ulysses and copy-engine support. The chunk count must divide local query heads. Each new layout compares the first result across all ranks with plain copy-engine exchange. A mismatch selects the plain exchange. |
| Encoder TP | `--text-encoder-tp-size 2` | Use 1, 2, 4 or 8 dividing the worker group. The first group shares text projections. Only its owner runs the vision tower. |
| VAE parallel decode | `--vae-patch-parallel-size 8` | Requested degree must not exceed TP × SP. See the [B300 decode policy](#eight-b300-workers-with-a-resident-transformer). |
| Alternate decode | Wan decoder | Requires VAE patch decode off. Encoder tiling is independent. |
| FP8 W8A8 | `--diffusion-quantization-config '{"moe":"fp8_per_channel"}'` | [FlashInfer routed experts](MAGI-2-CUDA.md#switch-precision) with FP8 weights and activations. Recheck accuracy. |
| HSDP | `--use-hsdp --hsdp-shard-size 8 --hsdp-weight-load-strategy full` with U8 | TP1, no offload. With SP > 1 the expert banks remain rank-local. Standalone SP1 requires a pre-sharded checkpoint. |
| HSDP-DP | `--hsdp-data-parallel` with standalone HSDP | Requires the pre-sharded format and TP1/SP1. Use request mode with equal step counts, cache off and no component parallelism. |
| Merged LoRA | `--lora-application merged --lora-path /path/to/peft` | Resident BF16 dense projections only. Excludes HSDP and expert adapters. |
| Cache-DiT | `--cache-backend cache_dit --cache-config '{"Fn_compute_blocks":1,"Bn_compute_blocks":0,"max_warmup_steps":1,"residual_diff_threshold":0.08}'` | Approximate. Per-request contexts in serial and single-request step mode. Verify skip counts and quality on your inputs. |
| Sparse video attention | Block-local attention with a token halo | Approximate. Audio, text and references stay global. Excludes deterministic mode, Ring and AllGather-KV. |

## Parallel encoding for one request

The reference and Wan encoder degrees default to 1 and use ranks from
the denoising group. The [encoding benchmark](#verify-parallel-encoding)
exercises them separately and together while keeping Turbo VPP fixed.

| Choice | Mapping and limits |
| --- | --- |
| Reference parallelism (RP) | Each group owns whole media slots. Schedule longer videos first and prefer groups outside the text owner on ties. The original ordered groups still drive the text encoder. The first frame stays separate and each audio slot retains its parent video index or -1. |
| Visual encoder parallelism (VE) | A group leader prepares pixels once. For stills, up to two ranks process overlapping spatial strips through the first reduction. For clips, ranks own chunks on the causal four-frame grid and replay sufficient history. The leader assembles valid activations in order before the rest of the encoder, including global spatial attention. |
| RP × VE | Positive integer sizes with RP × VE ≤ TP × SP and VE dividing TP × SP. Use one local request replica. Surplus ranks wait for the latent exchange. Short clips can use fewer lanes than VE. This is a separate choice from text TP and Turbo parallel decode. |
| Audio and text | Only group leaders run audio encoding. Each visual rank needs the Wan weights. Rank 0 prepares the multimodal prompt. The comparison below uses text TP 1. |
| Worker access and memory | All workers must see the same media files. RP and VE can stage extra codec weights, pixel tensors, temporal histories and merge buffers. Check the per-rank measurements. Do not combine these controls with HSDP-DP. |

## Verification

### Replay the three selected demos

Use the [prompts, first frames, curl commands and saved MP4s](../../../tests/e2e/accuracy/magi2/README.md)
to compare a new run with the existing service outputs.

### Reproduce the three fixed workloads

For new runs, [prepare the checkpoint](#prepare-the-checkpoint) using
[`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2) and its companion models.
Use the same model files for each comparison. The published measurements
use development weights. Measure your release checkpoint separately.

Run from the repository root. Use the [bundled inputs](../../../tests/e2e/accuracy/magi2/inputs/)
and generate the two synthetic clips once. Reuse all five files for
both runs because FFmpeg versions can change the encoded bytes.

```bash
inputs=tests/e2e/accuracy/magi2/inputs
ASSETS="$PWD/magi2-assets"
mkdir -p "$ASSETS"
cp "$inputs/sample_000.txt" "$inputs/sample_000.jpeg" \
  "$inputs/sample_001.jpeg" "$ASSETS/"
ffmpeg -hide_banner -nostdin -loglevel error -n -filter_threads 1 \
  -f lavfi -i 'testsrc2=size=320x192:rate=25:duration=3' \
  -f lavfi -i 'sine=frequency=440:sample_rate=44100:duration=3' \
  -c:v libx264 -threads:v 1 -pix_fmt yuv420p -c:a aac -ac 2 \
  -shortest -map_metadata -1 "$ASSETS/motion.mp4"
ffmpeg -hide_banner -nostdin -loglevel error -n -filter_threads 1 -f lavfi \
  -i 'aevalsrc=0.08*sin(2*PI*660*t)|0.08*sin(2*PI*880*t):s=44100:d=3' \
  -c:a pcm_s16le -map_metadata -1 "$ASSETS/tones.wav"
sha256sum "$ASSETS"/*
```

| Case | Prompt and media |
| --- | --- |
| A01 | The source caption only. |
| A07 | Mixed prompt, sample 000 as reference 1, the video with its own track and the separate WAV. |
| A08 | Same mixed prompt, sample 000 locked as the first frame, sample 001 as reference 1, same video and WAV. |

Stop the server and run the following command from the repository root.
Use a new output directory for each run. Match the text and VAE degrees
to the eight-GPU serving configuration.

```bash
torchrun --standalone --nproc-per-node=8 tests/dfx/perf/scripts/run_magi2_base_benchmark.py \
  --model /models/MAGI-2 --assets "$ASSETS" --output u8 --save \
  --text-encoder-tp-size 8 --vae-size 8
```

Verify the parallelism settings and transport in `startup.json`. Skip
iteration zero (the two-step warmup) in `measurements.jsonl`. Compare
full 16-step runs using the same checkpoint, inputs, seed, software and
residency settings. Check the hashes for text features, final latents,
RGB and audio. The 1280×720 cases use seed 42 and produce 250 RGB frames
and 441,344 samples per audio channel.

### Verify parallel encoding

Use the same five files for the nine-case reference benchmark, covering
the first frame, reordered image, video and audio groups, mixed soundtracks
and a 12-second video. The script runs eight copy-engine workers, requests
Turbo VPP8 and keeps the text encoder and codecs resident. On these eight
B300s, every rank has at least 200 GiB of total memory, so residency is
already the default and each rank decodes every chunk locally.

```bash
scripts=tests/dfx/perf/scripts
python "$scripts/magi2_reference_cases.py" --assets "$ASSETS" --out inputs
run_magi2_reference_case() {
    torchrun --standalone --nproc-per-node=8 "$scripts/run_magi2_reference_benchmark.py" \
        --model /models/MAGI-2 --inputs inputs --output "$1" \
        --reference-size "$2" --vae-encoder-size "$3" --encode-repeats 5 --repeat 1 --save
}
run_magi2_reference_case serial 1 1
run_magi2_reference_case rp8 8 1
run_magi2_reference_case ve8 1 8
run_magi2_reference_case rp4-ve2 4 2
```

Compare the input manifest, ordered parents, condition tensors, denoised
latents and raw outputs against the serial run. Each case has a
warmup, five conditioning runs and one full generation.

```python
import json
from pathlib import Path


def read(name):
    root = Path(name)
    config = json.loads((root / "startup.json").read_text())
    rows = [json.loads(line) for line in (root / "measurements.jsonl").read_text().splitlines()]
    return config["manifest_sha256"], {
        (r["case"], r["phase"], r["iteration"]): (r["parents"], r["shapes"], r["hashes"]) for r in rows
    }


serial = read("serial")
assert len(serial[1]) == 9 * 7
for directory in ("rp8", "ve8", "rp4-ve2"):
    assert read(directory) == serial, directory
```

### Focused regression tests

Run these from the checkout with test dependencies installed. The first
command exercises CPU dispatch and layout checks. The second runs device
tests and skips kernels that require unavailable hardware or build support.

```bash
python -m pytest tests/diffusion/models/magi2/test_magi2_base_*.py \
  -m 'cpu and diffusion' --run-level core_model
python -m pytest tests/diffusion/models/magi2/test_magi2_base_*.py \
  -m 'cuda and diffusion' --run-level core_model
```

## Known limitations

- Budget device memory for resident transformer weights, the text encoder,
  codecs, activations and workspace.
- FA4 and FA2 can round differently at the same seed. Compare raw tensors
  before encoding when checking numerical equivalence.
- Optional RP and VE runs can stage extra codec weights and intermediate
  buffers on participating ranks. Stop the serving process before starting
  the eight-worker checks.

## Additional resources

- [Video API](../../../docs/serving/videos_api.md)
- [Supported models](../../../docs/models/supported_models.md)
- [Diffusion feature matrix](../../../docs/user_guide/diffusion_features.md)
- [Shared video generation example](../../../examples/offline_inference/text_to_video/text_to_video.md)
