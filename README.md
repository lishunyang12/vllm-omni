# MAGI-2 Preview serving qualification

Each profile used a single node with four GPUs, 512 GiB of host RAM assigned to the job, BF16, TP1, Ulysses SP4, and text-encoder-only layerwise offload. The request was a 540p text-to-audio-video generation at 896 × 512, 125 frames at 12.5 fps, 10 seconds, 100 steps, seed 42, and concurrency one. Prompt: “A red fox walks through fresh snow.”

Runtime: vLLM 0.34.0, CUDA container digest `sha256:9ebe23bf849e2cc2c0d474db6fbb964ca81ba0cee912b8c21b4bd38b5d1c0791`; [Preview checkpoint](https://huggingface.co/sand-ai/MAGI-2-preview/tree/2dea51b64db47ee5b4402d36fd90829a0c58913b). Per-run device inventory files list the tested GPU models, memory capacities, power limits, and driver versions.

## Fastest recorded 100-step requests

The warmed measurements use one 540p, one-step warm-up per MoE path and two 100-step requests on the same service. Each timed request has a playable MP4, HTTP timing, GPU memory samples, and decoded media checks.

| Four-GPU system | Fastest warmed request | Mean of two | First request on fresh service | MoE exchange |
| --- | ---: | ---: | ---: | --- |
| H200 | [247.15 s](h200/warmed/W1.mp4) | [247.16 s](h200/warmed) | [295.61 s](h200/cold) | NCCL |
| B200 | [140.09 s](b200/paired/B2.mp4) | [140.12 s](b200/paired) | [197.78 s](b200/cold) | FlashInfer direct |
| RTX PRO 6000 | [601.52 s](rtx-pro-6000/warmed/W2.mp4) | [601.55 s](rtx-pro-6000/warmed) | [758.35 s](rtx-pro-6000/cold) | NCCL |

An earlier [RTX PRO 6000 run following a 272p warm-up](rtx-pro-6000/earlier/flashinfer-272p-warmup) and an earlier [H200 first request](h200/earlier/flashinfer-first-request) retain HTTP timing and ffprobe records. The [native RTX PRO 6000 result](rtx-pro-6000/earlier/native-540p-warmup) used a 540p warm-up. These three earlier records have no retained peak-memory trace or playable output.

## First 100-step request after service readiness

The [serving adapter](https://github.com/lishunyang12/vllm-omni/commit/82d95493c73b066e495c3ad5ee3e07d552056cc7) uses the [local FlashInfer MoE](https://github.com/lishunyang12/flashinfer/commit/bd6d501c3e77f25bf04d7dbaf6843cd9ec8bceeb) with NCCL head exchange. Start-up and model loading preceded the request. First-use compilation during the request is included.

| Hardware | Client latency | Maximum sampled device usage | Media | Raw records |
| --- | ---: | ---: | --- | --- |
| 4 × H200 | 295.61 s | 80,543 MiB | [Playable MP4](h200/cold/cold.mp4) | [Timings, 200 ms samples and media probe](h200/cold) |
| 4 × B200 | 197.78 s | 82,212 MiB | [Playable MP4](b200/cold/cold.mp4) | [Timings, 200 ms samples and media probe](b200/cold) |
| 4 × RTX PRO 6000 Blackwell Server Edition | 758.35 s | 74,541 MiB | [Playable MP4](rtx-pro-6000/cold/cold.mp4) | [Timings, 200 ms samples and media probe](rtx-pro-6000/cold) |

## Warmed B200 comparison

Both paths use the same [instrumented adapter and FlashInfer source patch](https://github.com/lishunyang12/vllm-omni/commit/05b090c45dce369c864e15816040bb7c982c0d31). The direct path used `MultiHeadLatentMoEEP.run()` with one chunk. Warm-up used one request with one inference step on each path. Timed order: B1, A1, A2, B2. A uses NCCL and B uses direct EP. The service and weights remained resident across requests.

| Request | End to end | Slowest-rank sampler | Maximum sampled device usage | Output |
| --- | ---: | ---: | ---: | --- |
| B1 | 140.14 s | 136.23 s | 82,024 MiB | [MP4](b200/paired/B1.mp4) |
| A1 | 141.95 s | 138.09 s | 82,152 MiB | [MP4](b200/paired/A1.mp4) |
| A2 | 142.03 s | 138.05 s | 82,094 MiB | [MP4](b200/paired/A2.mp4) |
| B2 | 140.09 s | 136.11 s | 82,306 MiB | [MP4](b200/paired/B2.mp4) |

The sampler boundary synchronizes CUDA on each rank. The warm-up logged a bitwise first-layer comparison on all four ranks. Each timed request issued 3,600 MoE calls per rank. The summary includes SHA-256 for each playable output. [Rank logs](b200/paired/calls.log) · [Raw timing and telemetry](b200/paired) · [Per-request summary](b200/paired/summary.json)

The [earlier B200 pair](b200/earlier-pair) is a separate same-process replay with the same workload. It includes the retained MP4s, per-rank call counts and timings. Device memory was sampled in the current comparison.

## Measurement and media checks

Client latency is curl `time_total` for the synchronous HTTP request. During each request, `nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits -lms 200` sampled each allocated device. The tables report the largest observed `memory.used` across devices, in MiB; each summary also includes per-device maxima and the minimum sample count per device. This is device-wide residency at the sampling resolution. Host memory usage and the allocator high-water marks were not collected.

The recorded MP4s contain generated video and stereo 44.1 kHz audio. FFprobe metadata and summaries accompany each timed file. Verification decoded both streams, counted 125 video frames, checked a zero start and 10-second stream duration, and checked that decoded endpoints differ by at most one AAC frame (26 ms tolerance).
