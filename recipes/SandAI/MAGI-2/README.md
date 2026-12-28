# MAGI-2

Use these guides with [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2)
and `Magi2BasePipeline`. For `sand-ai/MAGI-2-preview`, use the
[MAGI-2 Preview guides](../MAGI-2-preview/README.md).

## Choose a server configuration

| Platform | Guides |
| --- | --- |
| NVIDIA | [Recommended setup](MAGI-2-CUDA.md#recommended-setup) · [Docker](MAGI-2-CUDA.md#run-with-docker) · [H100](MAGI-2-H100.md) · [H200](MAGI-2-H200.md) · [B200](MAGI-2-B200.md) · [B300](MAGI-2-B300.md) · [RTX PRO 6000](MAGI-2-RTX-PRO-6000.md) |
| Ascend | [910B](MAGI-2-NPU-910B.md) · [950DT](MAGI-2-NPU-950DT.md) |
| Intel | [GPU D-series](MAGI-2-XPU.md) |
| Moore Threads | [MTT S5000](MAGI-2-MUSA-MTTS5000.md) |

To generate commands for your hardware, [open the interactive recipe](../../README.md#open-the-interactive-recipe).

## Generate a video

Start with a [text request](MAGI-2-requests.md#text), then
[poll the job and download the MP4](MAGI-2-requests.md#poll-and-download).
On supported configurations, reuse the server for a
[locked first frame](MAGI-2-requests.md#first-frame) or
[mixed references](MAGI-2-requests.md#mixed-refs).

[Check the video and audio streams](MAGI-2-requests.md#check-the-output)
before comparing [NVIDIA serving times](MAGI-2-CUDA.md#four-second-serving-measurements).
