# MAGI-2

Generate video with stereo audio from text, a first frame or media
references using [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2).
For `sand-ai/MAGI-2-preview`, use the [Preview guides](../MAGI-2-preview/README.md).

## Choose a server configuration

| Platform | Start here |
| --- | --- |
| NVIDIA | [Recommended setup and Docker](MAGI-2-CUDA.md#recommended-setup) · [H100](MAGI-2-H100.md) · [H200](MAGI-2-H200.md) · [B200](MAGI-2-B200.md) · [B300](MAGI-2-B300.md) · [RTX PRO 6000](MAGI-2-RTX-PRO-6000.md) |
| Ascend | [910B](MAGI-2-NPU-910B.md) · [950DT](MAGI-2-NPU-950DT.md) |
| Intel | [GPU D-series](MAGI-2-XPU.md) |
| Moore Threads | [MTT S5000](MAGI-2-MUSA-MTTS5000.md) |

To generate a command, [open the interactive recipe](../../README.md#open-the-interactive-recipe).
Select **Hardware**, keep the recommended **Variant** and choose **Text**.

## Prepare the checkpoint

Run these commands once on the host using the Hugging Face CLI (`hf`).
Allow about **955 GiB of disk space** in a writable directory. All expert
formats use the same BF16 downloads. Even text-only requests need the
full directory, including the visual and audio codecs.

```bash
hf download sand-ai/MAGI-2 --local-dir /models/MAGI-2
hf download Qwen/Qwen3.5-27B --local-dir /models/MAGI-2/text_encoder
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir /models/MAGI-2/vae
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir /models/MAGI-2/ear_vae
```

Check that every worker can read the assembled directory and any symlink
targets. The server takes the root path `/models/MAGI-2`.

| Directory | Contents |
| --- | --- |
| `base/` | Transformer shards, weight index and latent statistics |
| `turbo_vae/` | Turbo decoder configuration and weights |
| `text_encoder/` | Qwen3.5-27B, processor and tokenizer |
| `vae/` | `Wan2.2_VAE.pth` |
| `ear_vae/pretrained_weight/` | `ear_vae_44k.pyt` |

## Generate a video

1. Start the server in the [guide for your hardware](#choose-a-server-configuration).
2. In another terminal on the same host, [submit a text prompt and download the MP4](MAGI-2-requests.md#text). No media files are needed.
3. [Verify video and audio](MAGI-2-requests.md#check-the-output). Then try a [locked first frame](MAGI-2-requests.md#first-frame) or [mixed references](MAGI-2-requests.md#mixed-refs) on supported hardware.

For NVIDIA deployments, [compare attention backends](MAGI-2-CUDA.md#tune-for-your-workload)
and [check memory requirements](MAGI-2-CUDA.md#precision-and-memory)
before increasing clip length or changing expert precision.
