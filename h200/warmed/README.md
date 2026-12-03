# Four-H200 request records

After one 540p, one-step warm-up in the same process. Each timed request used 100 denoising steps, 540p, seed 42 and the red-fox prompt in the repository overview. The local FlashInfer MoE used NCCL for head exchange.

| Request | Client end to end | Maximum sampled per-GPU memory | Output |
| --- | ---: | ---: | --- |
| W1 | 247.15 s | 81,081 MiB | [MP4](W1.mp4) |
| W2 | 247.17 s | 81,093 MiB | [MP4](W2.mp4) |

The per-request summary contains media validation and digests. Sampling used a 200 ms interval across all four GPUs.
