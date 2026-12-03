# Four-H200 request records

The first request after the service became healthy. Each timed request used 100 denoising steps, 540p, seed 42 and the red-fox prompt in the repository overview. The local FlashInfer MoE used NCCL for head exchange.

| Request | Client end to end | Maximum sampled per-GPU memory | Output |
| --- | ---: | ---: | --- |
| cold | 295.61 s | 80,543 MiB | [MP4](cold.mp4) |

The per-request summary contains media validation and digests. Sampling used a 200 ms interval across all four GPUs.
