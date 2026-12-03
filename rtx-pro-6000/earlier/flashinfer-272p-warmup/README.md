# Earlier RTX-PRO-6000 request

Four GPUs, TP1/SP4, text-encoder layerwise offload, MAGI-2 Preview, seed 42, 100 steps, 10 seconds, 896 × 512, 125 frames at 12.5 fps. Prompt “A red fox walks through fresh snow.”

MoE backend `flashinfer`. Timing condition: one 272p, one-step request. The last client timing is for the full 100-step request. The retained records contain HTTP status, curl time_total and ffprobe output. Peak memory and playable media were not archived for this run.
