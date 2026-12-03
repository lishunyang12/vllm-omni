# MAGI-2 Preview 540p qualification

These are original model-generated audiovisual files and request measurements for the four-GPU vLLM-Omni recipes. Each timed request uses seed 42, 100 denoising steps, TP1/SP4 and the prompt “A red fox walks through fresh snow.”

- [B200 first request](b200/cold)
- [B200 paired NCCL and direct FlashInfer EP, including per-rank logs](b200/paired)
- [Earlier B200 paired run](b200/earlier-pair)
- [RTX PRO 6000 Blackwell Server Edition first request](rtx-pro-6000/cold)

Each current run includes the HTTP timing, per-GPU device-wide memory samples collected with nvidia-smi (200 ms requested interval), the decoded media checks and the playable MP4.
