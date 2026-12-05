# MAGI-2 local expert comparison

The GPU is an NVIDIA RTX PRO 6000 Blackwell Server Edition, 600 W, SM120, with driver 615.71.10. The environment used PyTorch 2.14.0+cu130 and vLLM 0.34.0. The synthetic layer has four local heads, 256 experts per head, top-8, head width 512 and expert width 2048. Local timings exclude compilation and preparation. The JSON contains paired raw timing samples and relative L2 differences.

Run the local comparison from a CUDA 13 environment with the dependencies from the pinned FlashInfer tree and vLLM-Omni.

```bash
git clone https://github.com/lishunyang12/flashinfer.git fi
git -C fi checkout d32020a583a51c5a2ff03a624e8a6dfd813f98a5
git clone https://github.com/vllm-project/vllm-omni.git omni
git -C omni fetch origin pull/11487/head
git -C omni checkout ab463392524972837a256e170a29c08606454fca
PYTHONPATH="$PWD/omni:$PWD/fi" python compare.py --pro6000 --proxy
```

The file `ncu.csv` records Nsight Compute 2025.3 counters for the two separately launched Triton GEMMs and the fused FlashInfer expert kernel. The D=256 comparison fixes BM=64 and all other workload parameters. `two-pass-tiles.json` records 15-sample independent gate/up and down latency medians, each with a 256 MiB flush before the event. `fi-stages.json` contains separate warm-cache stage timings. These protocols measure different quantities.

The vLLM-Omni resident layer experiment used 16 global heads, rank zero of a four-way replicated-sequence head partition and synthetic checkpoint tensors. `resident-layer.json` contains prepare time, host and device weight storage, and medians of nine calls at each token count. This experiment runs one local shard on one GPU.

The released MAGI-2 Preview checkpoint ran through the four-GPU service using the fox prompt, seed 42 and 20 denoising steps at 272p. The first main request returned HTTP 500 after a worker exited with signal 11. A repeat of the same request on another node and the candidate request both succeeded. Each output contains 125 video frames and ten seconds of stereo audio. The decoded pair had frame-aligned SSIM 0.7643, PSNR 20.47 dB and audio PCM cosine 0.9962. A single sample measures output similarity for this prompt. Both clips, ffprobe metadata, raw metrics and request settings are included.
