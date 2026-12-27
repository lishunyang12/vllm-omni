# π0.5 replay and training on LIBERO-Goal

The two main runs compare a compiled actor with standard numerical settings against a compiled actor using pytorch_numerics, cuDNN SDPA disabled, and Omni rlinf_compiled_replay. The actor microbatch and rollout batch both have width 8. Neither uses RLinf rebatching. The two independent runs start from the same SFT weights and actor/environment seeds 42/0. Per-run settings include two H200 GPUs, one colocated server, two FULL_SHARD ranks, FP32 images, BF16 model, TF32 disabled, 10-step action horizon, five denoising steps, five executed actions per chunk, eight training environments, 320 environment steps, one PPO epoch, 512 slots before masking and 32 microbatches per rank per iteration. Each iteration starts by publishing weights. Version 1 is the initial policy. The last optimizer update is not followed by another rollout. No held-out evaluation or checkpoint selection is performed.

## Conditions
All short runs use five iterations. Rollout width stays 8. Default settings are eager, actor pytorch_numerics off, default SDPA dispatch and both Omni replay switches off.

| Code | Actor microbatch | Change from preceding condition |
|---|---|---|
| base16 | 16 | Default |
| numerics16 | 16 | Enable actor pytorch_numerics |
| sdpa16 | 16 | Also disable actor cuDNN SDPA |
| eager16 | 16 | Also enable Omni eager replay |
| split16 | 16 | Split actor forwards into two groups of 8 with a local patch |
| eager8 | 8 | Use native width 8 without the split patch |
| compiled8 | 8 | Compile actor and switch Omni from eager to compiled replay |

Execution order is recorded in ablations.sh. Only split16 uses the rebatching patch. Every run starts a fresh container. Trajectories may differ across configurations. The ablations measure training under each condition and do not hold sampled actions fixed. In particular, eager8 versus split16 changes the gradient accumulation schedule.

## Measurement
Replay is the actor-old versus rollout likelihood ratio on the returned chain. The counts use valid, unmasked action chunks before importance capping. The diagnostic interval [0.8, 1.2] is distinct from PPO new/old clipping. Success is the fraction of training episodes reaching the goal at least once, with eight trajectories per iteration. Losses are the runner's own logged quantities. The five-iteration moving means include the current iteration and four preceding iterations. One seed cannot establish policy superiority or generalization. No independent trials are implied by multiple actions from one trajectory.

The timing comparison excludes the first iteration of each run. Cold time and total runner step time are included separately in summary.csv. Server startup and environment setup before iteration 1 are excluded. The timers in iterations.csv give seconds. Replay logging copies detached valid log ratios to CPU for each actor microbatch. The extra synchronization can affect timing, especially across different microbatch sizes. GPU samples are whole-device values every three seconds.

## Reproduction
Use Python 3 to run analyze.py check, plots.py and diagram.py from the extracted directory. Plotting uses libcairo, librsvg and Lato on Linux. Training scripts assume the original cluster, Slurm with two visible GPUs per job, Docker GPU access and network for the pinned code and model. Submit from this directory and update account and partition in submit.sh for another cluster. In a clean copy of the script directory run bash submit.sh control, bash submit.sh aligned and bash submit.sh ablate. The locally applied RLinf patches and observation scripts are included. The job scripts reference the exact Omni, RLinf, WTE, SFT and asset revisions. The data bundle omits full logs, machine identifiers and model weights.

## Diagram
Panel (b) uses a separate earlier fixed-input study on the same revision, 32 LIBERO demonstration frames across eight episodes and three seeds per denoising step. Each pair rescores its own returned chain. Off and on use identical matched eager actor settings. Only the Omni eager switch changes. The older FP32 data are included for reference. The fixed-input study uses the same five denoising steps and action slice as training. In panel (c) the vertical span is the empirical 5th to 95th percentile band using linear interpolation. The outside counts include the tails. See quantiles.csv for exact minima and maxima. The two panels measure different experiments.

## Integrity and scope
The shared home filesystem filled during monitoring. Both main runs were recovered directly from compute-node logs after the trainer recorded TRAIN EXIT 0. Each has 50 metric records, 3,200 microbatch records split evenly between ranks, 50 successful weight publications and 3,200 HTTP batch responses. The full GPU time series from the main runs was incomplete and has been omitted. Recompute the counts from the JSONL files. Full server logs were checked locally and are excluded from the archive. The original results posted to PR #13060 are preserved in [comment.md](comment.md). GitHub returned HTTP 404 for that comment on the latest check. Use the tables here and summary.csv for offline reference.
