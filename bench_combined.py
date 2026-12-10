"""Measure time to a complete playable Vidu S3 Avatar Mini or Pro MP4."""
import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import time
from fractions import Fraction
from pathlib import Path


def probe(path):
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)
    ])
    return json.loads(result)["streams"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--prompt", default="The presenter speaks to the camera.")
    parser.add_argument("--frames", type=int, default=241)
    parser.add_argument("--resident", action="store_true", help="Reuse stages across requests (requires the optional patch)")
    parser.add_argument("--encode-mode", choices=["default", "packed", "ultrafast"], default="default",
                        help="GPU packing or GPU packing plus ultrafast H.264 (requires preview-output.patch)")
    parser.add_argument("--area", choices=["192", "256", "320", "384", "512"], default="512",
                        help="192, 256, and 320 are experimental preview sizes and require preview-output.patch")
    parser.add_argument("--variant", choices=["avatar-mini", "avatar-pro"], default="avatar-mini")
    parser.add_argument("--sp", choices=[1, 2, 4], type=int, default=1)
    parser.add_argument("--text-device", help="Default uses rank 0 GPU. For 32 GB cards use cpu.")
    parser.add_argument("--community-resident", action="store_true")
    parser.add_argument("--apply-lossless", action="store_true")
    parser.add_argument("--moe-weight-prepack", choices=["off", "fc2", "all"], default="off")
    parser.add_argument("--quality", choices=["near_lossless"])
    parser.add_argument("--warm-runs", type=int, default=3)
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    if not 25 <= args.frames <= 1441 or (args.frames - 1) % 12:
        parser.error("--frames must be 1+12*N, from 25 to 1441")
    if args.warm_runs < 0 or not args.prompt.strip():
        parser.error("Use a nonnegative warm-run count and a nonempty prompt")
    for exe in ("ffmpeg", "ffprobe"):
        if not shutil.which(exe):
            parser.error(f"Install {exe}")
    for path in (args.model / "model_index.json", args.image, args.audio):
        if not path.is_file():
            parser.error(f"Missing {path}")
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    import torch
    if args.variant == "avatar-pro" and (args.sp != 1 or args.text_device):
        parser.error("Avatar Pro uses TP4 and its sharded text encoder; omit --sp and --text-device")
    parallel = {"tensor_parallel_size": 4} if args.variant == "avatar-pro" else {"ulysses_degree": args.sp}
    if torch.cuda.device_count() < max(parallel.values()):
        parser.error("Insufficient visible GPUs for the requested parallel configuration")
    args.out.mkdir(parents=True, exist_ok=False)
    config = {"model_variant": args.variant}
    if args.apply_lossless:
        config["lossless_memory_fusions"] = True
        if args.variant == "avatar-pro":
            config["moe_weight_prepack"] = args.moe_weight_prepack
    if args.community_resident:
        config["keep_models_resident"] = True
    if args.quality:
        config["quality"] = args.quality
    if args.resident:
        config["keep_stages_resident"] = True
    if args.encode_mode != "default":
        config["frame_output"] = args.encode_mode
    if args.text_device:
        config["text_encoder_device"] = args.text_device
    start = time.perf_counter()
    omni = Omni(model=str(args.model.resolve()), model_config=config, task_type="avatar",
                **parallel, enforce_eager=True)
    startup = time.perf_counter() - start
    try:
        report = {
            "schema": "vidu-avatar-bench-v1", "variant": args.variant, "seed": 42,
            "area": args.area, "quality": args.quality or "default", "sp": args.sp, "tp": parallel.get("tensor_parallel_size", 1), "resident": args.resident,
            "encode_mode": args.encode_mode, "community_resident": args.community_resident, "logical_cpus": len(os.sched_getaffinity(0)),
            "text_device": args.text_device or ("sharded" if args.variant == "avatar-pro" else "rank0"),
            "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
            "startup_s": startup, "lossless_fusions": args.apply_lossless,
            "moe_weight_prepack": args.moe_weight_prepack, "runs": [],
        }
        sp = OmniDiffusionSamplingParams(num_frames=args.frames, seed=42)
        sp.extra_args = dict(image_path=str(args.image.resolve()), audio_path=str(args.audio.resolve()),
                             backbone_resolution=args.area)
        for index in range(1 + args.warm_runs):
            start = time.perf_counter()
            outputs = omni.generate(args.prompt, sp, use_tqdm=False)
            data = outputs[0].images[0]
            wall = time.perf_counter() - start
            video_path = args.out / f"run-{index}.mp4"
            video_path.write_bytes(data)
            streams = probe(video_path)
            video = next(s for s in streams if s["codec_type"] == "video")
            audio = next(s for s in streams if s["codec_type"] == "audio")
            frames = int(video["nb_frames"])
            duration = float(video["duration"])
            if (frames != args.frames or Fraction(video["avg_frame_rate"]) != 24
                    or video["codec_name"] != "h264" or audio["codec_name"] != "aac"
                    or int(audio["sample_rate"]) != 48000 or duration <= 0):
                raise ValueError("Unexpected frame count, timing or codecs; see ffprobe output")
            hashes = {}
            for kind, options in (("video", ["-pix_fmt", "rgb24"]), ("audio", ["-c:a", "pcm_s16le"])):
                hashes[kind] = subprocess.check_output([
                    "ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-i", str(video_path),
                    "-map", "0:v:0" if kind == "video" else "0:a:0", *options, "-f", "hash", "-hash", "sha256", "-",
                ], text=True).strip()
            row = dict(file=video_path.name, sha256=hashlib.sha256(data).hexdigest(),
                       phase="first" if index == 0 else "warm", decoded_sha256=hashes, wall_s=wall, clip_s=duration,
                       frames=frames, width=video["width"], height=video["height"],
                       realtime_x=duration / wall, generated_fps=frames / wall)
            print(json.dumps(row), flush=True)
            report["runs"].append(row)
            if index:
                report["median_warm_x"] = statistics.median(r["realtime_x"] for r in report["runs"][1:])
            temporary = args.out / "report.tmp"
            temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            temporary.replace(args.out / "report.json")
            del outputs, data
    finally:
        omni.close()


if __name__ == "__main__":
    main()
