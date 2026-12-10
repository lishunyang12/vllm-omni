"""Verify the paired, real-weight Vidu S3 integration artifacts."""

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for variant, expected_parallel in (("mini", (4, 1)), ("pro", (1, 4))):
    paired = {}
    environments = []
    for arm in ("baseline", "optimized"):
        directory = root / f"{variant}-{arm}"
        report = json.loads((directory / "report.json").read_text())
        assert report["variant"] == f"avatar-{variant}"
        assert (report["sp"], report["tp"]) == expected_parallel
        assert (report["seed"], report["area"], report["quality"]) == (
            42,
            "512",
            "default",
        )
        assert (
            report["resident"],
            report["community_resident"],
            report["encode_mode"],
        ) == (False, False, "default")
        assert report["lossless_fusions"] == (arm == "optimized")
        assert report["moe_weight_prepack"] == (
            "all" if (variant, arm) == ("pro", "optimized") else "off"
        )
        environments.append(
            tuple(
                report[field]
                for field in ("gpu", "torch", "logical_cpus", "text_device")
            )
        )

        runs = report["runs"]
        assert [run["phase"] for run in runs] == ["first", "warm", "warm", "warm"]
        assert all(run["frames"] == 241 for run in runs)
        with (directory / "run-1.mp4").open("rb") as media:
            assert hashlib.file_digest(media, "sha256").hexdigest() == runs[1]["sha256"]

        streams = json.loads((directory / "ffprobe.json").read_text())["streams"]
        video = next(stream for stream in streams if stream["codec_type"] == "video")
        audio = next(stream for stream in streams if stream["codec_type"] == "audio")
        assert video["codec_name"] == "h264" and audio["codec_name"] == "aac"
        assert video["avg_frame_rate"] == "24/1" and int(video["nb_frames"]) == 241
        assert int(audio["sample_rate"]) == 48_000
        assert video["start_time"] == audio["start_time"] == "0.000000"
        assert abs(float(audio["duration"]) - float(video["duration"])) < 1 / 24

        maximum_by_gpu = {}
        with (root / f"{variant}-{arm}-memory.csv").open() as samples:
            for _, gpu, mib in list(csv.reader(samples, skipinitialspace=True))[1:]:
                maximum_by_gpu[gpu] = max(maximum_by_gpu.get(gpu, 0), int(mib))
        assert len(maximum_by_gpu) == 4

        times = [run["wall_s"] for run in runs[1:]]
        paired[arm] = {
            "startup_s": report["startup_s"],
            "first_request_s": runs[0]["wall_s"],
            "warm_latency_s": times,
            "p50_warm_s": statistics.median(times),
            "p100_warm_s": max(times),
            "median_warm_fps": statistics.median(
                run["generated_fps"] for run in runs[1:]
            ),
            "sampled_peak_mib_by_gpu": list(maximum_by_gpu.values()),
            "resolution": [video["width"], video["height"]],
            "video_duration_s": float(video["duration"]),
            "audio_duration_s": float(audio["duration"]),
            "decoded_sha256": [run["decoded_sha256"] for run in runs],
            "mp4_sha256": [run["sha256"] for run in runs],
        }
    baseline, optimized = paired.values()
    assert environments[0] == environments[1]
    assert baseline["resolution"] == optimized["resolution"]
    assert baseline["decoded_sha256"] == optimized["decoded_sha256"]
    rows.append(
        {
            "variant": variant,
            **paired,
            "decoded_media_equal": True,
            "all_mp4_bytes_equal": baseline["mp4_sha256"] == optimized["mp4_sha256"],
            "warm_fps_delta_pct": 100
            * (optimized["median_warm_fps"] / baseline["median_warm_fps"] - 1),
        }
    )
print(json.dumps(rows, indent=2))
