# MAGI-2 request examples

[Start a server](README.md#choose-a-server-configuration) and wait for
[HTTP 200](MAGI-2-CUDA.md#check-the-server). In a second terminal on
the host, use Bash with curl 7.76+, jq and FFmpeg. Keep the server running
until the MP4 downloads.

## Request modes

Each example submits one job to `POST /v1/videos`. Run it in the directory
containing the listed inputs. Save the job file until the [download](#poll-and-download)
finishes. Repeating the example overwrites that file.

| Request | Files for the first example | Saved job |
| --- | --- | --- |
| [Text](#text) | None | `t2va.job.json` |
| [First frame](#first-frame) | `first.jpeg` | `i2va_first.job.json` |
| [Image ref](#image-ref) | `first.jpeg` | `ref_image.job.json` |
| [Audio ref](#audio-ref) | `sound.wav` | `ref_audio.job.json` |
| [Video ref](#video-ref) | `clip.mp4` | `ref_video.job.json` |
| [Mixed refs](#mixed-refs) | `style.jpeg`, `clip.mp4`, `sound.wav` | `ref_video_mixed.job.json` |
| [Edit](#edit) (experimental) | `clip.mp4`, [`quadrant.json` and `keep.json`](#local-editing-requirements) | `edit_video.job.json` |

Use your own media or [prepare sample files](#prepare-example-files).
**First frame** locks the opening image. **Image ref** guides appearance
and leaves the first frame free. On Intel GPU D-series and MTT S5000,
only **Text** has been validated.

The [interactive recipe](../../README.md#open-the-interactive-recipe) offers
**cURL** and **Bench** for each mode. [Set up the benchmark helpers](#benchmark-the-selected-mode)
before using **Bench** with media. Expand the examples below for variations.

## Text

Generate a video from a text prompt alone.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Wind moves the branches in a blue forest. Leaves rustle and a bird calls.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -o t2va.job.json &&
jq -er '.id' t2va.job.json
```

### Poll and download

The POST request returns before generation finishes. Pass the job file to
`magi2_download`. For the text example, use `t2va.job.json`. You can resume
polling while the same server is running. When the job completes, the
helper prints the server time and downloads `<job-id>.mp4`.

```bash
magi2_download() {
  local url=http://localhost:8000/v1/videos id job
  id=$(jq -er '.id' "$1") || return 1
  while true; do
    job=$(curl -sS --noproxy localhost --fail-with-body "$url/$id") || {
      printf '%s\n' "$job" >&2
      return 1
    }
    case $(jq -r '.status' <<< "$job") in
      queued|in_progress) sleep 5 ;;
      completed)
        jq '{id, inference_time_s, num_frames, fps}' <<< "$job"
        curl -fsS --noproxy localhost "$url/$id/content" -o "$id.mp4"
        return ;;
      *) printf '%s\n' "$job" >&2; return 1 ;;
    esac
  done
}
```

Run the following in the same Bash shell for **Text**. For another mode,
replace the filename with the [job file for that request](#request-modes).

```bash
job_file=t2va.job.json
magi2_download "$job_file"
```

### Check the output

Keep `job_file` set to the file passed to `magi2_download`. For the
four-second examples, expect 102 frames at 25 fps (4.08 seconds),
1280×720 video and 44.1 kHz stereo audio.

```bash
id=$(jq -er '.id' "$job_file") &&
ffprobe -v error -count_frames \
  -show_entries stream=codec_name,width,height,r_frame_rate,nb_read_frames,sample_rate,channels \
  -of json "$id.mp4"
```

### Text variations

<details>
<summary>Use a structured caption</summary>

Send the JSON caption as literal text. The bundled caption spans ten
seconds and illustrates the format. For the four-second commands below,
[prepare a four-second caption](MAGI-2-B300.md#write-the-prompt-with-the-official-harness)
and save it as `caption.json`.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  --form-string "prompt=$(cat caption.json)" \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -o caption.job.json &&
jq -er '.id' caption.job.json
```

**Bench** · [Setup](#benchmark-the-selected-mode)

```bash
python3 "${OMNI_ROOT:-.}/benchmarks/diffusion/diffusion_benchmark_serving.py" \
  --model /models/MAGI-2 \
  --host localhost \
  --port 8000 \
  --endpoint /v1/videos \
  --dataset random \
  --task t2v \
  --num-prompts 3 \
  --max-concurrency 1 \
  --warmup-requests 1 \
  --warmup-concurrency 1 \
  --warmup-num-inference-steps 16 \
  --seed 42 \
  --video-job-timeout 7200 \
  --random-request-config "$(jq -cn --rawfile text caption.json '[{width:1280,height:720,prompt:($text|rtrimstr("\n")),num_inference_steps:16,num_frames:102,fps:25,weight:1}]')" \
  --extra-body '{"seconds":4,"num_frames":102}'
```

</details>

## First frame

Lock an image as the opening frame. In this example, the locked image uses
image index `0` without taking a `ref_N` slot. See [Mixed refs](#mixed-refs)
to combine a locked first frame with video or audio.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=The camera moves slowly toward the clearing. Leaves rustle overhead.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@first.jpeg' \
  -F 'extra_params={"first_frame":0}' \
  -o i2va_first.job.json &&
jq -er '.id' i2va_first.job.json
```

<details>
<summary>Add a second image to guide composition</summary>

Lock the opening image and use a second image to guide the ending. The last frame is not locked.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Begin in the forest. Finish with the composition of ref_1 and a soft ticking sound.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@first.jpeg' \
  -F 'input_references=@style.jpeg' \
  -F 'extra_params={"first_frame":0,"reference_groups":[{"image":1}]}' \
  -o first_ref.job.json &&
jq -er '.id' first_ref.job.json
```

**Bench** · [Setup](#benchmark-the-selected-mode)

```bash
python3 "${OMNI_ROOT:-.}/benchmarks/diffusion/diffusion_benchmark_serving.py" \
  --model /models/MAGI-2 \
  --host localhost \
  --port 8000 \
  --endpoint /v1/videos \
  --dataset custom \
  --dataset-path "$(magi2_case 'Begin in the forest. Finish with the composition of ref_1 and a soft ticking sound.' first.jpeg style.jpeg)" \
  --task ti2v \
  --num-prompts 3 \
  --max-concurrency 1 \
  --warmup-requests 1 \
  --warmup-concurrency 1 \
  --warmup-num-inference-steps 16 \
  --seed 42 \
  --video-job-timeout 7200 \
  --width 1280 \
  --height 720 \
  --num-inference-steps 16 \
  --extra-body '{"seconds":4,"fps":25,"num_frames":102,"extra_params":"{\"first_frame\":0,\"reference_groups\":[{\"image\":1}]}"}'
```

</details>

## Image ref

Guide style from an image without locking the first frame.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=A paper diorama borrows the forest colors of ref_1. A breeze moves the paper leaves.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@first.jpeg' \
  -F 'extra_params={"first_frame":false,"reference_groups":[{"image":0}]}' \
  -o ref_image.job.json &&
jq -er '.id' ref_image.job.json
```

<details>
<summary>Use two images</summary>

Combine two images as separate references.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Build the forest from ref_1 in the clay style of ref_2. Footsteps echo.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@first.jpeg' \
  -F 'input_references=@style.jpeg' \
  -F 'extra_params={"first_frame":false,"reference_groups":[{"image":0},{"image":1}]}' \
  -o ref_images.job.json &&
jq -er '.id' ref_images.job.json
```

**Bench** · [Setup](#benchmark-the-selected-mode)

```bash
python3 "${OMNI_ROOT:-.}/benchmarks/diffusion/diffusion_benchmark_serving.py" \
  --model /models/MAGI-2 \
  --host localhost \
  --port 8000 \
  --endpoint /v1/videos \
  --dataset custom \
  --dataset-path "$(magi2_case 'Build the forest from ref_1 in the clay style of ref_2. Footsteps echo.' first.jpeg style.jpeg)" \
  --task ti2v \
  --num-prompts 3 \
  --max-concurrency 1 \
  --warmup-requests 1 \
  --warmup-concurrency 1 \
  --warmup-num-inference-steps 16 \
  --seed 42 \
  --video-job-timeout 7200 \
  --width 1280 \
  --height 720 \
  --num-inference-steps 16 \
  --extra-body '{"seconds":4,"fps":25,"num_frames":102,"extra_params":"{\"first_frame\":false,\"reference_groups\":[{\"image\":0},{\"image\":1}]}"}'
```

</details>

## Audio ref

Use a sound clip to guide the scene and its soundtrack.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Dew falls from a leaf in time with the sound in ref_1.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@sound.wav' \
  -F 'extra_params={"first_frame":false,"reference_groups":[{"audio":0}]}' \
  -o ref_audio.job.json &&
jq -er '.id' ref_audio.job.json
```

<details>
<summary>Use two sound clips</summary>

Use two independent sounds in the order named in the prompt.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Begin with the sound of ref_1 in a forest, then transition to the sound of ref_2.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@ambience.wav' \
  -F 'input_references=@sound.wav' \
  -F 'extra_params={"first_frame":false,"reference_groups":[{"audio":0},{"audio":1}]}' \
  -o ref_audios.job.json &&
jq -er '.id' ref_audios.job.json
```

**Bench** · [Setup](#benchmark-the-selected-mode)

```bash
python3 "${OMNI_ROOT:-.}/benchmarks/diffusion/diffusion_benchmark_serving.py" \
  --model /models/MAGI-2 \
  --host localhost \
  --port 8000 \
  --endpoint /v1/videos \
  --dataset custom \
  --dataset-path "$(magi2_case 'Begin with the sound of ref_1 in a forest, then transition to the sound of ref_2.' ambience.wav sound.wav)" \
  --task t2v \
  --num-prompts 3 \
  --max-concurrency 1 \
  --warmup-requests 1 \
  --warmup-concurrency 1 \
  --warmup-num-inference-steps 16 \
  --seed 42 \
  --video-job-timeout 7200 \
  --width 1280 \
  --height 720 \
  --num-inference-steps 16 \
  --extra-body '{"seconds":4,"fps":25,"num_frames":102,"extra_params":"{\"first_frame\":false,\"reference_groups\":[{\"audio\":0},{\"audio\":1}]}"}'
```

</details>

## Video ref

This example follows motion from the video and ignores its audio. Pairing
the video with an embedded or external track uses one `ref_N` slot. For
an independent audio clip, use [Mixed refs](#mixed-refs).

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Follow the camera movement of ref_1 through a snowy park. Add soft wind.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@clip.mp4' \
  -F 'extra_params={"first_frame":false,"reference_groups":[{"video":0}]}' \
  -o ref_video.job.json &&
jq -er '.id' ref_video.job.json
```

<details>
<summary>Use the embedded soundtrack</summary>

Use the embedded soundtrack if present. Both streams form one reference.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Recreate the movement and sounds of ref_1 as a stop-motion scene.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@clip.mp4' \
  -F 'extra_params={"first_frame":false,"reference_groups":[{"video":0,"audio":"track"}]}' \
  -o ref_video_track.job.json &&
jq -er '.id' ref_video_track.job.json
```

**Bench** · [Setup](#benchmark-the-selected-mode)

```bash
python3 "${OMNI_ROOT:-.}/benchmarks/diffusion/diffusion_benchmark_serving.py" \
  --model /models/MAGI-2 \
  --host localhost \
  --port 8000 \
  --endpoint /v1/videos \
  --dataset custom \
  --dataset-path "$(magi2_case 'Recreate the movement and sounds of ref_1 as a stop-motion scene.' clip.mp4)" \
  --task v2v \
  --num-prompts 3 \
  --max-concurrency 1 \
  --warmup-requests 1 \
  --warmup-concurrency 1 \
  --warmup-num-inference-steps 16 \
  --seed 42 \
  --video-job-timeout 7200 \
  --width 1280 \
  --height 720 \
  --num-inference-steps 16 \
  --extra-body '{"seconds":4,"fps":25,"num_frames":102,"extra_params":"{\"first_frame\":false,\"reference_groups\":[{\"video\":0,\"audio\":\"track\"}]}"}'
```

</details>

<details>
<summary>Pair the video with external audio</summary>

Pair the video with a separate audio track in a single reference.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Match the motion and new soundtrack of ref_1 in a miniature woodland.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@clip.mp4' \
  -F 'input_references=@sound.wav' \
  -F 'extra_params={"first_frame":false,"reference_groups":[{"video":0,"audio":0}]}' \
  -o ref_video_audio.job.json &&
jq -er '.id' ref_video_audio.job.json
```

**Bench** · [Setup](#benchmark-the-selected-mode)

```bash
python3 "${OMNI_ROOT:-.}/benchmarks/diffusion/diffusion_benchmark_serving.py" \
  --model /models/MAGI-2 \
  --host localhost \
  --port 8000 \
  --endpoint /v1/videos \
  --dataset custom \
  --dataset-path "$(magi2_case 'Match the motion and new soundtrack of ref_1 in a miniature woodland.' clip.mp4 sound.wav)" \
  --task v2v \
  --num-prompts 3 \
  --max-concurrency 1 \
  --warmup-requests 1 \
  --warmup-concurrency 1 \
  --warmup-num-inference-steps 16 \
  --seed 42 \
  --video-job-timeout 7200 \
  --width 1280 \
  --height 720 \
  --num-inference-steps 16 \
  --extra-body '{"seconds":4,"fps":25,"num_frames":102,"extra_params":"{\"first_frame\":false,\"reference_groups\":[{\"video\":0,\"audio\":0}]}"}'
```

</details>

<details>
<summary>Use multiple videos</summary>

Order two video clips, each with its own soundtrack if present.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Transition from the landscape of ref_1 to the miniature scene in ref_2. Blend the sounds.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@clip.mp4' \
  -F 'input_references=@second.mp4' \
  -F 'extra_params={"first_frame":false,"reference_groups":[{"video":0,"audio":"track"},{"video":1,"audio":"track"}]}' \
  -o ref_videos.job.json &&
jq -er '.id' ref_videos.job.json
```

**Bench** · [Setup](#benchmark-the-selected-mode)

```bash
python3 "${OMNI_ROOT:-.}/benchmarks/diffusion/diffusion_benchmark_serving.py" \
  --model /models/MAGI-2 \
  --host localhost \
  --port 8000 \
  --endpoint /v1/videos \
  --dataset custom \
  --dataset-path "$(magi2_case 'Transition from the landscape of ref_1 to the miniature scene in ref_2. Blend the sounds.' clip.mp4 second.mp4)" \
  --task v2v \
  --num-prompts 3 \
  --max-concurrency 1 \
  --warmup-requests 1 \
  --warmup-concurrency 1 \
  --warmup-num-inference-steps 16 \
  --seed 42 \
  --video-job-timeout 7200 \
  --width 1280 \
  --height 720 \
  --num-inference-steps 16 \
  --extra-body '{"seconds":4,"fps":25,"num_frames":102,"extra_params":"{\"first_frame\":false,\"reference_groups\":[{\"video\":0,\"audio\":\"track\"},{\"video\":1,\"audio\":\"track\"}]}"}'
```

</details>

## Mixed refs

Combine a still image, motion from a video and a separate audio clip.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Use the texture of ref_1, the camera motion of ref_2 and the rhythm of ref_3.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@style.jpeg' \
  -F 'input_references=@clip.mp4' \
  -F 'input_references=@sound.wav' \
  -F 'extra_params={"first_frame":false,"reference_groups":[{"image":0},{"video":0},{"audio":0}]}' \
  -o ref_video_mixed.job.json &&
jq -er '.id' ref_video_mixed.job.json
```

<details>
<summary>Combine an image and a sound clip</summary>

Bind an image and a standalone audio clip to two prompt slots.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=The trees from ref_1 sway to the rhythm of ref_2.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@first.jpeg' \
  -F 'input_references=@sound.wav' \
  -F 'extra_params={"first_frame":false,"reference_groups":[{"image":0},{"audio":0}]}' \
  -o ref_image_audio.job.json &&
jq -er '.id' ref_image_audio.job.json
```

**Bench** · [Setup](#benchmark-the-selected-mode)

```bash
python3 "${OMNI_ROOT:-.}/benchmarks/diffusion/diffusion_benchmark_serving.py" \
  --model /models/MAGI-2 \
  --host localhost \
  --port 8000 \
  --endpoint /v1/videos \
  --dataset custom \
  --dataset-path "$(magi2_case 'The trees from ref_1 sway to the rhythm of ref_2.' first.jpeg sound.wav)" \
  --task ti2v \
  --num-prompts 3 \
  --max-concurrency 1 \
  --warmup-requests 1 \
  --warmup-concurrency 1 \
  --warmup-num-inference-steps 16 \
  --seed 42 \
  --video-job-timeout 7200 \
  --width 1280 \
  --height 720 \
  --num-inference-steps 16 \
  --extra-body '{"seconds":4,"fps":25,"num_frames":102,"extra_params":"{\"first_frame\":false,\"reference_groups\":[{\"image\":0},{\"audio\":0}]}"}'
```

</details>

<details>
<summary>Lock the opening and add image, video and audio references</summary>

Leave the locked image out of `reference_groups`. The second image becomes `ref_1`.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Start in the forest. Use the colors of ref_1, motion of ref_2 and sound of ref_3.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@first.jpeg' \
  -F 'input_references=@style.jpeg' \
  -F 'input_references=@clip.mp4' \
  -F 'input_references=@sound.wav' \
  -F 'extra_params={"first_frame":0,"reference_groups":[{"image":1},{"video":0,"audio":"track"},{"audio":0}]}' \
  -o first_mixed.job.json &&
jq -er '.id' first_mixed.job.json
```

**Bench** · [Setup](#benchmark-the-selected-mode)

```bash
python3 "${OMNI_ROOT:-.}/benchmarks/diffusion/diffusion_benchmark_serving.py" \
  --model /models/MAGI-2 \
  --host localhost \
  --port 8000 \
  --endpoint /v1/videos \
  --dataset custom \
  --dataset-path "$(magi2_case 'Start in the forest. Use the colors of ref_1, motion of ref_2 and sound of ref_3.' first.jpeg style.jpeg clip.mp4 sound.wav)" \
  --task v2v \
  --num-prompts 3 \
  --max-concurrency 1 \
  --warmup-requests 1 \
  --warmup-concurrency 1 \
  --warmup-num-inference-steps 16 \
  --seed 42 \
  --video-job-timeout 7200 \
  --width 1280 \
  --height 720 \
  --num-inference-steps 16 \
  --extra-body '{"seconds":4,"fps":25,"num_frames":102,"extra_params":"{\"first_frame\":0,\"reference_groups\":[{\"image\":1},{\"video\":0,\"audio\":\"track\"},{\"audio\":0}]}"}'
```

</details>

## Edit

All edit examples in this section are experimental.
[Prepare the masks](#local-editing-requirements) before running them.

Redraw the upper-right quadrant and keep the embedded soundtrack.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=A bright yellow paper kite floats above the forest.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'source_video=@clip.mp4;type=video/mp4' \
  -F 'video_noise_mask=@quadrant.json;type=application/json' \
  -F 'audio_noise_mask=@keep.json;type=application/json' \
  -F 'extra_params={"edit_feather_px":16}' \
  -o edit_video.job.json &&
jq -er '.id' edit_video.job.json
```

<details>
<summary>Crop a region and blend it with an alpha mask</summary>

Crop and magnify a fixed rectangle while keeping the embedded soundtrack.
The noise mask covers the crop. The alpha mask selects its center.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=A red paper lantern hangs among the branches, glowing softly.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'source_video=@clip.mp4;type=video/mp4' \
  -F 'video_noise_mask=@region.json;type=application/json' \
  -F 'audio_noise_mask=@keep.json;type=application/json' \
  -F 'extra_params={"edit_region":[704,64,416,560],"edit_feather_px":4}' \
  -o edit_region.job.json &&
jq -er '.id' edit_region.job.json
```

**Bench** · [Setup](#timing-masked-edits)

```bash
magi2_bench_edit edit_region \
  -F 'prompt=A red paper lantern hangs among the branches, glowing softly.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'source_video=@clip.mp4;type=video/mp4' \
  -F 'video_noise_mask=@region.json;type=application/json' \
  -F 'audio_noise_mask=@keep.json;type=application/json' \
  -F 'extra_params={"edit_region":[704,64,416,560],"edit_feather_px":4}'
```

</details>

<details>
<summary>Replace a video interval</summary>

Regenerate the middle frames and keep frames 0–24, frames 77–101, and the source audio.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=The wind shakes the trees, then the forest grows still again.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'source_video=@clip.mp4;type=video/mp4' \
  -F 'video_noise_mask=@frames.json;type=application/json' \
  -F 'audio_noise_mask=@keep.json;type=application/json' \
  -o edit_time.job.json &&
jq -er '.id' edit_time.job.json
```

**Bench** · [Setup](#timing-masked-edits)

```bash
magi2_bench_edit edit_time \
  -F 'prompt=The wind shakes the trees, then the forest grows still again.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'source_video=@clip.mp4;type=video/mp4' \
  -F 'video_noise_mask=@frames.json;type=application/json' \
  -F 'audio_noise_mask=@keep.json;type=application/json'
```

</details>

<details>
<summary>Replace an audio interval</summary>

Keep the video and replace only stereo hops 44–87 of the supplied audio.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=A bird calls once above the quiet wind about one second into the shot.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'source_video=@clip.mp4;type=video/mp4' \
  -F 'source_audio=@sound.wav;type=audio/wav' \
  -F 'video_noise_mask=@keep.json;type=application/json' \
  -F 'audio_noise_mask=@hops.json;type=application/json' \
  -o edit_audio.job.json &&
jq -er '.id' edit_audio.job.json
```

**Bench** · [Setup](#timing-masked-edits)

```bash
magi2_bench_edit edit_audio \
  -F 'prompt=A bird calls once above the quiet wind about one second into the shot.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'source_video=@clip.mp4;type=video/mp4' \
  -F 'source_audio=@sound.wav;type=audio/wav' \
  -F 'video_noise_mask=@keep.json;type=application/json' \
  -F 'audio_noise_mask=@hops.json;type=application/json'
```

</details>

<details>
<summary>Edit video and audio together</summary>

Redraw the upper right quadrant and change a short interval of the embedded audio.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=A blue bird appears in the upper right and chirps once.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'source_video=@clip.mp4;type=video/mp4' \
  -F 'video_noise_mask=@quadrant.json;type=application/json' \
  -F 'audio_noise_mask=@hops.json;type=application/json' \
  -o edit_av.job.json &&
jq -er '.id' edit_av.job.json
```

**Bench** · [Setup](#timing-masked-edits)

```bash
magi2_bench_edit edit_av \
  -F 'prompt=A blue bird appears in the upper right and chirps once.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'source_video=@clip.mp4;type=video/mp4' \
  -F 'video_noise_mask=@quadrant.json;type=application/json' \
  -F 'audio_noise_mask=@hops.json;type=application/json'
```

</details>

<details>
<summary>Generate a new soundtrack</summary>

Keep every source frame and generate a complete soundtrack.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Soft wind, distant footsteps and rustling leaves. No speech.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'source_video=@clip.mp4;type=video/mp4' \
  -F 'video_noise_mask=@keep.json;type=application/json' \
  -o redub.job.json &&
jq -er '.id' redub.job.json
```

**Bench** · [Setup](#timing-masked-edits)

```bash
magi2_bench_edit redub \
  -F 'prompt=Soft wind, distant footsteps and rustling leaves. No speech.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'source_video=@clip.mp4;type=video/mp4' \
  -F 'video_noise_mask=@keep.json;type=application/json'
```

</details>

<details>
<summary>Keep the supplied audio and generate video</summary>

Generate visuals with a supplied audio track preserved over its available length.

```bash
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=A tiny pendulum moves with the sound of a clock.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'source_audio=@sound.wav;type=audio/wav' \
  -F 'audio_noise_mask=@keep.json;type=application/json' \
  -o audio_lock.job.json &&
jq -er '.id' audio_lock.job.json
```

**Bench** · [Setup](#timing-masked-edits)

```bash
magi2_bench_edit audio_lock \
  -F 'prompt=A tiny pendulum moves with the sound of a clock.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'source_audio=@sound.wav;type=audio/wav' \
  -F 'audio_noise_mask=@keep.json;type=application/json'
```

</details>

## Files and masks

### Prepare example files

Skip this step for **Text**. For **First frame** or **Image ref**, a
single JPEG named `first.jpeg` is enough. You can supply your own media
for any [request mode](#request-modes).

For the bundled examples, use a vLLM-Omni checkout containing
`tests/e2e/accuracy/magi2/` and install Git LFS. From the checkout root,
prepare the files below and stay in the new working directory. For edits,
also [prepare the masks](#local-editing-requirements).

```bash
export OMNI_ROOT="$PWD"
git lfs pull --include="tests/e2e/accuracy/magi2/videos/D01.mp4,tests/e2e/accuracy/magi2/videos/D02.mp4"
samples="$PWD/tests/e2e/accuracy/magi2"
work=$(mktemp -d) && cd "$work" || exit 1
cp "$samples/inputs/sample_000.jpeg" first.jpeg
cp "$samples/inputs/sample_001.jpeg" style.jpeg
ffmpeg -nostdin -v error -i "$samples/videos/D01.mp4" -t 4.08 -c:v libx264 -c:a aac clip.mp4
ffmpeg -nostdin -v error -i "$samples/videos/D02.mp4" -t 4.08 -c:v libx264 -c:a aac second.mp4
ffmpeg -nostdin -v error -i "$samples/videos/D01.mp4" -t 4.1 -vn -ar 44100 -ac 2 ambience.wav
ffmpeg -nostdin -v error -i "$samples/videos/D02.mp4" -t 4.1 -vn -ar 44100 -ac 2 sound.wav
```

### Reference order

Use one nonempty prompt per job. File limits apply to each item.
The URL column gives the default download limit for the corresponding
URL field. The multipart column applies to repeated `input_references`.

| Input | Count and duration | Upload / file | URL / file | Handling |
| --- | --- | ---: | ---: | --- |
| Prompt | 1 required, up to 16,384 text tokens | Text field | — | Plain text or a structured caption. Visual tokens are separate. |
| First frame | 0 or 1 image | 30 MiB | 256 MiB | JPEG, PNG or WebP. A single image without a group or other media locks the opening by default. |
| Reference images | Up to 50, plus the optional first frame | 30 MiB | 256 MiB | JPEG, PNG or WebP. Set `first_frame` to `false` for one ordinary reference. |
| Reference videos | Up to 10, 2–30 s each, 60 s total | 50 MiB | 256 MiB | MP4 or MOV. Use the picture alone, the original soundtrack or a separate track. |
| Standalone audio | Up to 10 clips, 2–30 s each, 60 s total | 15 MiB | 25 MiB | WAV or MP3. Each independent sound occupies a prompt slot. |
| Video soundtracks | 0 or 1 per video, up to 10 | 15 MiB external | 25 MiB external | An embedded track needs no extra upload. Paired tracks do not count as standalone audio. |

**At most 12 files per mixed upload.** Count the first frame and each
separately uploaded file. One opening image, eight reference images,
two videos with their own soundtracks and one WAV fill all 12 slots.
Use the lower applicable limit. URL limits are configurable. Editing
sources and masks use separate fields.

#### Match files to prompt references

Index images, videos and audio clips separately, starting at 0. Use each
input exactly once. The order of `reference_groups` determines the prompt
labels (`ref_1`, `ref_2`, and so on). A locked first frame uses an image
index. Leave it out of `reference_groups`.

If you omit `reference_groups`, MAGI-2 lists the remaining images first,
then videos with their embedded audio (if present), then standalone audio
clips. The model cannot lock the last frame.

| Requested role | Field or group entry | Prompt slot |
| --- | --- | --- |
| Lock the opening | `"first_frame":0` | None |
| Second image as a reference | `{"image":1}` | One |
| Video without sound | `{"video":0}` | One |
| Video with its own track | `{"video":0,"audio":"track"}` | One, even if the clip is silent |
| Video with external audio | `{"video":0,"audio":0}` | One shared slot |
| Independent audio | `{"audio":0}` | One additional slot |

### Local editing requirements

Upload `source_video`, `source_audio`, or both with at least one UTF-8
JSON mask (up to 8 MiB per mask). A value of `0` protects the aligned
source, `1` regenerates from noise, and intermediate values allow partial
denoising. Omitting a mask generates that stream normally.

To preserve audio, set `audio_noise_mask` to zero and supply either a
video with a soundtrack or a separate `source_audio` file. Leave the first
frame unlocked when preserving video. Mask protection applies before
lossy MP4 encoding.

Create the example masks once in the directory containing the media.
A 2D mask repeats over time. A 3D mask can specify one slice per frame.
For `edit_region`, use `[left, top, width, height]` in canvas pixels and
a mask relative to the crop. Optional `alpha` controls compositing
independently of the noise strength.

The same audio mask applies to both channels. The interval example uses
`ceil(102 / 25 * 44100 / 1024) = 176` entries. Recalculate the length if
you change the duration or frame rate. See [mask shapes and alignment](../../../docs/serving/videos_api.md#magi-2-local-editing-experimental).

```bash
printf '%s\n' '0' > keep.json
printf '%s\n' '[[0,1],[0,0]]' > quadrant.json
printf '%s\n' '{"noise":1,"alpha":[[0,0,0],[0,1,0],[0,0,0]]}' > region.json
jq -cn '[range(102) | [[if . >= 25 and . < 77 then 1 else 0 end]]]' > frames.json
jq -cn '[range(176) | if . >= 44 and . < 88 then 1 else 0 end]' > hops.json
```

## Benchmarks

### Benchmark the selected mode

From the vLLM-Omni checkout root, set `export OMNI_ROOT="$PWD"` before
changing to the media directory. Run **Bench** there in the same Bash shell. Replace `/models/MAGI-2` with the served path. The standard
diffusion benchmark runs one warmup and three serial measurements through
`/v1/videos`. Its latency includes polling and downloading the MP4.

For the reference presets, install pandas alongside aiohttp, NumPy,
Pillow, requests and tqdm. Define this Bash helper once. It builds one
local JSONL row for `--dataset custom` using the API's image, video and
audio reference fields. Each field holds an ordered list of inline data
URLs. This encoding adds transfer overhead compared with the multipart
cURL example. The temporary JSONL contains the media. Remove it after use.

```bash
magi2_case() {
  python3 - "$@" <<'PY'
import base64
import json
import mimetypes
import sys
import tempfile
from pathlib import Path

references = {}
for path in map(Path, sys.argv[2:]):
    mime, _ = mimetypes.guess_type(path.name)
    kind = mime.split("/")[0]
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    item = {kind + "_url": f"data:{mime};base64,{data}"}
    references.setdefault(kind + "_reference", []).append(item)

row = {"prompt": sys.argv[1]}
row.update({name: json.dumps(items) for name, items in references.items()})
with tempfile.NamedTemporaryFile(mode="w", dir=".", suffix=".jsonl", delete=False) as dataset:
    print(json.dumps(row), file=dataset)
    print(dataset.name)
PY
}
```

For example, measure a video-only reference with `clip.mp4`.

```bash
python3 "${OMNI_ROOT:-.}/benchmarks/diffusion/diffusion_benchmark_serving.py" \
  --model /models/MAGI-2 \
  --host localhost \
  --port 8000 \
  --endpoint /v1/videos \
  --dataset custom \
  --dataset-path "$(magi2_case 'Follow the camera movement of ref_1 through a snowy park. Add soft wind.' clip.mp4)" \
  --task v2v \
  --num-prompts 3 \
  --max-concurrency 1 \
  --warmup-requests 1 \
  --warmup-concurrency 1 \
  --warmup-num-inference-steps 16 \
  --seed 42 \
  --video-job-timeout 7200 \
  --width 1280 \
  --height 720 \
  --num-inference-steps 16 \
  --extra-body '{"seconds":4,"fps":25,"num_frames":102,"extra_params":"{\"first_frame\":false,\"reference_groups\":[{\"video\":0}]}"}'
```

### Timing masked edits

The standard benchmark cannot upload edit sources and JSON masks as file
parts. Define `magi2_download` from the polling example and the helper
below in the same Bash shell. **Bench** runs one warmup followed by
three edits, saving each result.

Compare `inference_time_s` across trials 1–3. This server time includes MP4
encoding and storage but excludes client polling and download.

```bash
magi2_bench_edit() {
  local mode=$1 trial receipt
  shift
  for trial in warmup 1 2 3; do
    receipt="$mode.$trial.job.json"
    printf 'Trial %s\n' "$trial"
    curl -sS -X POST http://localhost:8000/v1/videos \
      --noproxy localhost --fail-with-body \
      "$@" \
      -o "$receipt" || return 1
    magi2_download "$receipt" || return 1
  done
}
```
