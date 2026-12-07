# kodros-localclip

Cuts a long talking video into short captioned clips on your own machine. It transcribes the audio, picks the strongest moments, follows the speaker's face for a vertical crop, burns in word-by-word captions and evens out the loudness. Your video never leaves the computer.

## Hardware and on-prem

- Linux with `ffmpeg`, Python 3.11 or newer. An NVIDIA GPU is optional but speeds it up. On an RTX 4080 (16 GB), the author measured about 1 GiB of VRAM for Whisper `small` and about 380 MiB for the NVENC encode. Without CUDA it falls back to CPU Whisper and `libx264`, which is slower.
- Moment picking can use a local language model through any OpenAI-compatible endpoint (llama.cpp server, vLLM, Ollama and similar). The VRAM that costs is whatever model you serve. A Llama, Gemma or gpt-oss model works the same way. The author's own runs used a DeepSeek model, which is of non-US origin. With `--no-llm` it picks by heuristics alone and needs no model server.
- The web editor binds `127.0.0.1`, rejects foreign Host and Origin headers and loads nothing from a CDN. The only outbound calls are to the model URL you set (default `http://127.0.0.1:8080/v1`) and an optional local speech service. The one exception is the first run: faster-whisper downloads the Whisper weights from Hugging Face. Set `HF_HUB_OFFLINE=1` once they are cached.

## How it works

A long video goes in; short captioned clips and a manifest come out, all on your machine.

```mermaid
flowchart LR
  subgraph b0["Your machine"]
    editor["Web editor<br/>127.0.0.1:8871, plain JS, no CDN"]
    pipeline["Pipeline<br/>analyze, then export"]
    asr["Transcribe<br/>local speech service, else faster-whisper"]
    pick["Pick moments<br/>score 20 to 60 s windows, top 12 to the model"]
    crop["Smart crop<br/>OpenCV face track, smoothed keyframes"]
    render["Render<br/>ffmpeg: captions, loudnorm, NVENC or x264"]
    gpu["GPU guard<br/>stays off the GPU while listed apps run"]
    out[("Clips and manifest<br/>clipNN.mp4 plus manifest.json")]
  end
  video["Long talking video<br/>file on disk or browser upload"]
  llm["Your model server<br/>OpenAI-compatible, optional"]
  video -->|"upload or path"| editor
  editor ==>|"one job at a time"| pipeline
  pipeline ==>|"audio"| asr
  asr ==>|"words with times"| pick
  pick -.->|"top 12 windows"| llm
  pick ==>|"clip specs"| crop
  crop ==>|"crop plan"| render
  gpu -->|"allow NVENC or fall back"| render
  render ==>|"write"| out
```

1. **Start a job.** The CLI or the web editor on `127.0.0.1:8871`. One job at a time.
2. **Transcribe.** A local speech service if one answers, else `faster-whisper`. Every word gets a start and end time.
3. **Pick.** Score every 20 to 60 second window that starts and ends on a sentence. The top 12 go to your model server, which returns the clips with a title and a reason. Bad answers fall back to the heuristic score.
4. **Crop.** OpenCV follows the largest frontal face and turns the track into smooth crop keyframes.
5. **Render.** One ffmpeg pass: crop, word-by-word captions, `loudnorm`, NVENC when the GPU is free, `libx264` otherwise.
6. **Manifest.** Each export writes `clipNN.mp4` plus `manifest.json` with timestamps, transcript, crop mode, loudness, encoder and who chose the clip.

Walkthrough with source paths: [docs/architecture.md](docs/architecture.md).

## Stack

Python 3.11, faster-whisper, OpenCV (headless, below version 5), NumPy, a standard-library web server with a plain JS editor, `ffmpeg` with libass for captions.

## Build and run

```bash
git clone https://github.com/thefiredev-cloud/kodros-localclip.git
cd kodros-localclip
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[gpu,test]'          # drop ,gpu on a machine without CUDA
python -m pytest -q                   # 57 tests, no models or services needed
localclip make talk.mp4 --count 3 --aspect 9:16
localclip serve                       # web editor on http://127.0.0.1:8871
```

Set the model server with `LOCALCLIP_LLM_URL` and `LOCALCLIP_LLM_MODEL`. [BUILD.md](BUILD.md) has every command, setting and the pipeline stages.

## Limits

- No speaker diarization. Face tracking follows the largest frontal face.
- Caption style is fixed. A custom end card is CLI only.
- No B-roll, templates, scheduling or posting to social accounts.
- One job runs at a time. Set `LOCALCLIP_GPU_BLOCK` to a comma-separated list of process names (for example `blender,comfyui`) and LocalClip stays off the GPU while any of them runs. It is empty by default, so nothing is blocked.

## License

Copyright 2026 Tanner Osterkamp. All rights reserved. See [LICENSE](LICENSE). The source is public to read; ask before reuse.
