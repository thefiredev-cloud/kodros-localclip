# How LocalClip works

LocalClip cuts a long talking video into short captioned vertical clips on your own machine. The video never leaves the computer.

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

## 1. One job at a time

`localclip make` on the CLI or the web editor on `127.0.0.1:8871` starts a job. The editor binds loopback only, rejects foreign `Host` and `Origin` headers and loads nothing from a CDN.

Source: `localclip/cli.py`, `localclip/server.py`.

## 2. Transcribe with word times

`transcribe.py` probes a local speech service first and uses it when it answers. Otherwise `faster-whisper` runs on CUDA, or on the CPU without it. The result is every word with its start and end time.

Source: `localclip/transcribe.py`.

## 3. Pick the strongest moments

`select.py` builds every 20 to 60 second window that starts and ends on a sentence boundary and scores it. The top 12 diverse windows go to your OpenAI-compatible model server, which returns the final clips with a title and a reason. A missing or invalid answer falls back to the heuristic score. `--no-llm` skips the model entirely.

Source: `localclip/select.py`, `localclip/llm.py`, `localclip/pipeline.py` (`analyze`).

## 4. Follow the face

`crop.py` samples frames at 2 fps, finds the largest frontal face with OpenCV, smooths the track and turns it into ffmpeg crop keyframes for the vertical frame.

Source: `localclip/crop.py`.

## 5. Render and even out the sound

`render.py` measures loudness in a first pass, then builds one ffmpeg filtergraph: crop, word-by-word captions through libass, `loudnorm`. Encoding uses NVENC when the GPU is free, `libx264` otherwise. A GPU guard keeps LocalClip off the GPU while any process you list is running.

Source: `localclip/render.py`, `localclip/captions.py`, `localclip/gpu.py`.

## 6. Clips you can audit

Every export writes `clipNN.mp4` and a `manifest.json` with timestamps, transcript, crop mode, loudness, encoder and which picker chose each clip.

Source: `localclip/pipeline.py` (`export_clips`).
