# How LocalClip works

LocalClip cuts a long talking video into short captioned vertical clips on your own machine. The video never leaves the computer.

![LocalClip architecture](architecture.svg)

The diagram is generated with [Archify](https://github.com/tt-a1i/archify) from [architecture.archify.json](architecture.archify.json). Every box cites the source lines it describes, pinned to one commit.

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
