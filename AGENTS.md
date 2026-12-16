# AGENTS.md

Batch `.mp3` → CSV transcriber. Two engines: `whisper` (faster-whisper) and `pathumma` (NeMo; Whisper detects language, `th`/`en` go to Pathumma, others fall back to Whisper).

- Design decisions and their reasons: `docs/superpowers/specs/2026-09-21-batch-transcription-design.md` — read before changing behaviour, update it in the same change.
- Usage: `README.md` (Thai). CLI flags: `.venv/bin/python main.py --help`.

## Verify

```bash
.venv/bin/python test_main.py
```

Every change ends with this passing. Tests are stdlib-only and must stay runnable with plain `python` (pytest is optional, not a dependency). They fake the models: patch `transcriber.decode_audio`, `main.load_whisper`, `main.load_pathumma`. Real-model runs are manual smoke checks, e.g. `.venv/bin/python main.py -i ./audio -o <scratch>/out.csv`.

No `.venv` (e.g. a cloud session): install `faster-whisper` into a scratch venv and run the tests with it; HuggingFace downloads may be blocked there, so real-model runs are not possible.

This Mac has no NVIDIA GPU: CUDA, `--device cuda`, and `docker build` cannot be verified here — say so in the report instead of claiming them.

## Boundaries

- `transcriber.py` is the core: it returns plain values and raises. Printing, CSV, and per-file error handling live in `main.py`. Future UIs call `transcribe_file()` directly.
- `main.FIELDS` is a storage format. Resume rejects a CSV whose header differs, so changing columns breaks every existing output file — ask first.
- Runtime deps: `requirements.txt` holds only `faster-whisper`. NeMo lives in `requirements-pathumma.txt` and is imported inside `load_pathumma()` only.
- Processing is sequential by design (one model set in VRAM). Parallelism is a design change — ask first.

## Gotchas

- faster-whisper `segments` is a lazy generator: decode and OOM errors raise while joining text, so the join stays inside the per-file `try`.
- Pathumma loads via `hf_hub_download(...)` + `ASRModel.restore_from(...)`. `from_pretrained` fails for this repo on NeMo 3.0 (the repo ships a single `.nemo` archive).
- `detect_language()` gets `vad_filter=vad`, matching the whisper engine; without it, leading ring tones/silence drop confidence on real calls.
- Pathumma full attention is O(n²) memory: files over `LONG_AUDIO_SEC` switch to local attention per call and switch back in `finally`. Removing this lets one long call swap the machine to a halt.
- Pathumma on CUDA runs under `torch.autocast` (bf16, else fp16), chosen from `model.device`. `torch` is imported inside that branch only: it ships with NeMo, not `requirements.txt`.
- `detect_language()` gets only the first `LANG_DETECT_SEC` of audio (it reads ~30 s of speech; VAD over a whole call is wasted). Duration and transcription still use the whole file.
- A hard kill (OS/Docker OOM, `Killed`, segfault) writes no row for the file in progress, so resume restarts on it and can die again. Only Python exceptions become `error` rows. There is no per-file timeout.
- With `--language` forced, `probability` is written empty on purpose (Whisper reports a meaningless 1.0).
- Docker: arguments after the image name replace the whole default `CMD`, so a pathumma run passes every flag.
- `.dockerignore` is an allowlist: a new file the `Dockerfile` copies must be added there too. README keeps Windows (PowerShell `${PWD}`) and Linux (`$(pwd)`) variants of each `docker run`; edit both.

## Workspace

- Remote is a **public** GitHub repo. Audio and CSV transcripts are private call recordings: `.gitignore` excludes them — keep it that way, and check `git status` before every commit.
- `audio/` holds the user's real recordings; `smoke/`, `output/` hold test inputs/outputs. Keep them; put scratch output elsewhere.
- Models cache in `~/.cache/huggingface` (Whisper `small` ~480 MB, Pathumma ~460 MB).
