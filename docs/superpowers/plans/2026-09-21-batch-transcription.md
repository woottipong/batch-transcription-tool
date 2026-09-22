# Batch MP3 Transcription Tool Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** CLI that transcribes every `.mp3` in a directory with faster-whisper (or Pathumma for Thai/English) and writes a resumable UTF-8-BOM CSV.

**Architecture:** `transcriber.py` holds one print-free core function `transcribe_file()` that decodes audio once and routes it to Whisper or Pathumma. `main.py` owns the CLI: scan, resume from an existing CSV, load models once, write + flush one row per file, print progress and summary. `test_main.py` drives `main.main(argv)` end-to-end with fake models.

**Tech Stack:** Python 3.11 (Mac, via `uv`) / 3.12 (Docker, Ubuntu 24.04), faster-whisper ≥1.1, NVIDIA NeMo ≥2.0 (Pathumma only), stdlib `csv`/`argparse`, Docker on `nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04`.

**Spec:** `docs/superpowers/specs/2026-09-21-batch-transcription-design.md`

## Global Constraints

- Python 3.11+.
- Runtime dependency for whisper engine: `faster-whisper>=1.1,<2` only. No pandas, no tqdm.
- Pathumma dependency: `nemo_toolkit[asr]>=2.0`, in `requirements-pathumma.txt`, imported lazily only when `--engine pathumma`.
- Tests use stdlib only (`tempfile`, `unittest.mock`, `assert`); must run with `python test_main.py` (pytest optional, not a dependency).
- CSV: encoding `utf-8-sig`, header exactly `file_name,status,detected_lang,probability,is_english,duration,engine,transcription,error`.
- `probability` 4 decimals (empty when `--language` is forced); `duration` 2 decimals; `is_english` lowercase `true`/`false`.
- CLI defaults: `--engine whisper --model small --device cpu --compute-type int8 --language auto --vad`.
- Pathumma model id: `nectec/Pathumma-stt-th-fastconformer-rnnt-large`; routed languages: `th`, `en`.
- Exit code: 0 all success (or nothing to do), 1 any file error or fatal error.
- **No git operations.** The directory is not a git repository; do not `git init` or commit unless the user asks.

## File Structure

| File | Responsibility |
|---|---|
| `requirements.txt` | whisper engine runtime deps |
| `requirements-pathumma.txt` | adds NeMo on top of `requirements.txt` |
| `transcriber.py` | `transcribe_file()`, `pathumma_transcribe()` — no printing, no CSV |
| `main.py` | CLI, scan, resume, model loading, CSV, progress, summary |
| `test_main.py` | end-to-end tests with fake models |
| `Dockerfile` | GPU production image with both engines |
| `README.md` | Mac + Docker usage, Pathumma attribution |

---

### Task 1: Whisper engine end-to-end (core + CLI + batch/error/resume)

**Files:**
- Create: `requirements.txt`, `transcriber.py`, `main.py`, `test_main.py`

**Interfaces:**
- Produces:
  - `transcriber.SAMPLE_RATE = 16000`
  - `transcriber.transcribe_file(whisper, path, language=None, vad=True, pathumma=None) -> dict` with keys `detected_lang: str`, `probability: float | None`, `is_english: bool`, `duration: float`, `engine: str`, `transcription: str`
  - `transcriber.decode_audio` (re-exported name from faster_whisper; tests patch it)
  - `main.FIELDS: list[str]`, `main.main(argv=None) -> int`, `main.load_whisper(args)`, `main.load_pathumma(device)` (Task 1 stub raises; Task 2 implements)

- [ ] **Step 1: Create the environment**

`requirements.txt`:
```text
faster-whisper>=1.1,<2
```

Run:
```bash
cd /Users/iwoody/Workspace/labs/batch-transcription-tool
uv venv --python 3.11
uv pip install -r requirements.txt
.venv/bin/python -c "import faster_whisper; print(faster_whisper.__version__)"
```
Expected: a version `1.1.x` or `1.2.x` printed.

- [ ] **Step 2: Write the failing tests**

`test_main.py`:
```python
import csv
import io
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import main
import transcriber


class Audio(list):
    """Fake decoded audio: 2 s of silence tagged with its file name."""

    def __init__(self, path):
        super().__init__([0.0] * transcriber.SAMPLE_RATE * 2)
        self.name = Path(path).name


class FakeWhisper:
    def __init__(self, langs, fail=()):
        self.langs, self.fail, self.calls = langs, set(fail), []

    def transcribe(self, audio, language=None, vad_filter=True):
        self.calls.append(audio.name)
        if audio.name in self.fail:
            raise RuntimeError("Failed to decode audio")
        info = SimpleNamespace(language=language or self.langs[audio.name], language_probability=0.99837)
        return [SimpleNamespace(text=" สวัสดี "), SimpleNamespace(text="ครับ")], info

    def detect_language(self, audio):
        return self.langs[audio.name], 0.99837, []


class FakePathumma:
    def __init__(self):
        self.calls = []

    def transcribe(self, audios):
        self.calls.append(audios[0].name)
        return [SimpleNamespace(text="ภาษาไทย")]


def make_input(tmp, names):
    (tmp / "in").mkdir()
    for name in names:
        (tmp / "in" / name).write_bytes(b"")


def run(tmp, whisper, pathumma=None, extra=(), out="r.csv"):
    argv = ["-i", str(tmp / "in"), "-o", str(tmp / "out" / out), *extra]
    with patch.object(transcriber, "decode_audio", side_effect=lambda p, sampling_rate: Audio(p)), \
         patch.object(main, "load_whisper", return_value=whisper), \
         patch.object(main, "load_pathumma", return_value=pathumma), \
         redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return main.main(argv)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_batch_and_resume():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        make_input(tmp, ["a.mp3", "b.MP3", "c.mp3", "notes.txt"])
        langs = {"a.mp3": "th", "b.MP3": "en", "c.mp3": "th"}
        out = tmp / "out" / "r.csv"

        w = FakeWhisper(langs, fail={"b.MP3"})
        assert run(tmp, w) == 1
        assert w.calls == ["a.mp3", "b.MP3", "c.mp3"]  # batch continues past the error
        assert out.read_bytes().startswith(b"\xef\xbb\xbf")
        rows = read_rows(out)
        assert [r["status"] for r in rows] == ["success", "error", "success"]
        assert rows[0] == {
            "file_name": "a.mp3", "status": "success", "detected_lang": "th",
            "probability": "0.9984", "is_english": "false", "duration": "2.00",
            "engine": "whisper", "transcription": "สวัสดี ครับ", "error": "",
        }
        assert rows[1]["error"] == "Failed to decode audio"
        assert rows[1]["engine"] == ""

        w2 = FakeWhisper(langs)
        assert run(tmp, w2) == 0
        assert w2.calls == ["b.MP3"]  # only the failed file is redone
        rows = read_rows(out)
        assert sorted(r["file_name"] for r in rows) == ["a.mp3", "b.MP3", "c.mp3"]
        assert all(r["status"] == "success" for r in rows)
        assert rows[-1]["is_english"] == "true"

        w3 = FakeWhisper(langs)
        assert run(tmp, w3) == 0  # nothing to do
        assert w3.calls == []


def test_forced_language_has_no_probability():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        make_input(tmp, ["a.mp3"])
        assert run(tmp, FakeWhisper({"a.mp3": "en"}), extra=["--language", "th"]) == 0
        row = read_rows(tmp / "out" / "r.csv")[0]
        assert row["detected_lang"] == "th"
        assert row["probability"] == ""


def test_header_mismatch_leaves_file_untouched():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        make_input(tmp, ["a.mp3"])
        out = tmp / "out" / "r.csv"
        out.parent.mkdir()
        out.write_text("a,b\n1,2\n", encoding="utf-8")
        before = out.read_bytes()
        assert run(tmp, FakeWhisper({"a.mp3": "th"})) == 1
        assert out.read_bytes() == before


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `.venv/bin/python test_main.py`
Expected: `ModuleNotFoundError: No module named 'main'`

- [ ] **Step 4: Write `transcriber.py` (whisper path only)**

```python
from faster_whisper import decode_audio

SAMPLE_RATE = 16000


def _whisper_text(whisper, audio, language, vad):
    segments, info = whisper.transcribe(audio, language=language, vad_filter=vad)
    # segments is a lazy generator: decode/OOM errors surface during this join
    return " ".join(s.text.strip() for s in segments), info


def transcribe_file(whisper, path, language=None, vad=True, pathumma=None) -> dict:
    audio = decode_audio(str(path), sampling_rate=SAMPLE_RATE)
    text, info = _whisper_text(whisper, audio, language, vad)
    return {
        "detected_lang": info.language,
        "probability": None if language else round(info.language_probability, 4),
        "is_english": info.language == "en",
        "duration": round(len(audio) / SAMPLE_RATE, 2),
        "engine": "whisper",
        "transcription": text,
    }
```

- [ ] **Step 5: Write `main.py`**

```python
import argparse
import csv
import sys
from pathlib import Path

import transcriber

FIELDS = ["file_name", "status", "detected_lang", "probability", "is_english",
          "duration", "engine", "transcription", "error"]


def parse_args(argv):
    p = argparse.ArgumentParser(description="Batch-transcribe .mp3 files to CSV")
    p.add_argument("-i", "--input", required=True, type=Path, help="directory of .mp3 files")
    p.add_argument("-o", "--output", required=True, type=Path, help="CSV path")
    p.add_argument("--engine", choices=["whisper", "pathumma"], default="whisper")
    p.add_argument("--model", default="small", help="Whisper model name or local path")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--compute-type", default="int8", help="Whisper only")
    p.add_argument("--language", default="auto", help="'auto' or a language code, e.g. th")
    p.add_argument("--vad", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args(argv)


def load_whisper(args):
    from faster_whisper import WhisperModel
    return WhisperModel(args.model, device=args.device, compute_type=args.compute_type)


def load_pathumma(device):
    raise NotImplementedError("pathumma engine")  # implemented in Task 2


def read_done(output):
    """Successful rows from a previous run; failed rows are dropped so they get redone."""
    if not output.exists():
        return []
    with output.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"{output} exists with a different header; refusing to overwrite")
        return [row for row in reader if row["status"] == "success"]


def to_row(name, result):
    prob = result["probability"]
    return {
        "file_name": name,
        "status": "success",
        "detected_lang": result["detected_lang"],
        "probability": "" if prob is None else f"{prob:.4f}",
        "is_english": str(result["is_english"]).lower(),
        "duration": f"{result['duration']:.2f}",
        "engine": result["engine"],
        "transcription": result["transcription"],
        "error": "",
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.input.is_dir():
        print(f"[FATAL] Input directory not found: {args.input}", file=sys.stderr)
        return 1
    files = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() == ".mp3")
    if not files:
        print(f"[FATAL] No .mp3 files in {args.input}", file=sys.stderr)
        return 1
    try:
        done = read_done(args.output)
    except ValueError as e:
        print(f"[FATAL] {e}", file=sys.stderr)
        return 1
    done_names = {row["file_name"] for row in done}
    todo = [p for p in files if p.name not in done_names]
    skipped = len(files) - len(todo)

    print(f"Engine: {args.engine}\nModel: {args.model}\nDevice: {args.device}\n")
    print(f"Found {len(files)} files ({skipped} already done)\n")
    if not todo:
        print("Nothing to do")
        return 0

    language = None if args.language == "auto" else args.language
    try:
        whisper = load_whisper(args)
        pathumma = load_pathumma(args.device) if args.engine == "pathumma" else None
    except Exception as e:
        print(f"[FATAL] Failed to load model: {e}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    # ponytail: rewrites the whole CSV on resume; a crash before old rows are re-flushed loses them.
    # Upgrade to temp file + os.replace if that window matters.
    with args.output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(done)
        f.flush()
        for n, path in enumerate(todo, 1):
            print(f"[{n}/{len(todo)}] {path.name}")
            try:
                result = transcriber.transcribe_file(whisper, path, language, args.vad, pathumma)
            except Exception as e:
                errors += 1
                msg = str(e) or type(e).__name__
                writer.writerow({"file_name": path.name, "status": "error", "error": msg})
                print(f"[ERROR] {path.name}: {msg}", file=sys.stderr)
                print("Status: Error\n")
            else:
                row = to_row(path.name, result)
                writer.writerow(row)
                prob = f" ({row['probability']})" if row["probability"] else ""
                print(f"Language: {row['detected_lang']}{prob}\n"
                      f"Duration: {row['duration']} sec\n"
                      f"Engine: {row['engine']}\n"
                      f"Status: Success\n")
            f.flush()

    print(f"Completed\n\nTotal: {len(files)}\nSuccess: {len(files) - errors}\n"
          f"Error: {errors}\nSkipped: {skipped}\n\nOutput:\n{args.output}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `.venv/bin/python test_main.py`
Expected:
```text
ok test_batch_and_resume
ok test_forced_language_has_no_probability
ok test_header_mismatch_leaves_file_untouched
```

- [ ] **Step 7: Check CLI help and fatal paths**

Run:
```bash
.venv/bin/python main.py --help
.venv/bin/python main.py -i ./does-not-exist -o /tmp/x.csv; echo "exit=$?"
```
Expected: help lists all flags incl. `--vad, --no-vad`; second command prints `[FATAL] Input directory not found` and `exit=1`.

---

### Task 2: Pathumma engine + language routing

**Files:**
- Create: `requirements-pathumma.txt`
- Modify: `transcriber.py` (add routing), `main.py` (replace `load_pathumma` stub), `test_main.py` (add routing test)

**Interfaces:**
- Consumes: Task 1 `transcribe_file`, `_whisper_text`, `main.load_pathumma(device)`, test helpers `FakeWhisper`, `FakePathumma`, `run`, `read_rows`, `make_input`
- Produces: `transcriber.PATHUMMA_LANGS = {"th", "en"}`, `transcriber.pathumma_transcribe(model, audio) -> str`, `main.PATHUMMA_MODEL`

- [ ] **Step 1: Write the failing test** — append to `test_main.py` above the `if __name__` block:

```python
def test_pathumma_routes_th_en_and_falls_back_to_whisper():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        make_input(tmp, ["ja.mp3", "th.mp3"])
        w, pt = FakeWhisper({"ja.mp3": "ja", "th.mp3": "th"}), FakePathumma()
        assert run(tmp, w, pt, extra=["--engine", "pathumma"]) == 0
        rows = {r["file_name"]: r for r in read_rows(tmp / "out" / "r.csv")}
        assert rows["th.mp3"]["engine"] == "pathumma"
        assert rows["th.mp3"]["transcription"] == "ภาษาไทย"
        assert rows["th.mp3"]["probability"] == "0.9984"
        assert rows["ja.mp3"]["engine"] == "whisper"
        assert rows["ja.mp3"]["detected_lang"] == "ja"
        assert pt.calls == ["th.mp3"]
        assert w.calls == ["ja.mp3"]  # whisper only transcribes the fallback file
```

- [ ] **Step 2: Run tests to verify the new one fails**

Run: `.venv/bin/python test_main.py`
Expected: first three `ok`, then `AssertionError` in `test_pathumma_routes_th_en_and_falls_back_to_whisper` (current code uses whisper for everything).

- [ ] **Step 3: Replace `transcribe_file` in `transcriber.py` and add routing**

Final `transcriber.py`:
```python
from faster_whisper import decode_audio

SAMPLE_RATE = 16000
PATHUMMA_LANGS = {"th", "en"}


def _whisper_text(whisper, audio, language, vad):
    segments, info = whisper.transcribe(audio, language=language, vad_filter=vad)
    # segments is a lazy generator: decode/OOM errors surface during this join
    return " ".join(s.text.strip() for s in segments), info


def pathumma_transcribe(model, audio) -> str:
    result = model.transcribe([audio])[0]
    return getattr(result, "text", result)  # NeMo returns Hypothesis objects or plain strings by version


def transcribe_file(whisper, path, language=None, vad=True, pathumma=None) -> dict:
    audio = decode_audio(str(path), sampling_rate=SAMPLE_RATE)  # decoded once, shared by both models
    if pathumma is None:
        text, info = _whisper_text(whisper, audio, language, vad)
        lang, prob, engine = info.language, info.language_probability, "whisper"
    else:
        if language:
            lang, prob = language, None
        else:
            lang, prob, _ = whisper.detect_language(audio)
        if lang in PATHUMMA_LANGS:
            text, engine = pathumma_transcribe(pathumma, audio), "pathumma"
        else:
            text, _ = _whisper_text(whisper, audio, lang, vad)
            engine = "whisper"
    return {
        "detected_lang": lang,
        "probability": None if language else round(prob, 4),
        "is_english": lang == "en",
        "duration": round(len(audio) / SAMPLE_RATE, 2),
        "engine": engine,
        "transcription": text,
    }
```

- [ ] **Step 4: Replace the `load_pathumma` stub in `main.py`**

Add below `FIELDS`:
```python
PATHUMMA_MODEL = "nectec/Pathumma-stt-th-fastconformer-rnnt-large"
```

Replace the stub:
```python
def load_pathumma(device):
    try:
        import nemo.collections.asr as nemo_asr
    except ImportError:
        raise RuntimeError("NeMo is not installed: pip install -r requirements-pathumma.txt") from None
    return nemo_asr.models.ASRModel.from_pretrained(PATHUMMA_MODEL).to(device).eval()
```

`requirements-pathumma.txt`:
```text
-r requirements.txt
nemo_toolkit[asr]>=2.0
```

- [ ] **Step 5: Run tests to verify all pass**

Run: `.venv/bin/python test_main.py`
Expected: four `ok ...` lines.

- [ ] **Step 6: Check the missing-NeMo message**

Run (NeMo not installed yet):
```bash
mkdir -p /tmp/bt-in && cp /dev/null /tmp/bt-in/x.mp3
.venv/bin/python main.py -i /tmp/bt-in -o /tmp/bt-out.csv --engine pathumma; echo "exit=$?"
```
Expected: `[FATAL] Failed to load model: NeMo is not installed: pip install -r requirements-pathumma.txt`, `exit=1`, and `/tmp/bt-out.csv` not created. (This downloads Whisper `small` ~480 MB on first run.)

---

### Task 3: Whisper smoke test with real audio (Mac)

**Files:** none changed unless a defect is found (fix in `transcriber.py`/`main.py`, re-run Task 1–2 tests).

- [ ] **Step 1: Prepare inputs**

Put in `./smoke/`: one Thai `.mp3`, one English `.mp3` (ask the user for real files if none are available), plus a broken file:
```bash
mkdir -p smoke && echo "not audio" > smoke/broken.mp3
ffmpeg -f lavfi -i anullsrc=r=16000:cl=mono -t 5 -q:a 9 smoke/silent.mp3 -y -loglevel error
```

- [ ] **Step 2: Run**

```bash
.venv/bin/python main.py -i ./smoke -o ./smoke-out/result.csv; echo "exit=$?"
```
Expected: 4 files processed; `broken.mp3` → `[ERROR] broken.mp3: ...` on stderr and `Status: Error`; `exit=1`; summary `Total: 4`, `Error: 1`.

- [ ] **Step 3: Inspect CSV**

```bash
head -c 3 smoke-out/result.csv | xxd
.venv/bin/python -c "import csv; [print(r) for r in csv.DictReader(open('smoke-out/result.csv', encoding='utf-8-sig'))]"
```
Expected: first bytes `efbb bf`; Thai row `detected_lang=th`, English row `is_english=true`; note what `silent.mp3` gets for `detected_lang`/`transcription` and report it to the user (spec known limitation).

- [ ] **Step 4: Resume check**

```bash
rm smoke/broken.mp3
.venv/bin/python main.py -i ./smoke -o ./smoke-out/result.csv; echo "exit=$?"
```
Expected: `Found 3 files (3 already done)`, `Nothing to do`, `exit=0`. The old `broken.mp3` error row is gone only after a run that rewrites the file — acceptable.

- [ ] **Step 5: Ask the user to open `smoke-out/result.csv` in Excel** and confirm Thai renders correctly.

---

### Task 4: Pathumma smoke test (Mac CPU) — verify NeMo API assumptions

**Files:** possibly `transcriber.py` (`pathumma_transcribe` only), `requirements-pathumma.txt` (version pin only).

- [ ] **Step 1: Install NeMo**

```bash
uv pip install -r requirements-pathumma.txt
.venv/bin/python -c "import nemo, torch; print(nemo.__version__, torch.__version__)"
```
Expected: versions print. If install fails on macOS, STOP and report the error to the user (do not try alternate install routes without approval).

- [ ] **Step 2: Verify numpy input and output shape directly**

```bash
.venv/bin/python - <<'EOF'
import nemo.collections.asr as nemo_asr
from faster_whisper import decode_audio
m = nemo_asr.models.ASRModel.from_pretrained("nectec/Pathumma-stt-th-fastconformer-rnnt-large").to("cpu").eval()
audio = decode_audio("smoke/<thai-file>.mp3", sampling_rate=16000)
out = m.transcribe([audio])
print(type(out), type(out[0]), repr(out[0])[:300])
EOF
```
Expected: `out[0]` is a `Hypothesis` with `.text` or a `str`. If `out` is a tuple (older RNNT API returning `(best, all)`), change `pathumma_transcribe` to handle it:
```python
def pathumma_transcribe(model, audio) -> str:
    result = model.transcribe([audio])
    if isinstance(result, tuple):  # older NeMo RNNT API: (best_hypotheses, all_hypotheses)
        result = result[0]
    result = result[0]
    return getattr(result, "text", result)
```
If numpy input is rejected, STOP and report to the user (fallback would be writing a temp WAV — a design change).

- [ ] **Step 3: End-to-end run**

```bash
.venv/bin/python main.py -i ./smoke -o ./smoke-out/pathumma.csv --engine pathumma; echo "exit=$?"
```
Expected: Thai and English rows have `engine=pathumma` with plausible text; `exit=0`.

- [ ] **Step 4: Re-run unit tests**

Run: `.venv/bin/python test_main.py`
Expected: four `ok ...` lines.

---

### Task 5: Dockerfile + README

**Files:**
- Create: `Dockerfile`, `README.md`

- [ ] **Step 1: Write `Dockerfile`**

```dockerfile
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv python3-dev build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /venv
ENV PATH=/venv/bin:$PATH
WORKDIR /app
COPY requirements.txt requirements-pathumma.txt ./
RUN pip install --no-cache-dir -r requirements-pathumma.txt
COPY main.py transcriber.py ./
ENTRYPOINT ["python", "main.py"]
CMD ["--input", "/data/input", "--output", "/data/output/result.csv", \
     "--model", "large-v3-turbo", "--device", "cuda", "--compute-type", "float16"]
```

- [ ] **Step 2: Write `README.md`**

````markdown
# Batch MP3 Transcriber

Transcribes every `.mp3` in a directory to a UTF-8 (BOM) CSV that opens cleanly in Excel.
Re-running with the same `--output` skips files that already succeeded and retries failed ones.

## Mac (development)

```bash
uv venv --python 3.11
uv pip install -r requirements.txt            # whisper engine
uv pip install -r requirements-pathumma.txt   # optional: pathumma engine
.venv/bin/python main.py -i ./input -o ./output/result.csv
```

Defaults: `--engine whisper --model small --device cpu --compute-type int8 --language auto --vad`.

## GPU server (Docker)

Requires an NVIDIA driver supporting CUDA 12.x (`nvidia-smi`) and the NVIDIA Container Toolkit.

```bash
docker build -t batch-transcriber .

docker run --rm --gpus all \
  -v $(pwd)/model_cache:/root/.cache/huggingface \
  -v $(pwd)/audio_files:/data/input \
  -v $(pwd)/results:/data/output \
  batch-transcriber                     # whisper, large-v3-turbo, cuda, float16

docker run --rm --gpus all \
  -v $(pwd)/model_cache:/root/.cache/huggingface \
  -v $(pwd)/audio_files:/data/input \
  -v $(pwd)/results:/data/output \
  batch-transcriber -i /data/input -o /data/output/result.csv \
  --engine pathumma --model large-v3-turbo --device cuda --compute-type float16
```

## Engines

- `whisper` — faster-whisper detects language and transcribes.
- `pathumma` — Whisper detects language; Thai/English files are transcribed by Pathumma, others by Whisper. The `engine` column records which one was used.

## CSV columns

`file_name,status,detected_lang,probability,is_english,duration,engine,transcription,error`

`probability` is empty when `--language` is forced. Exit code is 1 if any file failed.

## Attribution

The `pathumma` engine uses [nectec/Pathumma-stt-th-fastconformer-rnnt-large](https://huggingface.co/nectec/Pathumma-stt-th-fastconformer-rnnt-large) by NECTEC, licensed under CC-BY-4.0.
````

- [ ] **Step 3: Verify**

Run: `.venv/bin/python test_main.py && .venv/bin/python main.py --help`
Expected: four `ok ...` lines, then help output. Docker build is NOT run locally (amd64 CUDA image, ~10 GB, no NVIDIA GPU on the Mac) — state this in the completion report.

---

### Task 6: GPU server verification (user runs on the server)

**Files:** none. Hand this checklist to the user; fix defects they report.

- [ ] `nvidia-smi` shows a driver with CUDA ≥ 12.6 support
- [ ] `docker run --rm --gpus all nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04 nvidia-smi` works (Container Toolkit OK)
- [ ] `docker build -t batch-transcriber .` succeeds; record image size (`docker images batch-transcriber`)
- [ ] Whisper run on 3–5 real files succeeds with `--device cuda`
- [ ] Pathumma run on the **longest** real file in the dataset succeeds (VRAM check). If it fails with CUDA OOM, apply the spec's upgrade: in `load_pathumma`, call `model.change_attention_model("rel_pos_local_attn", [128, 128])` before returning

---

## Completion

After Task 5: inspect every file against the spec, remove `smoke/`, `smoke-out/`, `/tmp/bt-in`, `/tmp/bt-out.csv` (ask the user before deleting `smoke/` if it contains their audio), and report exact verification commands run and their results.
