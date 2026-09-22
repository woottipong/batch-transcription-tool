import argparse
import csv
import sys
from pathlib import Path

import transcriber

FIELDS = ["file_name", "status", "detected_lang", "probability", "is_english",
          "duration", "engine", "transcription", "error"]
PATHUMMA_REPO = "nectec/Pathumma-stt-th-fastconformer-rnnt-large"
PATHUMMA_FILE = "pathumma-stt-th-fastconformer-rnnt-large.nemo"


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
    try:
        import nemo.collections.asr as nemo_asr
    except ImportError:
        raise RuntimeError("NeMo is not installed: pip install -r requirements-pathumma.txt") from None
    from huggingface_hub import hf_hub_download
    # from_pretrained expects an extracted snapshot; this repo ships a single .nemo archive
    path = hf_hub_download(PATHUMMA_REPO, PATHUMMA_FILE)
    return nemo_asr.models.ASRModel.restore_from(path, map_location=device).eval()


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
