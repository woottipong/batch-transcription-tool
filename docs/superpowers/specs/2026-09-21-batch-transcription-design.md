# Batch MP3 Transcription Tool — Design (v1)

Date: 2026-09-21
Status: Implemented (v1) — ปรับล่าสุด 2026-09-26

## Goal

CLI ที่ถอดเสียงไฟล์ `.mp3` ทั้ง directory แล้วเขียนผลเป็น CSV (UTF-8 with BOM) รองรับ 2 engine:

- `whisper` (default) — `faster-whisper` ทำทั้งตรวจภาษาและถอดเสียง
- `pathumma` — `nectec/Pathumma-stt-th-fastconformer-rnnt-large` (NVIDIA NeMo) ถอดไฟล์ไทย/อังกฤษ; Whisper ยังใช้ตรวจภาษา และถอดไฟล์ภาษาอื่น

ใช้ได้ทั้ง Mac (dev: `small` / CPU / int8) และ GPU server ผ่าน Docker (prod: `large-v3` / CUDA / float16 — `large-v3` ภาษาไทยแม่นกว่า `large-v3-turbo`)

## Files

```text
main.py                   CLI: argparse, scan, resume, model loading, CSV writing, progress, summary
transcriber.py            core: transcribe_file() — ไม่มี print, ไม่รู้จัก CSV
test_main.py              stdlib-only test (fake models) — รันได้ทั้ง `python test_main.py` และ `pytest`
requirements.txt          faster-whisper>=1.1,<2
requirements-pathumma.txt -r requirements.txt + nemo_toolkit[asr]>=2.0
Dockerfile                production image (GPU, ทั้ง 2 engine)
README.md                 คำสั่งรันบน Mac และ Docker + attribution ของ Pathumma (CC-BY-4.0)
```

ต่างจาก spec ต้นฉบับ (ข้อ 16): ไม่มี `config.py` (default อยู่ใน argparse), ไม่มี `exporter.py` (CSV ~10 บรรทัด มีผู้เรียกคนเดียวคือ `main.py`), ไม่มี `input/`/`output/.gitkeep` (`main.py` สร้าง output dir เอง)

## Core — `transcriber.py`

```python
from faster_whisper import decode_audio

PATHUMMA_LANGS = {"th", "en"}
SAMPLE_RATE = 16000
LONG_AUDIO_SEC = 300   # Pathumma: ยาวกว่านี้ใช้ local attention
LANG_DETECT_SEC = 120  # ส่งให้ detect_language() แค่ช่วงต้นไฟล์

def transcribe_file(whisper, path, language=None, vad=True, pathumma=None) -> dict:
    audio = decode_audio(str(path), sampling_rate=SAMPLE_RATE)  # decode ครั้งเดียว ใช้กับทั้ง 2 model
    duration = round(len(audio) / SAMPLE_RATE, 2)

    if pathumma is None:
        segments, info = whisper.transcribe(audio, language=language, vad_filter=vad)
        text = " ".join(s.text.strip() for s in segments)  # lazy generator: decode/OOM errors surface here
        lang, prob, engine = info.language, info.language_probability, "whisper"
    else:
        if language:
            lang, prob = language, None
        else:
            lang, prob, _ = whisper.detect_language(audio[:LANG_DETECT_SEC * SAMPLE_RATE], vad_filter=vad)
        if lang in PATHUMMA_LANGS:
            text, engine = pathumma_transcribe(pathumma, audio), "pathumma"
        else:
            segments, _ = whisper.transcribe(audio, language=lang, vad_filter=vad)
            text, engine = " ".join(s.text.strip() for s in segments), "whisper"

    return {
        "detected_lang": lang,
        "probability": None if language else round(prob, 4),
        "is_english": lang == "en",
        "duration": duration,
        "engine": engine,
        "transcription": text,
    }
```

`pathumma_transcribe(model, audio) -> str` เรียก `model.transcribe([audio], verbose=False)` แล้วดึงข้อความจากผลลัพธ์ตัวแรก (NeMo 2.x คืน `Hypothesis` ที่มี `.text`; รูปแบบผลลัพธ์ต่างกันตามเวอร์ชัน — ต้องยืนยันตอน implement)

- ไฟล์ยาวกว่า `LONG_AUDIO_SEC` (300 วินาที) สลับเป็น local attention (`rel_pos_local_attn`, `[128, 128]`) เฉพาะไฟล์นั้น แล้วสลับกลับเป็น `rel_pos` ใน `finally` — full attention ใช้หน่วยความจำกำลังสองตามความยาว (ไฟล์ 11.6 นาทีกิน swap 19 GB บน CPU); ไฟล์สั้นคง full attention เพราะแม่นกว่า
- เรียกด้วย `verbose=False` — ไม่แสดง progress bar ของ NeMo ทุกไฟล์ (console มี progress ต่อไฟล์ของ `main.py` อยู่แล้ว)
- บน CUDA ครอบด้วย `torch.autocast` เป็น bf16 (ถ้า GPU รองรับ) ไม่งั้น fp16 — เร็วขึ้นราว 2 เท่าและใช้ VRAM น้อยลง; NeMo ปิด autocast ใน mel preprocessor เอง (STFT ยังเป็น fp32); GPU ที่ไม่รองรับ bf16 (ก่อน Ampere เช่น T4) NeMo คำนวณ attention เป็น fp32 เอง (`avoid_float16_autocast_context`) — หน่วยความจำส่วน attention ที่โตแบบกำลังสองจึงไม่ลดลง อย่าอาศัย autocast ในการขยับ `LONG_AUDIO_SEC`; ตัดสินจาก `model.device` ไม่เพิ่ม parameter ให้ `transcribe_file()`; `torch` import ใน branch นี้เท่านั้น (มากับ NeMo) — บน CPU รัน fp32 เหมือนเดิม; ยังไม่ได้ยืนยันความแม่นบน GPU จริง

- ไม่จับ exception — ผู้เรียก (CLI หรือ UI ในอนาคต) ตัดสินใจเอง
- คืน type จริง (`bool`, `float`, `None`); การแปลงเป็นข้อความ CSV เป็นหน้าที่ของ `main.py`
- เมื่อบังคับภาษา (`--language th`): `detected_lang` = ภาษาที่บังคับ, `probability` = `None`; กับ engine pathumma จะไม่เรียก `detect_language()` และ route ตามภาษาที่บังคับ
- `detect_language()` ใช้ ~30 วินาทีแรก และใช้ VAD ตาม `--vad` เหมือน engine whisper — ไม่งั้นเสียงเรียก/ความเงียบช่วงต้นทำให้ confidence ต่ำกว่า (ยืนยันกับไฟล์จริง: 0.76 → 0.90)
- ส่งให้ `detect_language()` แค่ `LANG_DETECT_SEC` (120 วินาที) แรก — Whisper ใช้เสียงพูดแค่ ~30 วินาทีอยู่แล้ว การรัน VAD ทั้งไฟล์ยาวเป็นงานเปล่า; 120 วินาทีเผื่อเสียงรอสายช่วงต้น ถ้าเสียงพูดเริ่มหลัง 120 วินาที ภาษาที่ตรวจได้จะไม่มีความหมาย (เหมือนไฟล์เงียบ); `duration` และการถอดเสียงยังใช้ทั้งไฟล์
- `duration` คำนวณจากความยาว audio ที่ decode ได้ — ความหมายเดียวกันทั้ง 2 engine
- พารามิเตอร์อื่นของ `transcribe()` ใช้ default ของ library (เช่น `beam_size=5`)

## Model loading — `main.py`

- Whisper โหลดเสมอ: `WhisperModel(args.model, device=..., compute_type=...)` — `--model` รับได้ทั้งชื่อ model และ local path
- `--engine pathumma` → import NeMo แบบ lazy (เฉพาะตอนใช้) แล้วโหลด
  `hf_hub_download("nectec/Pathumma-stt-th-fastconformer-rnnt-large", "pathumma-stt-th-fastconformer-rnnt-large.nemo")` แล้ว `ASRModel.restore_from(path, map_location=device).eval()` — `from_pretrained` ใช้ไม่ได้กับ repo นี้บน NeMo 3.0 (repo มีแค่ไฟล์ `.nemo` ไม่ใช่ snapshot ที่แตกไฟล์แล้ว)
- ไม่ได้ติดตั้ง NeMo แต่เลือก `--engine pathumma` → exit 1 พร้อมข้อความให้ `pip install -r requirements-pathumma.txt`
- โหลดทั้งคู่ครั้งเดียวต่อ batch; โหลดไม่สำเร็จ = fatal (exit 1)
- `--compute-type` มีผลกับ Whisper เท่านั้น; Pathumma โหลดเป็น fp32 และใช้ autocast bf16/fp16 ตอนถอดบน CUDA (ดู Core)

## CLI — `main.py`

| Flag | Default | หมายเหตุ |
|---|---|---|
| `-i`, `--input` | (required) | directory |
| `-o`, `--output` | (required) | path ไฟล์ CSV |
| `--engine` | `whisper` | choices: `whisper`, `pathumma` |
| `--model` | `small` | Whisper model (ถอดเสียง หรือตรวจภาษา + fallback เมื่อใช้ pathumma); ไม่จำกัด choices |
| `--device` | `cpu` | choices: `cpu`, `cuda` — ใช้กับทั้ง 2 model |
| `--compute-type` | `int8` | Whisper เท่านั้น |
| `--language` | `auto` | `auto` → ส่ง `None` ให้ core |
| `--vad` / `--no-vad` | เปิด | Whisper เท่านั้น (ทั้งถอดเสียงและตรวจภาษา) |

Default คือ dev profile; production ส่ง flag เอง (หรือใช้ CMD ใน Docker image)

### Flow

1. **Scan** — `sorted(p for p in input.iterdir() if p.is_file() and p.suffix.lower() == ".mp3")`
   ไม่ recursive. ถ้า directory ไม่มี หรือไม่พบไฟล์ → exit 1 พร้อมข้อความ
2. **Resume** — ถ้า output มีอยู่แล้ว อ่านด้วย `utf-8-sig`:
   - header ไม่ตรง 9 คอลัมน์ → exit 1 โดยไม่แตะไฟล์ (กันเขียนทับ CSV อื่น)
   - เก็บแถว `status == success` ไว้; แถว `error` ถูกทิ้งเพื่อทำใหม่
   - ไฟล์ที่ต้องทำ = ไฟล์ที่ scan ได้ ลบ ไฟล์ที่ success แล้ว
   - resume ไม่สนใจว่ารอบก่อนใช้ engine อะไร — แถว success เดิมคงไว้ตามเดิม (ดูได้จากคอลัมน์ `engine`)
3. **ไม่มีงานเหลือ** → พิมพ์ `Nothing to do` แล้วจบ (exit 0) โดยไม่โหลด model
4. **Load model(s) ครั้งเดียว** — ล้มเหลว → exit 1
5. **Process** — สร้าง parent dir ของ output, เปิด CSV โหมด `w` encoding `utf-8-sig`, เขียน header + แถว success เดิม
   แล้ววนทีละไฟล์ (sequential): เขียนแถว + `flush()` ทันทีหลังแต่ละไฟล์
   - `try/except Exception` ต่อไฟล์ → แถว `status=error` + ข้อความใน `error`, พิมพ์ `[ERROR] <name>: <msg>` ไป stderr
   - Ctrl+C: แถวที่ flush แล้วยังอยู่ รันซ้ำเพื่อทำต่อ
   - `# ponytail:` ตอน resume ไฟล์ถูกเขียนใหม่ทั้งไฟล์ — ถ้าล่มในช่วงสั้น ๆ ก่อนเขียนแถวเดิมกลับ ผลรอบก่อนหาย; อัปเกรดเป็น temp file + `os.replace` ถ้าจำเป็น
6. **Summary** แล้ว exit: 0 ถ้าทุกไฟล์ success, 1 ถ้ามีไฟล์ error

### Console output

```text
Engine: pathumma
Model: large-v3
Device: cuda

Found 20 files (5 already done)

[1/15] audio_006.mp3
Language: th (0.9984)
Duration: 310.52 sec
Engine: pathumma
Status: Success

Completed

Total: 20
Success: 19
Error: 1
Skipped: 5

Output:
./output/result.csv
```

(`Skipped` = ไฟล์ที่ success จากรอบก่อน และนับรวมใน `Success`/`Total` ด้วย)

## CSV

- Encoding: UTF-8 with BOM (`utf-8-sig`), เขียนด้วย `csv.DictWriter`
- Header (9 คอลัมน์ — เพิ่ม `engine` และ `error` จาก spec ต้นฉบับ):

```csv
file_name,status,detected_lang,probability,is_english,duration,engine,transcription,error
meeting01.mp3,success,th,0.9984,false,315.24,pathumma,"สวัสดีครับ ...",
meeting02.mp3,success,ja,0.9712,false,128.72,whisper,"本日は...",
audio_002.mp3,error,,,,,,,"Failed to decode audio"
```

| Field | Format |
|---|---|
| `file_name` | ชื่อไฟล์ (ไม่มี path) |
| `status` | `success` / `error` |
| `probability` | ทศนิยม 4 ตำแหน่ง; ว่างเมื่อบังคับภาษา |
| `is_english` | `true` / `false` ตัวพิมพ์เล็ก |
| `duration` | วินาที ทศนิยม 2 ตำแหน่ง |
| `engine` | `whisper` / `pathumma` — model ที่ถอดแถวนี้จริง; ว่างเมื่อ error |
| `transcription` | ข้อความเต็ม; ว่างได้ถ้าไม่พบเสียงพูด (ยังเป็น `success`) |
| `error` | ข้อความ exception; ว่างเมื่อ success |

ลำดับแถว: ตอน resume แถว success เดิมอยู่บน ตามด้วยแถวใหม่ — ไม่รับประกันเรียงตามชื่อ

## Docker (production)

```dockerfile
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv python3-dev build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /venv
ENV PATH=/venv/bin:$PATH
WORKDIR /app
COPY requirements.txt requirements-pathumma.txt ./
# PyPI's Linux torch wheels target CUDA 13 (driver >= 580); match the base image's CUDA 12.6 instead
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126
RUN pip install --no-cache-dir -r requirements-pathumma.txt
COPY main.py transcriber.py ./
ENTRYPOINT ["python", "main.py"]
CMD ["--input", "/data/input", "--output", "/data/output/result.csv", \
     "--model", "large-v3", "--device", "cuda", "--compute-type", "float16"]
```

```bash
docker run --rm --gpus all \
  -v $(pwd)/model_cache:/root/.cache/huggingface \
  -v $(pwd)/audio_files:/data/input \
  -v $(pwd)/results:/data/output \
  batch-transcriber -i /data/input -o /data/output/result.csv \
  --engine pathumma --model large-v3 --device cuda --compute-type float16
```

- image เดียวรองรับทั้ง 2 engine; CMD default = whisper production
- ติดตั้ง torch จาก index `cu126` ก่อน NeMo — wheel บน PyPI เป็น CUDA 13 ต้องใช้ driver ≥ 580
- base image มี cuDNN 9 ในตัว (faster-whisper ≥1.1 / CTranslate2 ≥4.5 ต้องการ CUDA 12 + cuDNN 9)
- Ubuntu 24.04 มี Python 3.12 (ผ่านเงื่อนไข 3.11+) — ไม่ใช้ deadsnakes
- `python3-dev` + `build-essential` เผื่อ dependency ของ NeMo ที่ต้อง compile — ตัดออกได้ถ้า build ผ่านโดยไม่ต้องใช้
- ไม่ติดตั้ง ffmpeg — audio decode ผ่าน PyAV ใน faster-whisper
- model cache (Whisper + Pathumma จาก HuggingFace) เป็น bind mount บน host — ดาวน์โหลดครั้งเดียว
- ขนาด image ประมาณ 10 GB (torch + NeMo; ค่าประมาณ ยืนยันหลัง build)
- **ก่อน deploy ครั้งแรก:** รัน `nvidia-smi` บน host ยืนยัน driver รองรับ CUDA 12.x และติดตั้ง NVIDIA Container Toolkit แล้ว

## Mac (development)

รันแบบ native ไม่ใช้ Docker (Docker บน Mac ไม่มี GPU และ CTranslate2 ไม่รองรับ Metal)

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt            # whisper engine
uv pip install -r requirements-pathumma.txt   # เพิ่มเมื่อต้องการทดสอบ pathumma (CPU)
python main.py -i ./input -o ./output/result.csv
```

## Testing

`test_main.py` — stdlib เท่านั้น (`tempfile`, `unittest.mock.patch`, `assert`) ต้องให้ `main.py` มี `main(argv) -> int`
patch `transcriber.decode_audio` ให้คืน list ความยาว 16000 และแทนที่ model loader ใน `main.py` ด้วย fake model (ไม่โหลด Whisper/NeMo จริง)

1. **Batch + resume (whisper)** — input มี 3 ไฟล์ (fake model ให้ไฟล์กลาง raise):
   - ไฟล์ที่ 3 ยังถูกประมวลผล, exit code 1
   - CSV มี BOM, `is_english` เป็น `true`/`false`, probability 4 ตำแหน่ง, ข้อความไทยอ่านกลับได้ครบ, แถว error มีข้อความใน `error`
   - รันซ้ำ (fake model ไม่ raise แล้ว) → เรียก transcribe เฉพาะไฟล์ที่เคย error, exit 0, ไม่มีแถวซ้ำ
2. **Routing (pathumma)** — fake `detect_language` คืน `th` สำหรับไฟล์หนึ่ง และ `ja` อีกไฟล์ → คอลัมน์ `engine` เป็น `pathumma` / `whisper` ตามลำดับ และ fake Pathumma ถูกเรียกเฉพาะไฟล์ `th`
3. **Header ไม่ตรง** — output เป็น CSV อื่น → exit 1, ไฟล์ไม่ถูกแก้ไข
4. **บังคับภาษา** — `--language th` → `probability` ว่าง
5. **Local attention** — ไฟล์ยาวกว่า `LONG_AUDIO_SEC` สลับ attention แล้วสลับกลับ แม้ transcribe จะ raise
6. **ตรวจภาษาจากช่วงต้น** — `detect_language()` ได้แค่ `LANG_DETECT_SEC` แรก แต่ `duration` ยังเป็นความยาวเต็ม
7. **Autocast** — fake `torch` ใน `sys.modules`: CUDA ใช้ bf16 (หรือ fp16 ถ้าไม่รองรับ), CPU ไม่ใช้ autocast

`Audio` (fake decoded audio) เป็น list ที่ slice แล้วยังคงชื่อไฟล์ — fake model ใช้ชื่อไฟล์ตัดสินผลลัพธ์

Smoke test ด้วยมือบน Mac:
- whisper: model `small` จริง กับ MP3 ไทย 1, อังกฤษ 1, ไฟล์เสีย 1 (text เปลี่ยนนามสกุลเป็น `.mp3`), ไฟล์เงียบ 1 (ถ้ามี) — เปิดผลใน Excel ตรวจภาษาไทย
- pathumma: MP3 ไทยสั้น ๆ 1 ไฟล์บน CPU — ยืนยันว่า NeMo รับ numpy array และรูปแบบผลลัพธ์ที่ `pathumma_transcribe` ดึงข้อความถูกต้อง

GPU/Docker ทดสอบบน server จริงเท่านั้น (เครื่อง dev ไม่มี NVIDIA GPU) — รวมถึงทดสอบไฟล์ที่ยาวที่สุดในชุดข้อมูลจริงกับ Pathumma เพื่อดู VRAM

## Known limitations

- Excel จำกัด 32,767 ตัวอักษรต่อ cell — transcription ไฟล์ยาว (~1 ชม.) อาจถูกตัดเมื่อเปิดใน Excel (ไฟล์ CSV เองถูกต้อง)
- Whisper ตรวจภาษาจากเสียงพูด ~30 วินาทีแรกภายใน `LANG_DETECT_SEC` — เสียงพูดที่เริ่มหลัง 120 วินาทีจะได้ภาษาที่ไม่มีความหมาย; ไฟล์ที่ขึ้นต้นด้วยภาษาอื่นอาจถูกระบุผิด และถูก route ไปผิด engine
- ไฟล์ที่ไม่มีเสียงพูดอาจได้ `detected_lang` ที่ไม่มีความหมาย
- ครั้งแรกดาวน์โหลด model จาก HuggingFace — server ที่ไม่มีอินเทอร์เน็ตใช้ `--model /path/to/model` (Whisper); Pathumma ต้องมี model ใน cache ล่วงหน้า
- Pathumma ไฟล์ยาวไม่เกิน `LONG_AUDIO_SEC` ยังใช้ full attention — ถ้าหน่วยความจำไม่พอ: GPU OOM → แถว `error` (batch ไม่ล้ม); แต่ถ้า OS/Docker ฆ่า process (`Killed`, exit 137) จะไม่มีแถวของไฟล์นั้น และรันต่อจะเริ่มที่ไฟล์เดิมแล้วตายซ้ำ — ดูเหมือน "ค้างที่ไฟล์เดิม"; แก้ด้วยเพิ่ม RAM/ลด `LONG_AUDIO_SEC` หรือย้ายไฟล์นั้นออก
- ไม่มี timeout ต่อไฟล์ — ถ้า native code (CUDA/FFmpeg) ค้าง ทั้ง batch รอ; ทำได้ต้องแยก process ต่อไฟล์ (design change)
- engine whisper ไม่แสดงความคืบหน้าระหว่างถอดไฟล์ — `large-v3` บน CPU กับไฟล์ยาวอาจเงียบนานจนดูเหมือนค้าง
- `--engine pathumma` โหลด 2 model พร้อมกัน — ใช้ VRAM มากกว่า engine whisper
- NeMo บน Mac (CPU) ติดตั้งได้ยากกว่าและช้า — ใช้เพื่อยืนยัน flow เท่านั้น

## Out of scope (v1)

Streamlit UI, format อื่นนอกจาก MP3, parallel processing, SRT/WebVTT/JSON/timestamp, `BAKE_MODEL`, Docker build สำหรับ CPU, แยก Whisper model สำหรับตรวจภาษากับถอดเสียง, chunking สำหรับไฟล์ยาวของ Pathumma
