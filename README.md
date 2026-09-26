# Batch MP3 Transcriber

ถอดเสียงไฟล์ `.mp3` ทุกไฟล์ในโฟลเดอร์ แล้วบันทึกผลเป็นไฟล์ CSV ที่เปิดใน Excel ได้ภาษาไทยไม่เพี้ยน (UTF-8 with BOM)

- ประมวลผลทีละไฟล์ ถ้าไฟล์ไหนพัง จะบันทึกเป็นแถว `error` แล้วทำไฟล์ถัดไปต่อ
- บันทึกผลลง CSV ทันทีหลังทำเสร็จแต่ละไฟล์ ถ้าหยุดกลางทาง (Ctrl+C, ไฟดับ) งานที่เสร็จแล้วไม่หาย
- รันซ้ำด้วย `-o` ไฟล์เดิม จะข้ามไฟล์ที่สำเร็จแล้ว และทำเฉพาะไฟล์ที่ยังไม่ได้ทำหรือเคย error

## เลือก engine

เลือกได้ทีละรอบด้วย `--engine` (ไม่ใส่ = `whisper`)

| `--engine` | ใครถอดเสียง | เหมาะกับ |
|---|---|---|
| `whisper` | Whisper ถอดทุกไฟล์ | ไฟล์หลายภาษา, ติดตั้งง่าย |
| `pathumma` | Whisper ตรวจภาษาก่อน → ไฟล์ไทย/อังกฤษให้ Pathumma ถอด, ภาษาอื่นให้ Whisper ถอด | ไฟล์ภาษาไทยเป็นหลัก (แม่นกว่าสำหรับภาษาไทย) |

คอลัมน์ `engine` ใน CSV บอกว่าแต่ละไฟล์ถูกถอดด้วย engine ไหนจริง

---

## ใช้งานบน Mac (ทดสอบ)

รันด้วย CPU — ช้ากว่า GPU มาก เหมาะกับทดสอบไฟล์จำนวนน้อย

### 1. ติดตั้ง (ครั้งแรกครั้งเดียว)

```bash
uv venv --python 3.11
uv pip install -r requirements.txt
```

ถ้าจะใช้ `--engine pathumma` ติดตั้งเพิ่ม (ใหญ่หลาย GB):

```bash
uv pip install -r requirements-pathumma.txt
```

### 2. วางไฟล์เสียง

```text
audio/
├── call_001.mp3
├── call_002.mp3
└── call_003.mp3
```

### 3. รัน

Whisper:

```bash
.venv/bin/python main.py -i ./audio -o ./output/result.csv
```

Pathumma:

```bash
.venv/bin/python main.py -i ./audio -o ./output/result.csv --engine pathumma
```

ครั้งแรกจะดาวน์โหลด model อัตโนมัติ (Whisper `small` ~480 MB, Pathumma ~460 MB — โหมด pathumma ใช้ทั้งสอง model)

---

## ใช้งานบน GPU server (Production, Docker)

คำสั่งด้านล่างใช้ได้ทั้ง Windows และ Linux — ต่างกันแค่คำสั่ง `docker run` ในขั้นที่ 4 (Windows ใช้ `${PWD}` ใน PowerShell, Linux ใช้ `$(pwd)`)

> ยังไม่ได้ทดสอบบนเครื่อง GPU จริง — รันขั้นที่ 1 ให้ผ่านก่อน แล้วลองกับไฟล์ 2–3 ไฟล์ก่อนรันทั้งชุด

### 1. เตรียมเครื่อง (ครั้งแรกครั้งเดียว)

**Windows**

1. ติดตั้ง NVIDIA driver ล่าสุดสำหรับ Windows (ไม่ต้องติดตั้ง CUDA หรือ driver ใน WSL เพิ่ม)
2. ติดตั้ง [Docker Desktop](https://www.docker.com/products/docker-desktop/) และเปิดใช้ WSL 2 backend (Settings → General → Use the WSL 2 based engine)
3. เปิด Docker Desktop ค้างไว้ แล้วใช้ **PowerShell** รันคำสั่งทั้งหมดในหัวข้อนี้

**Linux**

ติดตั้ง NVIDIA driver และ [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

**ตรวจว่าพร้อม** (ทั้งสองระบบ) — ต้องแสดงข้อมูล GPU และ `CUDA Version` 12.6 ขึ้นไป:

```bash
nvidia-smi
```

```bash
docker run --rm --gpus all nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04 nvidia-smi
```

ถ้าคำสั่งที่สองไม่ผ่าน แปลว่า Docker ยังมองไม่เห็น GPU — แก้ให้ผ่านก่อนไปขั้นต่อไป

### 2. Build image (ครั้งแรก หรือเมื่อแก้โค้ด)

คัดลอกโฟลเดอร์โปรเจกต์ไปที่เครื่อง แล้ว `cd` เข้าไปในโฟลเดอร์ที่มี `Dockerfile`:

```bash
docker build -t batch-transcriber .
```

ใช้เวลานานในครั้งแรก (image ประมาณ 10 GB)

ตรวจว่าใน container ทั้ง 2 engine มองเห็น GPU:

```bash
docker run --rm --gpus all --entrypoint python batch-transcriber -c "import torch, ctranslate2; print(torch.__version__, torch.cuda.is_available(), ctranslate2.get_cuda_device_count())"
```

ต้องได้ประมาณ `2.14.0+cu126 True 1` — ถ้าเป็น `False` หรือ `0` แปลว่า container ใช้ GPU ไม่ได้ ห้ามรันงานจริงต่อ (จะ error ทุกไฟล์)

### 3. เตรียมโฟลเดอร์

สร้างโฟลเดอร์เหล่านี้ในโฟลเดอร์ที่จะใช้รันคำสั่ง `docker run`:

```text
audio_files/    ← วางไฟล์ .mp3 ที่นี่
results/        ← ไฟล์ CSV จะออกที่นี่
model_cache/    ← model ที่ดาวน์โหลดแล้ว (เก็บไว้ ไม่ต้องโหลดใหม่ทุกครั้ง)
```

### 4. รัน

ต้อง `cd` อยู่ในโฟลเดอร์ที่มี `audio_files/`, `results/`, `model_cache/` ก่อนรัน ครั้งแรกจะดาวน์โหลด model (`large-v3` ~3 GB) ลง `model_cache/`

**Whisper** (`large-v3`) — ไม่ต้องใส่ argument ต่อท้าย

Windows (PowerShell):

```powershell
docker run --rm --gpus all -v "${PWD}\model_cache:/root/.cache/huggingface" -v "${PWD}\audio_files:/data/input" -v "${PWD}\results:/data/output" batch-transcriber
```

Linux:

```bash
docker run --rm --gpus all -v "$(pwd)/model_cache:/root/.cache/huggingface" -v "$(pwd)/audio_files:/data/input" -v "$(pwd)/results:/data/output" batch-transcriber
```

**Pathumma** — ต้องใส่ argument ครบทุกตัว เพราะ argument ต่อท้ายจะแทนค่าเริ่มต้นของ image ทั้งชุด

Windows (PowerShell):

```powershell
docker run --rm --gpus all -v "${PWD}\model_cache:/root/.cache/huggingface" -v "${PWD}\audio_files:/data/input" -v "${PWD}\results:/data/output" batch-transcriber -i /data/input -o /data/output/result.csv --engine pathumma --model large-v3 --device cuda --compute-type float16
```

Linux:

```bash
docker run --rm --gpus all -v "$(pwd)/model_cache:/root/.cache/huggingface" -v "$(pwd)/audio_files:/data/input" -v "$(pwd)/results:/data/output" batch-transcriber -i /data/input -o /data/output/result.csv --engine pathumma --model large-v3 --device cuda --compute-type float16
```

ผลลัพธ์อยู่ที่ `results\result.csv` (Windows) หรือ `results/result.csv` (Linux)

ถ้ารันผ่าน Command Prompt (`cmd`) แทน PowerShell ให้เปลี่ยน `${PWD}` เป็น `%cd%`

### ปัญหาที่พบบ่อย

| อาการ | สาเหตุ / วิธีแก้ |
|---|---|
| `could not select device driver "" with capabilities: [[gpu]]` | Docker มองไม่เห็น GPU — Windows: อัปเดต NVIDIA driver และเปิด WSL 2 backend ใน Docker Desktop; Linux: ติดตั้ง NVIDIA Container Toolkit แล้ว restart Docker |
| `[FATAL] Failed to load model: ... CUDA driver version is insufficient` | NVIDIA driver เก่ากว่า CUDA 12.6 — อัปเดต driver |
| container หยุดเอง / `Killed` ตอนโหลด model (Windows) | WSL ได้ RAM ไม่พอ — ดูหัวข้อถัดไป |
| ไฟล์ยาว ๆ เป็นแถว `error` ข้อความมี `out of memory` | หน่วยความจำ GPU ไม่พอสำหรับไฟล์นั้น — ลอง `--compute-type int8_float16` ใช้ `--engine whisper` กับไฟล์นั้น หรือตัดไฟล์ให้สั้นลง |
| หยุด / `Killed` ระหว่างถอดเสียง และรันใหม่ก็หยุดที่ไฟล์เดิม | RAM ไม่พอสำหรับไฟล์นั้น (มักเป็นไฟล์ยาวในโหมด `pathumma`) process ถูกฆ่าก่อนบันทึก error — เพิ่ม RAM ให้ WSL (หัวข้อถัดไป) หรือย้ายไฟล์นั้นออกจาก `audio_files/` ชั่วคราว |
| ขึ้น `[n/N] ชื่อไฟล์` แล้วเงียบนาน | ยังทำงานอยู่ — ไฟล์ยาวบน CPU อาจใช้เวลาเป็นชั่วโมง; engine whisper ไม่แสดงความคืบหน้าระหว่างไฟล์ |
| ทุกไฟล์ขึ้น `Nothing to do` | CSV เดิมใน `results/` ทำครบแล้ว — ลบไฟล์หรือเปลี่ยนชื่อ `-o` ถ้าต้องการทำใหม่ |

**เพิ่ม RAM ให้ WSL (Windows):** Docker Desktop ให้ WSL ใช้ RAM ได้ราวครึ่งหนึ่งของเครื่อง ถ้าไม่พอ สร้างไฟล์ `%UserProfile%\.wslconfig`:

```ini
[wsl2]
memory=16GB
```

แล้วรันใน PowerShell ก่อนเปิด Docker Desktop ใหม่:

```powershell
wsl --shutdown
```

---

## ตัวเลือกทั้งหมด

| ตัวเลือก | ค่าเริ่มต้น | ความหมาย |
|---|---|---|
| `-i`, `--input` | (ต้องใส่) | โฟลเดอร์ไฟล์ `.mp3` (ไม่รวมโฟลเดอร์ย่อย) |
| `-o`, `--output` | (ต้องใส่) | ไฟล์ CSV ผลลัพธ์ (สร้างโฟลเดอร์ให้ถ้ายังไม่มี) |
| `--engine` | `whisper` | `whisper` หรือ `pathumma` |
| `--model` | `small` | Whisper model: `tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo` หรือ path ของ model ในเครื่อง — ใช้ตรวจภาษาด้วยเมื่อเลือก `pathumma` |
| `--device` | `cpu` | `cpu` หรือ `cuda` |
| `--compute-type` | `int8` | `int8` (CPU), `float16` (GPU) — มีผลกับ Whisper เท่านั้น |
| `--language` | `auto` | ตรวจภาษาอัตโนมัติ หรือบังคับภาษา เช่น `th`, `en` |
| `--vad` / `--no-vad` | `--vad` | ตัดช่วงเงียบก่อนประมวลผล |

ค่าที่แนะนำ:

| สถานการณ์ | ตัวเลือก |
|---|---|
| Mac (ทดสอบ) | ค่าเริ่มต้น (ไม่ต้องใส่อะไร) |
| GPU — ไฟล์ไทยเป็นหลัก (แม่นที่สุด) | `--engine pathumma --model large-v3 --device cuda --compute-type float16` |
| GPU — หลายภาษา | `--engine whisper --model large-v3 --device cuda --compute-type float16` |
| GPU — มั่นใจว่าเป็นภาษาไทยทุกไฟล์ | เพิ่ม `--language th` (ไม่ต้องตรวจภาษา กันตรวจผิด แต่ `probability` จะว่าง) |
| GPU — VRAM ไม่พอ (< 8 GB) | เปลี่ยนเป็น `--compute-type int8_float16` (ใช้หน่วยความจำราวครึ่งหนึ่ง แม่นยำลดลงเล็กน้อย) |
| GPU — ต้องการความเร็วมากกว่าความแม่น | `--model large-v3-turbo` (เร็วกว่าหลายเท่า แต่ภาษาไทยแม่นน้อยกว่า `large-v3`) |

- `--model` คือ Whisper ที่ใช้ถอดเสียง และในโหมด `pathumma` ยังใช้ตรวจภาษาด้วย — model ใหญ่ตรวจภาษาแม่นกว่า ไฟล์จึงถูกส่งไป engine ถูกตัว
- เปิด `--vad` ไว้ (ค่าเริ่มต้น) — ตัดเสียงรอสาย/ช่วงเงียบ ลดข้อความมั่วและตรวจภาษาแม่นขึ้น
- โหมด `pathumma` บน GPU ถอดเสียงด้วย half precision (bf16 หรือ fp16) อัตโนมัติ — เร็วขึ้นและใช้ VRAM น้อยลง
- VRAM โดยประมาณ: `large-v3` float16 ~4–5 GB, โหมด `pathumma` ใช้เพิ่มอีก ~2 GB ขึ้นไปตามความยาวไฟล์ — แนะนำ GPU 8 GB ขึ้นไป

---

## ผลลัพธ์ CSV

```csv
file_name,status,detected_lang,probability,is_english,duration,engine,transcription,error
call_001.mp3,success,th,0.9590,false,100.58,pathumma,"ฮัลโหลสวัสดีครับ ...",
call_002.mp3,success,en,0.9976,true,128.72,pathumma,"Welcome to today's meeting ...",
call_003.mp3,error,,,,,,,"Invalid data found when processing input"
```

| คอลัมน์ | ความหมาย |
|---|---|
| `file_name` | ชื่อไฟล์ |
| `status` | `success` หรือ `error` |
| `detected_lang` | ภาษาที่ตรวจพบ เช่น `th`, `en` |
| `probability` | ความมั่นใจในการตรวจภาษา 0–1 (ว่าง ถ้าใช้ `--language` บังคับภาษา) |
| `is_english` | `true` / `false` |
| `duration` | ความยาวไฟล์ (วินาที) |
| `engine` | engine ที่ถอดไฟล์นี้จริง |
| `transcription` | ข้อความที่ถอดได้ (ว่าง ถ้าไฟล์ไม่มีเสียงพูด) |
| `error` | สาเหตุที่ไฟล์นี้ล้มเหลว |

---

## รันซ้ำ / ทำต่อ

รันคำสั่งเดิมด้วย `-o` ไฟล์เดิม:

- ไฟล์ที่ `success` แล้ว → ข้าม
- ไฟล์ที่ `error` หรือยังไม่ได้ทำ → ทำใหม่
- ถ้าทุกไฟล์เสร็จแล้ว จะขึ้น `Nothing to do`

ต้องการทำใหม่ทั้งหมด → ใช้ `-o` ชื่อไฟล์ใหม่ หรือลบไฟล์ CSV เดิม

ถ้า `-o` ชี้ไปที่ CSV ของงานอื่น (คอลัมน์ไม่ตรง) โปรแกรมจะหยุดโดยไม่เขียนทับไฟล์นั้น

## Exit code

| Code | ความหมาย |
|---|---|
| `0` | สำเร็จทุกไฟล์ หรือไม่มีงานเหลือ |
| `1` | มีไฟล์ error อย่างน้อย 1 ไฟล์ หรือเริ่มงานไม่ได้ (ไม่พบโฟลเดอร์, ไม่มีไฟล์ `.mp3`, โหลด model ไม่ได้, CSV เดิมคอลัมน์ไม่ตรง) |

## ข้อจำกัดที่ควรรู้

- ตรวจภาษาจากเสียงพูดช่วงต้นไฟล์ (~30 วินาที ภายใน 2 นาทีแรก) — ไฟล์ที่ขึ้นต้นด้วยภาษาอื่น หรือภาษาอังกฤษสำเนียงเฉพาะ อาจถูกระบุเป็นภาษาอื่น และในโหมด `pathumma` จะถูกส่งให้ Whisper ถอดแทน
- Excel แสดงได้สูงสุด 32,767 ตัวอักษรต่อช่อง — ไฟล์เสียงยาวมาก ข้อความอาจถูกตัดเมื่อเปิดใน Excel (ไฟล์ CSV ยังครบ)
- `--engine pathumma` โหลด 2 model พร้อมกัน ใช้หน่วยความจำมากขึ้น — ไฟล์ยาวเกิน 5 นาที Pathumma จะสลับไปโหมดประหยัดหน่วยความจำ (local attention) อัตโนมัติ ความแม่นยำอาจลดลงเล็กน้อยสำหรับไฟล์เหล่านั้น

## Tests

```bash
.venv/bin/python test_main.py
```

## Attribution

`pathumma` engine ใช้ model [nectec/Pathumma-stt-th-fastconformer-rnnt-large](https://huggingface.co/nectec/Pathumma-stt-th-fastconformer-rnnt-large) โดย NECTEC ภายใต้สัญญาอนุญาต CC-BY-4.0
