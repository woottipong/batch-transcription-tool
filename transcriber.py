from contextlib import nullcontext

from faster_whisper import decode_audio

SAMPLE_RATE = 16000
PATHUMMA_LANGS = {"th", "en"}
# Pathumma's full attention needs memory quadratic in length: an 11.6-min call filled 19 GB of swap on CPU
LONG_AUDIO_SEC = 300
# detect_language() reads ~30 s of speech; VAD over a whole long call is wasted work. Leaves room for ring tones.
LANG_DETECT_SEC = 120


def _whisper_text(whisper, audio, language, vad):
    segments, info = whisper.transcribe(audio, language=language, vad_filter=vad)
    # segments is a lazy generator: decode/OOM errors surface during this join
    return " ".join(s.text.strip() for s in segments), info


def _half_precision(model):
    """bf16/fp16 autocast on CUDA: ~2x faster, less VRAM. NeMo keeps the mel preprocessor in fp32 itself."""
    if getattr(getattr(model, "device", None), "type", None) != "cuda":
        return nullcontext()
    import torch  # installed with NeMo; requirements.txt stays faster-whisper only
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def pathumma_transcribe(model, audio) -> str:
    long = len(audio) > LONG_AUDIO_SEC * SAMPLE_RATE
    if long:  # local attention: linear memory, slight accuracy cost, so short files keep full attention
        model.change_attention_model("rel_pos_local_attn", [128, 128])
    try:
        with _half_precision(model):
            result = model.transcribe([audio], verbose=False)[0]
    finally:
        if long:
            model.change_attention_model("rel_pos", [-1, -1])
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
            head = audio[:LANG_DETECT_SEC * SAMPLE_RATE]
            lang, prob, _ = whisper.detect_language(head, vad_filter=vad)  # same VAD as whisper engine, so detection matches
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
