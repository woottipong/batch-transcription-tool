import csv
import io
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import main
import transcriber


class Audio(list):
    """Fake decoded audio: 2 s of silence tagged with its file name."""

    def __init__(self, path, seconds=2):
        super().__init__([0.0] * transcriber.SAMPLE_RATE * seconds)
        self.name = Path(path).name

    def __getitem__(self, i):  # slices keep the name, as numpy views keep the data
        if isinstance(i, slice):
            part = Audio(self.name, 0)
            part.extend(list.__getitem__(self, i))
            return part
        return list.__getitem__(self, i)


class FakeWhisper:
    def __init__(self, langs, fail=()):
        self.langs, self.fail, self.calls, self.detect_lens = langs, set(fail), [], []

    def transcribe(self, audio, language=None, vad_filter=True):
        self.calls.append(audio.name)
        if audio.name in self.fail:
            raise RuntimeError("Failed to decode audio")
        info = SimpleNamespace(language=language or self.langs[audio.name], language_probability=0.99837)
        return [SimpleNamespace(text=" สวัสดี "), SimpleNamespace(text="ครับ")], info

    def detect_language(self, audio, vad_filter=False):
        self.detect_lens.append(len(audio))
        return self.langs[audio.name], 0.99837, []


class FakePathumma:
    def __init__(self):
        self.calls = []

    def transcribe(self, audios, verbose=True):
        assert verbose is False  # no tqdm bar per file
        self.calls.append(audios[0].name)
        return [SimpleNamespace(text="ภาษาไทย")]


def make_input(tmp, names):
    (tmp / "in").mkdir()
    for name in names:
        (tmp / "in" / name).write_bytes(b"")


def run(tmp, whisper, pathumma=None, extra=(), out="r.csv", seconds=2):
    argv = ["-i", str(tmp / "in"), "-o", str(tmp / "out" / out), *extra]
    with patch.object(transcriber, "decode_audio", side_effect=lambda p, sampling_rate: Audio(p, seconds)), \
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


def test_pathumma_long_audio_uses_local_attention_then_restores():
    class Model:
        def __init__(self, fail=False):
            self.fail, self.modes = fail, []

        def change_attention_model(self, mode, context):
            self.modes.append((mode, context))

        def transcribe(self, audios, verbose=True):
            if self.fail:
                raise RuntimeError("out of memory")
            return [SimpleNamespace(text="ok")]

    short = [0.0] * transcriber.SAMPLE_RATE * 10
    long = [0.0] * transcriber.SAMPLE_RATE * (transcriber.LONG_AUDIO_SEC + 1)

    m = Model()
    assert transcriber.pathumma_transcribe(m, short) == "ok"
    assert m.modes == []  # short files keep full attention

    assert transcriber.pathumma_transcribe(m, long) == "ok"
    assert m.modes == [("rel_pos_local_attn", [128, 128]), ("rel_pos", [-1, -1])]

    m = Model(fail=True)
    try:
        transcriber.pathumma_transcribe(m, long)
    except RuntimeError:
        pass
    assert m.modes[-1] == ("rel_pos", [-1, -1])  # restored even when transcription fails


def test_language_detection_reads_only_the_head():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        make_input(tmp, ["th.mp3"])
        w, pt = FakeWhisper({"th.mp3": "th"}), FakePathumma()
        seconds = transcriber.LANG_DETECT_SEC + 60
        assert run(tmp, w, pt, extra=["--engine", "pathumma"], seconds=seconds) == 0
        assert w.detect_lens == [transcriber.LANG_DETECT_SEC * transcriber.SAMPLE_RATE]
        row = read_rows(tmp / "out" / "r.csv")[0]
        assert row["duration"] == f"{seconds:.2f}"  # duration and Pathumma still see the whole file


def test_pathumma_autocasts_on_cuda_only():
    events = []

    class Autocast:
        def __init__(self, device, dtype):
            self.args = (device, dtype)

        def __enter__(self):
            events.append(("enter", *self.args))

        def __exit__(self, *exc):
            events.append(("exit",))

    torch = SimpleNamespace(bfloat16="bf16", float16="fp16", autocast=Autocast,
                            cuda=SimpleNamespace(is_bf16_supported=lambda: bf16))

    class Model:
        def __init__(self, device):
            self.device = SimpleNamespace(type=device)

        def transcribe(self, audios, verbose=True):
            events.append(("transcribe",))
            return [SimpleNamespace(text="ok")]

    audio = [0.0] * transcriber.SAMPLE_RATE
    with patch.dict(sys.modules, {"torch": torch}):
        bf16 = True
        assert transcriber.pathumma_transcribe(Model("cuda"), audio) == "ok"
        assert events == [("enter", "cuda", "bf16"), ("transcribe",), ("exit",)]

        events.clear()
        bf16 = False  # pre-Ampere GPUs
        transcriber.pathumma_transcribe(Model("cuda"), audio)
        assert events[0] == ("enter", "cuda", "fp16")

        events.clear()
        transcriber.pathumma_transcribe(Model("cpu"), audio)
        assert events == [("transcribe",)]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
