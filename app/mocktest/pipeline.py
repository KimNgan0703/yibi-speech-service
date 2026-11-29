"""One import of a sample paper, start to finish: PDF → paper, recording → transcript → clips, packed as a zip.

Used by the job queue (POST /mocktests/jobs) and by the command-line scripts in the project root. ``progress`` is
called with (step, percent, message) so a page can show where the job is.
"""
from __future__ import annotations

import json
import os
import threading
import zipfile
from pathlib import Path
from typing import Callable

from . import audio, speaking, paper

Progress = Callable[[str, int, str], None]

_PROMPT = "以下是普通话的句子。"
_models: dict[str, object] = {}
_model_lock = threading.Lock()


def whisper(model_name: str | None = None):
    """The recogniser for mock tests: "small" by default, which hears the spoken question numbers far better than
    the "base" model used for short recordings."""
    name = model_name or os.environ.get("MOCKTEST_WHISPER_MODEL", "small")
    with _model_lock:
        if name not in _models:
            from faster_whisper import WhisperModel

            _models[name] = WhisperModel(name, device=os.environ.get("WHISPER_DEVICE", "cpu"),
                                         compute_type=os.environ.get("WHISPER_COMPUTE", "int8"))
        return _models[name]


def transcribe(audio_path: str | Path, on_progress: Callable[[float], None] | None = None,
               model_name: str | None = None) -> dict:
    """Timed segments with word times, as mocktest_transcribe.py writes them to transcript.json."""
    segments, info = whisper(model_name).transcribe(
        str(audio_path), language="zh", initial_prompt=_PROMPT, beam_size=5, vad_filter=True, word_timestamps=True,
    )
    rows = []
    for s in segments:   # lazy: decoding happens while iterating
        text = s.text.strip()
        if not text:
            continue
        rows.append({
            "start": round(s.start, 2), "end": round(s.end, 2), "text": text,
            "words": [{"w": w.word.strip(), "start": round(w.start, 2), "end": round(w.end, 2)}
                      for w in (s.words or []) if w.word.strip()],
        })
        if on_progress and info.duration:
            on_progress(min(1.0, s.end / info.duration))
    return {"audio": Path(audio_path).name, "duration": round(info.duration or 0.0, 2), "segments": rows}


def run(pdf_path: str | Path, audio_path: str | Path, work: str | Path, level: int | None = None,
        progress: Progress | None = None, transcript: dict | None = None) -> Path:
    """Reads the paper, cuts the recording and returns the result zip (exam.json, transcript.json, peaks.json,
    img/, audio/). Raises paper.PaperError for a PDF that cannot be used."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda step, pct, msg: None)

    say("pdf", 3, "Đang đọc đề PDF")
    spoken = speaking.is_speaking(pdf_path)   # an HSK 口语 paper: parts and pictures from the PDF, words heard from the audio
    exam = speaking.extract(pdf_path, work) if spoken else paper.extract(pdf_path, work, level)
    listening = [s for s in exam["sections"] if s["skill"] == "listening"]

    if transcript is None:
        say("transcribe", 10, "Đang nhận dạng audio")
        transcript = transcribe(audio_path, lambda f: say("transcribe", 10 + int(70 * f), f"Đang nhận dạng audio {int(100 * f)}%"))
    (work / "transcript.json").write_text(json.dumps(transcript, ensure_ascii=False, indent=1), encoding="utf-8")

    say("split", 82, "Đang cắt audio theo câu")
    rec = audio.Recording(audio_path)
    if spoken:
        exam["audio"] = {"problems": speaking.split(exam, transcript["segments"], rec, work)}
    elif listening:
        audio.split(exam, transcript["segments"], rec, work)
    (work / "peaks.json").write_text(json.dumps(rec.peaks()), encoding="utf-8")
    exam["audio"] = {**exam.get("audio", {}), "source": Path(audio_path).name, "duration": round(rec.duration, 2)}
    (work / "exam.json").write_text(json.dumps(exam, ensure_ascii=False, indent=1), encoding="utf-8")

    say("package", 95, "Đang đóng gói kết quả")
    result = work / "result.zip"
    with zipfile.ZipFile(result, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("exam.json", "transcript.json", "peaks.json"):
            z.write(work / name, name)
        for folder in ("img", "audio"):
            for f in sorted((work / folder).glob("*")) if (work / folder).exists() else []:
                z.write(f, f"{folder}/{f.name}")
    say("done", 100, "Xong")
    return result


def cut(audio_path: str | Path, clips: list[dict], out: str | Path, rec: audio.Recording | None = None) -> Path:
    """Cuts the given clips ({key, start, end}) from a recording into out/<key>.mp3 and zips them."""
    out = Path(out)
    rec = rec or audio.Recording(audio_path)
    result = out / "clips.zip"
    with zipfile.ZipFile(result, "w") as z:
        for clip in clips:
            path = out / f"{clip['key']}.mp3"
            rec.save(float(clip["start"]), float(clip["end"]), path)
            z.write(path, path.name)
    return result
