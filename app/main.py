import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from pydantic import BaseModel, Field

from .align import AlignError, align_video
from .mocktest import audio as mock_audio
from .mocktest import jobs as mock_jobs
from .mocktest import paper as mock_paper
from .mocktest import pipeline as mock_pipeline
from .mocktest import speaking as mock_speaking

from .scoring import accuracy
from .transcriber import MediaTooLong, Transcriber
from .youtube import TranscriptError, YouTubeTranscripts, parse_video_id
from .youtube_list import ListError as YoutubeListError, channel_info as youtube_channel_info, list_videos as youtube_list_videos

MAX_AUDIO_BYTES = int(os.environ.get("MAX_AUDIO_BYTES", 5 * 1024 * 1024))
MAX_MEDIA_BYTES = int(os.environ.get("MAX_MEDIA_BYTES", 120 * 1024 * 1024))
CHUNK = 1024 * 1024

@asynccontextmanager
async def lifespan(app: FastAPI):
    # In the background: the service answers at once, and a model that cannot load is reported by the first request.
    threading.Thread(target=_warm_up, args=(app.state.transcriber,), daemon=True).start()
    yield


def _warm_up(transcriber) -> None:
    try:
        transcriber.warm_up()
    except Exception:
        logging.getLogger("uvicorn.error").warning("Could not load the Whisper model yet", exc_info=True)


app = FastAPI(title="Yibi speech service", lifespan=lifespan)
app.state.transcriber = Transcriber()
app.state.youtube = YouTubeTranscripts()


@app.exception_handler(TranscriptError)
def transcript_error(_request, exc: TranscriptError):
    return JSONResponse(status_code=exc.status,
                        content={"detail": {"code": exc.code, "message": exc.message, "available": exc.available}})


@app.get("/health")
def health():
    transcriber = app.state.transcriber
    return {"status": "ok", "model": transcriber.model_name, "model_loaded": transcriber.loaded}


@app.post("/score-speech")
async def score_speech(audio: UploadFile = File(...), target_text: str = Form(...)):
    data = await audio.read()
    if not data:
        raise HTTPException(status_code=400, detail="The audio file is empty.")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="The audio file is too large.")

    suffix = os.path.splitext(audio.filename or "")[1] or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(data)
        path = handle.name
    transcriber = app.state.transcriber
    chars = None
    try:
        # chars: each character heard with Whisper's probability, so the backend can flag what was not said clearly.
        if hasattr(transcriber, "transcribe_scored"):
            transcript, chars = transcriber.transcribe_scored(path)
        else:
            transcript = transcriber.transcribe(path)
    except Exception as exc:  # a corrupt file or a missing model must not look like a wrong answer
        raise HTTPException(status_code=503, detail=f"Could not transcribe the audio: {exc}") from exc
    finally:
        os.unlink(path)

    try:
        score = accuracy(target_text, transcript)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    body = {"transcript": transcript, "accuracy": round(score, 4), "target_text": target_text}
    if chars is not None:
        body["chars"] = chars
    return body


@app.get("/youtube/languages")
def youtube_languages(video: str):
    """The subtitle tracks of a video (id or link) and which Chinese one would be picked."""
    return app.state.youtube.languages(parse_video_id(video))


@app.get("/youtube/transcript")
def youtube_transcript(video: str, language: str | None = None, generated: bool | None = None):
    """One subtitle track as timed segments; without ``language`` the best simplified Chinese track."""
    return app.state.youtube.transcript(parse_video_id(video), language or None, generated)


@app.get("/youtube/list")
def youtube_list(url: str, start: int = 1, limit: int = 50):
    """The videos of a playlist, a channel or one video link (id, title, length, channel), a page at a time."""
    try:
        return youtube_list_videos(url, start, limit)
    except YoutubeListError as exc:
        raise HTTPException(status_code=exc.status, detail={"code": exc.code, "message": exc.message}) from exc


@app.get("/youtube/channel")
def youtube_channel(url: str):
    """A channel's name, @handle, avatar, banner, subscriber count and description."""
    try:
        return youtube_channel_info(url)
    except YoutubeListError as exc:
        raise HTTPException(status_code=exc.status, detail={"code": exc.code, "message": exc.message}) from exc


class AlignLine(BaseModel):
    text: str
    start: float | None = None
    end: float | None = None


class AlignRequest(BaseModel):
    video: str
    lines: list[AlignLine] = Field(min_length=1, max_length=2000)


@app.post("/youtube/align")
async def youtube_align(request: AlignRequest):
    """New times for a lesson's lines, from where Whisper hears them in the video's audio (downloaded, then removed)."""
    lines = [line.model_dump() for line in request.lines]
    try:
        # minutes of CPU work: off the event loop so /health and scoring keep answering
        return await run_in_threadpool(align_video, request.video, lines, app.state.transcriber)
    except AlignError as exc:
        raise HTTPException(status_code=exc.status, detail={"code": exc.code, "message": exc.message}) from exc
    except MediaTooLong as exc:
        raise HTTPException(status_code=422, detail={"code": "TOO_LONG", "message": f"Video dài {exc.seconds / 60:.0f} phút, quá giới hạn."}) from exc


@app.post("/transcribe")
async def transcribe(media: UploadFile = File(...), max_seconds: float = Form(1200)):
    """Timed Chinese segments of a whole audio or video file, for a learner's own listening material."""
    suffix = os.path.splitext(media.filename or "")[1] or ".bin"
    size = 0
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        path = handle.name
        try:
            while chunk := await media.read(CHUNK):
                size += len(chunk)
                if size > MAX_MEDIA_BYTES:
                    raise TranscriptError("MEDIA_TOO_LARGE", 413, "File quá lớn.")
                handle.write(chunk)
        except TranscriptError:
            handle.close()
            os.unlink(path)
            raise
    try:
        if size == 0:
            raise TranscriptError("MEDIA_EMPTY", 400, "File rỗng.")
        try:
            # minutes of CPU work: off the event loop so /health and scoring keep answering
            duration, segments = await run_in_threadpool(app.state.transcriber.transcribe_segments, path, max_seconds)
        except MediaTooLong as exc:
            raise TranscriptError("MEDIA_TOO_LONG", 422,
                                  f"File dài {exc.seconds / 60:.0f} phút, vượt giới hạn {max_seconds / 60:.0f} phút.") from exc
        except Exception as exc:  # a corrupt file or one with no audio track
            raise TranscriptError("TRANSCRIBE_FAILED", 422,
                                  "Không nhận dạng được file. Hãy kiểm tra file có tiếng và đúng định dạng âm thanh/video.") from exc
        if not segments:
            raise TranscriptError("NO_SPEECH", 422, "Không nghe thấy lời nói trong file.")
        return {"duration": duration, "segments": segments}
    finally:
        if os.path.exists(path):
            os.unlink(path)


# ── Mock test imports (HSK 3.0 sample papers) ────────────────────────────────

MOCKTEST_DIR = Path(os.environ.get("MOCKTEST_WORK_DIR", "mocktest-jobs")).resolve()
MAX_PDF_BYTES = int(os.environ.get("MAX_PDF_BYTES", 40 * 1024 * 1024))
CLIP_KEY = re.compile(r"^[A-Za-z0-9_-]{1,40}$")

app.state.mocktest_jobs = mock_jobs.JobQueue(MOCKTEST_DIR, mock_pipeline.run)
_cut_cache: dict = {"hash": None, "rec": None}


async def _save_upload(upload: UploadFile, path: Path, limit: int, hasher=None) -> int:
    size = 0
    with open(path, "wb") as handle:
        while chunk := await upload.read(CHUNK):
            size += len(chunk)
            if size > limit:
                raise HTTPException(status_code=413, detail="File quá lớn.")
            if hasher is not None:
                hasher.update(chunk)
            handle.write(chunk)
    if size == 0:
        raise HTTPException(status_code=400, detail="File rỗng.")
    return size


@app.post("/mocktests/inspect")
async def mocktest_inspect(pdf: UploadFile = File(...)):
    """Quick checks of a sample paper PDF for the upload form: text layer, answer page, level, supported."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "paper.pdf"
        await _save_upload(pdf, path, MAX_PDF_BYTES)
        try:
            if mock_speaking.is_speaking(path):
                return mock_speaking.inspect(path)
            return mock_paper.inspect(path)
        except mock_paper.PaperError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/mocktests/jobs", status_code=202)
async def mocktest_submit(job_id: str = Form(...), pdf: UploadFile = File(...), audio: UploadFile = File(...),
                          level: int | None = Form(None)):
    """Queues an import: the paper is read and the recording cut in the background (minutes)."""
    jobs = app.state.mocktest_jobs
    try:
        folder = jobs.folder(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    state = jobs.status(job_id)
    if state and state.get("status") in ("queued", "running"):
        raise HTTPException(status_code=409, detail="Job này đang chạy.")
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    suffix = (os.path.splitext(audio.filename or "")[1] or ".mp3").lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,5}", suffix):
        suffix = ".mp3"
    # The PDF keeps its own name (cleaned): the paper's id is made from it ("HSK2_yj_1110.pdf" → "…-1110").
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", os.path.splitext(os.path.basename(pdf.filename or ""))[0])[:60] or "paper"
    pdf_path = folder / f"{stem}.pdf"
    try:
        await _save_upload(pdf, pdf_path, MAX_PDF_BYTES)
        await _save_upload(audio, folder / f"audio{suffix}", MAX_MEDIA_BYTES)
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return jobs.submit(job_id, pdf_path, folder / f"audio{suffix}", level)


@app.get("/mocktests/jobs/{job_id}")
def mocktest_status(job_id: str):
    try:
        state = app.state.mocktest_jobs.status(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if state is None:
        raise HTTPException(status_code=404, detail="Không có job này.")
    return state


@app.get("/mocktests/jobs/{job_id}/result")
def mocktest_result(job_id: str):
    try:
        path = app.state.mocktest_jobs.result(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if path is None:
        raise HTTPException(status_code=409, detail="Job chưa xong.")
    return FileResponse(path, media_type="application/zip", filename=f"{job_id}.zip")


@app.delete("/mocktests/jobs/{job_id}")
def mocktest_delete(job_id: str):
    try:
        return {"deleted": app.state.mocktest_jobs.delete(job_id)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/mocktests/cut")
async def mocktest_cut(audio: UploadFile = File(...), clips: str = Form(...)):
    """Re-cuts clips after a person moved their marks: [{"key": "q05", "start": 61.2, "end": 75.0}] → zip of mp3s."""
    try:
        wanted = json.loads(clips)
        if not (isinstance(wanted, list) and 0 < len(wanted) <= 200):
            raise ValueError("clip list")
        for c in wanted:
            if not CLIP_KEY.fullmatch(str(c["key"])):
                raise ValueError("clip key")
            c["start"], c["end"] = float(c["start"]), float(c["end"])
            if not (0 <= c["start"] < c["end"] and c["end"] - c["start"] <= 600):
                raise ValueError("clip range")
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=400, detail="Danh sách đoạn cắt không hợp lệ.") from exc
    tmp = Path(tempfile.mkdtemp(prefix="mockcut-"))
    try:
        hasher = hashlib.sha256()
        await _save_upload(audio, tmp / "source", MAX_MEDIA_BYTES, hasher)

        def work():
            # The same recording is usually cut again and again while one paper is checked: decode it once.
            if _cut_cache["hash"] != hasher.hexdigest():
                _cut_cache["rec"], _cut_cache["hash"] = mock_audio.Recording(tmp / "source"), hasher.hexdigest()
            return mock_pipeline.cut(tmp / "source", wanted, tmp, _cut_cache["rec"])

        result = await run_in_threadpool(work)
    except HTTPException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    except Exception as exc:  # not audio
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(status_code=422, detail="Không đọc được file audio.") from exc
    return FileResponse(result, media_type="application/zip", filename="clips.zip",
                        background=BackgroundTask(shutil.rmtree, tmp, True))
