import os
import tempfile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .scoring import accuracy
from .transcriber import MediaTooLong, Transcriber
from .youtube import TranscriptError, YouTubeTranscripts, parse_video_id

MAX_AUDIO_BYTES = int(os.environ.get("MAX_AUDIO_BYTES", 5 * 1024 * 1024))
MAX_MEDIA_BYTES = int(os.environ.get("MAX_MEDIA_BYTES", 120 * 1024 * 1024))
CHUNK = 1024 * 1024

app = FastAPI(title="Yibi speech service")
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
    try:
        transcript = app.state.transcriber.transcribe(path)
    except Exception as exc:  # a corrupt file or a missing model must not look like a wrong answer
        raise HTTPException(status_code=503, detail=f"Could not transcribe the audio: {exc}") from exc
    finally:
        os.unlink(path)

    try:
        score = accuracy(target_text, transcript)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"transcript": transcript, "accuracy": round(score, 4), "target_text": target_text}


@app.get("/youtube/languages")
def youtube_languages(video: str):
    """The subtitle tracks of a video (id or link) and which Chinese one would be picked."""
    return app.state.youtube.languages(parse_video_id(video))


@app.get("/youtube/transcript")
def youtube_transcript(video: str, language: str | None = None, generated: bool | None = None):
    """One subtitle track as timed segments; without ``language`` the best simplified Chinese track."""
    return app.state.youtube.transcript(parse_video_id(video), language or None, generated)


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
