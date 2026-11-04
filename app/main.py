import os
import tempfile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from .scoring import accuracy
from .transcriber import Transcriber

MAX_AUDIO_BYTES = int(os.environ.get("MAX_AUDIO_BYTES", 5 * 1024 * 1024))

app = FastAPI(title="Yibi speech service")
app.state.transcriber = Transcriber()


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
