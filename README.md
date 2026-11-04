# yibi-speech-service

Scores how well a learner read a Chinese sentence aloud. The Yibi backend sends the recording and the sentence; this service transcribes the audio with Whisper and returns how close the transcript is to the sentence.

## Run

Python 3.10 or newer.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m uvicorn app.main:app --port 8001
```

The first request downloads the Whisper model (about 150 MB for `base`) and loads it; later requests reuse it. `GET /health` answers at once and says whether the model is loaded.

| Variable | Default | Meaning |
|---|---|---|
| `WHISPER_MODEL` | `base` | model size: `tiny`, `base`, `small`, ... |
| `WHISPER_DEVICE` | `cpu` | `cpu` or `cuda` |
| `WHISPER_COMPUTE` | `int8` | quantisation, `int8` on CPU |
| `MAX_AUDIO_BYTES` | `5242880` | largest upload accepted |

## API

`POST /score-speech`, multipart form: `audio` (webm, ogg, wav, mp3...) and `target_text`.

```json
{ "transcript": "你好我叫王明", "accuracy": 1.0, "target_text": "你好，我叫王明。" }
```

`accuracy` runs from 0 to 1 and compares Chinese characters only, so punctuation, spaces and digits written as numerals do not count against the learner. Deciding whether that is a pass is the caller's job. Errors: `400` for an empty file or a target with no Chinese, `413` for a file over the limit, `503` when the audio could not be transcribed (never reported as a score of zero).

## Test

```bash
python -m unittest discover -s tests -t .
```

The API tests use a stub transcriber and are skipped when `fastapi` is not installed; no model is loaded.
