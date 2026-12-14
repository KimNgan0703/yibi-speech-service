# yibi-speech-service

Scores how well a learner read a Chinese sentence aloud. The Yibi backend sends the recording and the sentence; this service transcribes the audio with Whisper and returns how close the transcript is to the sentence.

## Run

Python 3.10 or newer.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m uvicorn app.main:app --port 8001
```

The Whisper model (about 150 MB for `base`, downloaded the first time) loads in the background as the service starts. `GET /health` answers at once and says whether the model is loaded.

| Variable | Default | Meaning |
|---|---|---|
| `WHISPER_MODEL` | `base` | model size: `tiny`, `base`, `small`, ... |
| `WHISPER_DEVICE` | `cpu` | `cpu` or `cuda` |
| `WHISPER_COMPUTE` | `int8` | quantisation, `int8` on CPU |
| `WHISPER_THREADS` | half the CPUs, at most 6 | CPU threads for one transcription |
| `MAX_AUDIO_BYTES` | `5242880` | largest recording accepted by `/score-speech` |
| `MAX_MEDIA_BYTES` | `125829120` | largest file accepted by `/transcribe` |

## API

`POST /score-speech`, multipart form: `audio` (webm, ogg, wav, mp3...) and `target_text`.

```json
{ "transcript": "你好我叫王明", "accuracy": 1.0, "target_text": "你好，我叫王明。" }
```

`accuracy` runs from 0 to 1 and compares Chinese characters only, so punctuation, spaces and digits written as numerals do not count against the learner. Deciding whether that is a pass is the caller's job. Errors: `400` for an empty file or a target with no Chinese, `413` for a file over the limit, `503` when the audio could not be transcribed (never reported as a score of zero).

### Whole-file transcription

`POST /transcribe`, multipart form: `media` (any audio or video file ffmpeg/PyAV can read: mp3, m4a, wav, ogg, webm, mp4, mov...) and `max_seconds` (default 1200). Used for learners' own dictation/shadowing material; the backend calls it in the background.

```json
{ "duration": 13.96, "segments": [{ "text": "今天爸爸和弟弟去超市。", "start": 0.0, "end": 2.4,
  "words": [{ "w": "今天", "start": 0.0, "end": 0.42 }] }] }
```

`words` carries per-word times so the editor can split a line exactly. Errors use the same `{"detail": {"code", "message"}}` shape: `400 MEDIA_EMPTY`, `413 MEDIA_TOO_LARGE` (over `MAX_MEDIA_BYTES`, default 120 MB), `422 MEDIA_TOO_LONG` / `TRANSCRIBE_FAILED` / `NO_SPEECH`. On CPU a file takes roughly its own length to transcribe with `small`; `base` is faster but weaker for Chinese, so set `WHISPER_MODEL=small` when learners upload long files.

### YouTube subtitles

Reads the subtitle tracks of a YouTube video with [youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api); no Google API key. The backend calls these for the admin "Phụ đề video" tool, which saves nothing until the admin has reviewed the preview. Only use videos you may use: your own channel, a Creative Commons licence, or the owner's permission.

`GET /youtube/languages?video=<link or id>` lists the tracks, each with `languageCode`, `language`, `isGenerated` (auto captions) and `script` (`simplified`, `traditional`, `unknown` for plain `zh`, `null` for a non-Chinese track), plus the `recommended` track.

`GET /youtube/transcript?video=<link or id>[&language=zh-Hans][&generated=false]` returns one track:

```json
{ "videoId": "abcDEF12345", "language": "Chinese (Simplified)", "languageCode": "zh-Hans", "isGenerated": false,
  "script": "simplified", "segments": [{ "text": "你好", "start": 1.0, "duration": 2.5, "end": 3.5 }], "availableLanguages": [] }
```

Without `language` it picks hand-made before auto captions, in the order `zh-Hans`, `zh-CN`, `zh-SG`, `zh`. A traditional track (`zh-Hant`, `zh-TW`, `zh-HK`) is never picked on its own; it is returned only when asked for by name, labelled `traditional`. Translated tracks are never used.

Errors are `{"detail": {"code", "message", "available"}}`: `400 INVALID_VIDEO_ID` / `NOT_CHINESE`, `403 AGE_RESTRICTED`, `404 VIDEO_UNAVAILABLE` / `TRANSCRIPTS_DISABLED` / `NO_SIMPLIFIED_CHINESE` / `LANGUAGE_NOT_FOUND` / `EMPTY_TRANSCRIPT`, `429 REQUEST_BLOCKED` (YouTube blocks the server's IP, common on cloud hosts), `502 YOUTUBE_FAILED`.

## Test

```bash
python -m unittest discover -s tests -t .
```

The API tests use a stub transcriber and are skipped when `fastapi` is not installed; no model is loaded.
