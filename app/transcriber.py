"""Speech to text with faster-whisper; the model loads on first use."""
import os
import threading

# A neutral prompt steers Whisper to simplified Chinese without hinting at the target sentence.
_PROMPT = "以下是普通话的句子。"


class Transcriber:
    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()
        self.model_name = os.environ.get("WHISPER_MODEL", "base")

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load(self):
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self.model_name,
                    device=os.environ.get("WHISPER_DEVICE", "cpu"),
                    compute_type=os.environ.get("WHISPER_COMPUTE", "int8"),
                )
        return self._model

    def transcribe(self, audio_path: str) -> str:
        segments, _ = self._load().transcribe(
            audio_path, language="zh", initial_prompt=_PROMPT, beam_size=5, vad_filter=True
        )
        return "".join(segment.text for segment in segments).strip()

    def transcribe_scored(self, audio_path: str):
        """The text heard and, for each character of it, how sure Whisper was (0 to 1).

        Whisper tends to write the word it expects, so a character it wrote with a low probability was probably not
        said clearly, even when it is the right one. Per-word probabilities come from ``word_timestamps``; for Chinese
        a "word" is about one character, and every character of a longer one gets that word's probability.
        """
        segments, _ = self._load().transcribe(
            audio_path, language="zh", initial_prompt=_PROMPT, beam_size=5, vad_filter=True, word_timestamps=True
        )
        text, chars = [], []
        for segment in segments:
            words = segment.words or []
            if not words:
                text.append(segment.text)
                chars.extend({"c": c, "p": None} for c in segment.text if not c.isspace())
                continue
            for word in words:
                text.append(word.word)
                chars.extend({"c": c, "p": round(float(word.probability), 4)} for c in word.word if not c.isspace())
        return "".join(text).strip(), chars

    def transcribe_segments(self, media_path: str, max_seconds: float):
        """Timed segments of a whole recording, with per-character times for splitting a line exactly.

        Raises MediaTooLong before decoding the speech when the file runs over ``max_seconds``.
        """
        segments, info = self._load().transcribe(
            media_path, language="zh", initial_prompt=_PROMPT, beam_size=5, vad_filter=True, word_timestamps=True
        )
        if info.duration and info.duration > max_seconds:
            raise MediaTooLong(info.duration)
        out = []
        for segment in segments:  # lazy: the speech is decoded while iterating
            text = segment.text.strip()
            if not text:
                continue
            words = [{"w": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3)}
                     for w in (segment.words or []) if w.word.strip()]
            out.append({"text": text, "start": round(segment.start, 3), "end": round(segment.end, 3), "words": words})
        return round(info.duration or 0.0, 3), out


class MediaTooLong(Exception):
    def __init__(self, seconds: float):
        super().__init__(f"{seconds:.0f}s")
        self.seconds = seconds
