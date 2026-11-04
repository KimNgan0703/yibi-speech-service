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
