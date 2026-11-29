import unittest

try:
    from fastapi.testclient import TestClient

    from app.main import app
except ImportError:  # the dependencies are not installed
    TestClient = None


class StubTranscriber:
    model_name = "stub"
    loaded = True

    def __init__(self, text="", error=None):
        self.text, self.error = text, error

    def transcribe(self, path):
        if self.error:
            raise self.error
        return self.text


@unittest.skipIf(TestClient is None, "fastapi is not installed")
class ApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def post(self, audio=b"data", target="你好，我叫王明。"):
        return self.client.post("/score-speech", files={"audio": ("a.webm", audio)}, data={"target_text": target})

    def test_health(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ok")

    def test_scores_a_matching_transcript(self):
        app.state.transcriber = StubTranscriber("你好，我叫王明")
        body = self.post().json()
        self.assertEqual(body["accuracy"], 1.0)
        self.assertEqual(body["transcript"], "你好，我叫王明")

    def test_empty_audio_is_rejected(self):
        app.state.transcriber = StubTranscriber("x")
        self.assertEqual(self.post(audio=b"").status_code, 400)

    def test_target_without_chinese_is_rejected(self):
        app.state.transcriber = StubTranscriber("你好")
        self.assertEqual(self.post(target="hello").status_code, 400)

    def test_transcription_failure_is_a_503_not_a_zero(self):
        app.state.transcriber = StubTranscriber(error=RuntimeError("bad audio"))
        self.assertEqual(self.post().status_code, 503)

    def test_returns_how_sure_whisper_was_of_each_character(self):
        app.state.transcriber = StubScoredTranscriber("你好", [{"c": "你", "p": 0.97}, {"c": "好", "p": 0.31}])
        body = self.post(target="你好").json()
        self.assertEqual(body["accuracy"], 1.0)
        self.assertEqual(body["chars"], [{"c": "你", "p": 0.97}, {"c": "好", "p": 0.31}])

    def test_a_transcriber_without_probabilities_still_scores(self):
        app.state.transcriber = StubTranscriber("你好")
        self.assertNotIn("chars", self.post(target="你好").json())


class StubScoredTranscriber(StubTranscriber):
    def __init__(self, text, chars):
        super().__init__(text)
        self.chars = chars

    def transcribe_scored(self, path):
        return self.text, self.chars


if __name__ == "__main__":
    unittest.main()


class StubSegmentTranscriber(StubTranscriber):
    def __init__(self, segments=None, duration=10.0, error=None):
        super().__init__(error=error)
        self.segments, self.duration = segments or [], duration

    def transcribe_segments(self, path, max_seconds):
        if self.error:
            raise self.error
        if self.duration > max_seconds:
            from app.transcriber import MediaTooLong
            raise MediaTooLong(self.duration)
        return self.duration, self.segments


@unittest.skipIf(TestClient is None, "fastapi is not installed")
class TranscribeApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.saved = app.state.transcriber

    def tearDown(self):
        app.state.transcriber = self.saved

    def post(self, data=b"media", max_seconds=None):
        form = {} if max_seconds is None else {"max_seconds": str(max_seconds)}
        return self.client.post("/transcribe", files={"media": ("a.mp4", data)}, data=form)

    def test_returns_segments(self):
        seg = {"text": "你好", "start": 0.5, "end": 1.2, "words": [{"w": "你", "start": 0.5, "end": 0.8}]}
        app.state.transcriber = StubSegmentTranscriber([seg])
        body = self.post().json()
        self.assertEqual(body["segments"], [seg])
        self.assertEqual(body["duration"], 10.0)

    def test_errors(self):
        app.state.transcriber = StubSegmentTranscriber([{"text": "x", "start": 0, "end": 1, "words": []}])
        self.assertEqual(self.post(b"").json()["detail"]["code"], "MEDIA_EMPTY")
        app.state.transcriber = StubSegmentTranscriber([{"text": "x", "start": 0, "end": 1, "words": []}], duration=1300)
        response = self.post()
        self.assertEqual((response.status_code, response.json()["detail"]["code"]), (422, "MEDIA_TOO_LONG"))
        app.state.transcriber = StubSegmentTranscriber([])
        self.assertEqual(self.post().json()["detail"]["code"], "NO_SPEECH")
        app.state.transcriber = StubSegmentTranscriber(error=RuntimeError("bad"))
        self.assertEqual(self.post().json()["detail"]["code"], "TRANSCRIBE_FAILED")
