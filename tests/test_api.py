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


if __name__ == "__main__":
    unittest.main()
