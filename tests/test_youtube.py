import unittest
from types import SimpleNamespace

try:
    from youtube_transcript_api import IpBlocked, TranscriptsDisabled, VideoUnavailable

    from app.youtube import TranscriptError, YouTubeTranscripts, choose, parse_video_id, script_of
except ImportError:  # the dependencies are not installed
    YouTubeTranscripts = None

try:
    from fastapi.testclient import TestClient

    from app.main import app
except ImportError:
    TestClient = None

VID = "abcDEF12345"


class FakeTrack:
    def __init__(self, code, generated=False, snippets=None, error=None):
        self.language_code, self.is_generated = code, generated
        self.language = code + (" (auto-generated)" if generated else "")
        self.snippets, self.error = snippets, error

    def fetch(self):
        if self.error:
            raise self.error
        return SimpleNamespace(snippets=self.snippets or [])


class FakeApi:
    def __init__(self, tracks=(), error=None):
        self.tracks, self.error = list(tracks), error

    def list(self, video_id):
        if self.error:
            raise self.error
        return self.tracks


def snip(text, start, duration):
    return SimpleNamespace(text=text, start=start, duration=duration)


@unittest.skipIf(YouTubeTranscripts is None, "youtube-transcript-api is not installed")
class YouTubeTest(unittest.TestCase):
    def test_parses_ids_and_links(self):
        for value in (VID, f"https://www.youtube.com/watch?v={VID}&t=30s", f"youtu.be/{VID}?si=x",
                      f"https://m.youtube.com/shorts/{VID}", f"https://www.youtube.com/embed/{VID}"):
            self.assertEqual(parse_video_id(value), VID, value)

    def test_rejects_other_links(self):
        for value in ("", "abc", "https://vimeo.com/123456789", f"https://evil.com/watch?v={VID}"):
            with self.assertRaises(TranscriptError) as ctx:
                parse_video_id(value)
            self.assertEqual(ctx.exception.code, "INVALID_VIDEO_ID")

    def test_scripts(self):
        self.assertEqual(script_of("zh-Hans"), "simplified")
        self.assertEqual(script_of("zh-CN"), "simplified")
        self.assertEqual(script_of("zh-Hant"), "traditional")
        self.assertEqual(script_of("zh-TW"), "traditional")
        self.assertEqual(script_of("zh"), "unknown")
        self.assertIsNone(script_of("en"))

    def test_prefers_hand_made_simplified_then_plain_zh_then_auto(self):
        tracks = [FakeTrack("zh-Hans", True), FakeTrack("zh"), FakeTrack("zh-Hant"), FakeTrack("zh-CN")]
        self.assertEqual(choose(tracks).language_code, "zh-CN")
        self.assertEqual(choose(tracks[:3]).language_code, "zh")
        self.assertEqual(choose([FakeTrack("zh-Hans", True), FakeTrack("en")]).language_code, "zh-Hans")

    def test_never_picks_traditional_on_its_own(self):
        service = YouTubeTranscripts(FakeApi([FakeTrack("zh-Hant"), FakeTrack("en")]))
        self.assertIsNone(service.languages(VID)["recommended"])
        with self.assertRaises(TranscriptError) as ctx:
            service.transcript(VID)
        self.assertEqual(ctx.exception.code, "NO_SIMPLIFIED_CHINESE")
        self.assertIn("phồn thể", ctx.exception.message)
        self.assertEqual(len(ctx.exception.available), 2)

    def test_returns_segments_with_end(self):
        track = FakeTrack("zh-Hans", snippets=[snip("你好，\n我叫王明。", 1.0, 2.5), snip("  ", 3.5, 1), snip("谢谢", 4.0, 1.25)])
        body = YouTubeTranscripts(FakeApi([track, FakeTrack("en")])).transcript(VID)
        self.assertEqual(body["videoId"], VID)
        self.assertEqual(body["languageCode"], "zh-Hans")
        self.assertFalse(body["isGenerated"])
        self.assertEqual(body["segments"], [
            {"text": "你好， 我叫王明。", "start": 1.0, "duration": 2.5, "end": 3.5},
            {"text": "谢谢", "start": 4.0, "duration": 1.25, "end": 5.25},
        ])

    def test_explicit_traditional_is_allowed_and_labelled(self):
        track = FakeTrack("zh-Hant", snippets=[snip("謝謝", 0, 1)])
        body = YouTubeTranscripts(FakeApi([track])).transcript(VID, "zh-Hant")
        self.assertEqual(body["script"], "traditional")

    def test_explicit_language_picks_generated_only_when_asked(self):
        tracks = [FakeTrack("zh-Hans", True, [snip("自动", 0, 1)]), FakeTrack("zh-Hans", False, [snip("手动", 0, 1)])]
        service = YouTubeTranscripts(FakeApi(tracks))
        self.assertEqual(service.transcript(VID, "zh-Hans")["segments"][0]["text"], "手动")
        self.assertEqual(service.transcript(VID, "zh-Hans", True)["segments"][0]["text"], "自动")

    def test_rejects_non_chinese_and_missing_language(self):
        service = YouTubeTranscripts(FakeApi([FakeTrack("zh-Hans")]))
        with self.assertRaises(TranscriptError) as ctx:
            service.transcript(VID, "en")
        self.assertEqual(ctx.exception.code, "NOT_CHINESE")
        with self.assertRaises(TranscriptError) as ctx:
            service.transcript(VID, "zh-TW")
        self.assertEqual(ctx.exception.code, "LANGUAGE_NOT_FOUND")

    def test_maps_library_errors(self):
        cases = [(VideoUnavailable(VID), "VIDEO_UNAVAILABLE", 404), (TranscriptsDisabled(VID), "TRANSCRIPTS_DISABLED", 404),
                 (IpBlocked(VID), "REQUEST_BLOCKED", 429), (ConnectionError("down"), "YOUTUBE_FAILED", 502)]
        for error, code, status in cases:
            with self.assertRaises(TranscriptError) as ctx:
                YouTubeTranscripts(FakeApi(error=error)).languages(VID)
            self.assertEqual((ctx.exception.code, ctx.exception.status), (code, status))

    def test_empty_track(self):
        service = YouTubeTranscripts(FakeApi([FakeTrack("zh", snippets=[snip(" ", 0, 1)])]))
        with self.assertRaises(TranscriptError) as ctx:
            service.transcript(VID)
        self.assertEqual(ctx.exception.code, "EMPTY_TRANSCRIPT")


@unittest.skipIf(TestClient is None or YouTubeTranscripts is None, "fastapi is not installed")
class YouTubeApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.saved = app.state.youtube

    def tearDown(self):
        app.state.youtube = self.saved

    def test_transcript_endpoint(self):
        app.state.youtube = YouTubeTranscripts(FakeApi([FakeTrack("zh-CN", snippets=[snip("你好", 0, 1)])]))
        response = self.client.get("/youtube/transcript", params={"video": f"https://youtu.be/{VID}"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["segments"][0]["end"], 1.0)

    def test_errors_carry_a_code_and_message(self):
        response = self.client.get("/youtube/languages", params={"video": "nope"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"]["code"], "INVALID_VIDEO_ID")
        app.state.youtube = YouTubeTranscripts(FakeApi(error=VideoUnavailable(VID)))
        response = self.client.get("/youtube/languages", params={"video": VID})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"]["code"], "VIDEO_UNAVAILABLE")
