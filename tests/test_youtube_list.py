import unittest

from app.youtube_list import ListError, list_videos


class FakeYDL:
    calls = []

    def __init__(self, opts, info=None, error=None):
        self.opts, self.info, self.error = opts, info, error

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def extract_info(self, url, download):
        FakeYDL.calls.append((url, self.opts["playliststart"], self.opts["playlistend"]))
        if self.error:
            raise self.error
        return self.info


def factory(info=None, error=None):
    return lambda opts: FakeYDL(opts, info, error)


class YoutubeListTest(unittest.TestCase):
    def test_a_channel_lists_its_uploads_a_page_at_a_time(self):
        info = {"_type": "playlist", "title": "Kênh A - Videos", "channel": "Kênh A",
                "entries": [{"id": "abcdefghijk", "title": "Bài 1", "duration": 61},
                            {"id": "bcdefghijkl", "title": "Bài 2"}]}
        out = list_videos("https://www.youtube.com/@kenhA", start=3, limit=2, ydl_factory=factory(info))
        self.assertEqual(FakeYDL.calls[-1], ("https://www.youtube.com/@kenhA/videos", 3, 4))
        self.assertEqual(out["kind"], "channel")
        self.assertTrue(out["hasMore"])
        self.assertEqual([v["id"] for v in out["videos"]], ["abcdefghijk", "bcdefghijkl"])
        self.assertEqual(out["videos"][0]["duration"], 61.0)

    def test_a_single_video_is_one_entry(self):
        info = {"id": "abcdefghijk", "title": "Một video", "duration": 300, "channel": "Kênh A"}
        out = list_videos("abcdefghijk", ydl_factory=factory(info))
        self.assertEqual(out["kind"], "video")
        self.assertFalse(out["hasMore"])
        self.assertEqual(out["videos"][0]["title"], "Một video")

    def test_bad_links_and_blocks_are_reported(self):
        with self.assertRaises(ListError) as bad:
            list_videos("https://example.com/x", ydl_factory=factory({}))
        self.assertEqual(bad.exception.status, 400)
        with self.assertRaises(ListError) as blocked:
            list_videos("https://www.youtube.com/playlist?list=PLx", ydl_factory=factory(error=RuntimeError("HTTP Error 429: Too Many Requests")))
        self.assertEqual(blocked.exception.code, "REQUEST_BLOCKED")
        with self.assertRaises(ListError) as gone:
            list_videos("https://www.youtube.com/playlist?list=PLx", ydl_factory=factory(error=RuntimeError("Private video")))
        self.assertEqual(gone.exception.status, 404)


if __name__ == "__main__":
    unittest.main()
