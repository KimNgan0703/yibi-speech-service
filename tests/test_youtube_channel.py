import unittest

from app.youtube_list import ListError, channel_info


class FakeYDL:
    def __init__(self, info=None, error=None):
        self.info, self.error, self.url = info, error, None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def extract_info(self, url, download):
        FakeYDL.last = url
        if self.error:
            raise self.error
        return self.info


INFO = {
    "channel_id": "UCabc", "channel": "Kênh A", "uploader_id": "@kenhA",
    "channel_url": "https://www.youtube.com/channel/UCabc", "channel_follower_count": 893000,
    "description": "  Học tiếng Trung  ",
    "thumbnails": [
        {"id": "0", "width": 1060, "height": 175, "url": "https://yt3/banner1060"},
        {"id": "3", "width": 2120, "height": 351, "url": "https://yt3/banner2120"},
        {"id": "5", "width": 2560, "height": 424, "url": "https://yt3/banner2560"},
        {"id": "banner_uncropped", "url": "https://yt3/banner=s0"},
        {"id": "7", "width": 900, "height": 900, "url": "https://yt3/avatar=s900-c-k-no-rj"},
        {"id": "avatar_uncropped", "url": "https://yt3/avatar=s0"},
    ],
}


class YoutubeChannelTest(unittest.TestCase):
    def test_a_channel_gives_its_avatar_banner_and_subscribers(self):
        out = channel_info("@kenhA", ydl_factory=lambda opts: FakeYDL(INFO))
        self.assertEqual(FakeYDL.last, "https://www.youtube.com/@kenhA/videos")
        self.assertEqual(out["handle"], "@kenhA")
        self.assertEqual(out["avatarUrl"], "https://yt3/avatar=s400-c-k-no-rj")
        self.assertEqual(out["bannerUrl"], "https://yt3/banner2120")
        self.assertEqual(out["followers"], 893000)
        self.assertEqual(out["description"], "Học tiếng Trung")

    def test_only_uncropped_pictures_are_still_used(self):
        info = dict(INFO, thumbnails=[{"id": "avatar_uncropped", "url": "https://yt3/a=s0"},
                                      {"id": "banner_uncropped", "url": "https://yt3/b=s0"}])
        out = channel_info("https://www.youtube.com/channel/UCabc/featured".replace("/featured", ""),
                           ydl_factory=lambda opts: FakeYDL(info))
        self.assertEqual(out["avatarUrl"], "https://yt3/a=s400")
        self.assertEqual(out["bannerUrl"], "https://yt3/b=s0")

    def test_a_video_link_is_not_a_channel(self):
        with self.assertRaises(ListError) as ctx:
            channel_info("https://www.youtube.com/watch?v=abcdefghijk", ydl_factory=lambda opts: FakeYDL(INFO))
        self.assertEqual(ctx.exception.status, 400)

    def test_a_blocked_request_says_so(self):
        with self.assertRaises(ListError) as ctx:
            channel_info("@kenhA", ydl_factory=lambda opts: FakeYDL(error=RuntimeError("HTTP Error 429: Too Many Requests")))
        self.assertEqual(ctx.exception.status, 429)


if __name__ == "__main__":
    unittest.main()
