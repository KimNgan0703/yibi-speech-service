"""Lists the videos of a YouTube playlist, a channel or a single video link, without downloading anything: only the
id, title, length and channel of each, a page at a time, for the admin's bulk import to choose from."""
from __future__ import annotations

import re

MAX_LIMIT = 100
_CHANNEL = re.compile(r"^https?://(www\.|m\.)?youtube\.com/(@[^/?#]+|channel/[^/?#]+|c/[^/?#]+|user/[^/?#]+)/?(\?.*)?$")


class ListError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _normalise(url: str) -> str:
    url = url.strip()
    if not re.match(r"^https?://", url):
        if re.fullmatch(r"[A-Za-z0-9_-]{11}", url):
            return f"https://www.youtube.com/watch?v={url}"
        if url.startswith("@"):
            url = f"https://www.youtube.com/{url}"
        else:
            raise ListError(400, "INVALID_URL", "Hãy dán link YouTube (video, playlist hoặc kênh).")
    if "youtube.com" not in url and "youtu.be" not in url:
        raise ListError(400, "INVALID_URL", "Chỉ nhận link YouTube.")
    # A channel's own page lists its tabs; its uploads are under /videos.
    m = _CHANNEL.match(url)
    if m:
        url = url.split("?")[0].rstrip("/") + "/videos"
    return url


def _entry(e: dict) -> dict | None:
    vid = e.get("id")
    if not vid or not re.fullmatch(r"[A-Za-z0-9_-]{11}", str(vid)):
        return None
    duration = e.get("duration")
    return {"id": vid, "title": e.get("title") or vid,
            "duration": float(duration) if isinstance(duration, (int, float)) else None,
            "channel": e.get("channel") or e.get("uploader"),
            "channelUrl": e.get("channel_url") or e.get("uploader_url")}


def list_videos(url: str, start: int = 1, limit: int = 50, ydl_factory=None) -> dict:
    """Up to ``limit`` videos from position ``start`` (1-based). A single video link gives that one video."""
    start = max(1, int(start))
    limit = max(1, min(MAX_LIMIT, int(limit)))
    target = _normalise(url)
    if ydl_factory is None:
        from yt_dlp import YoutubeDL as ydl_factory  # noqa: N813 - imported lazily: heavy and only needed here
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "extract_flat": "in_playlist",
            "playliststart": start, "playlistend": start + limit - 1, "lazy_playlist": True}
    try:
        with ydl_factory(opts) as ydl:
            info = ydl.extract_info(target, download=False)
    except ListError:
        raise
    except Exception as exc:  # yt-dlp raises its own DownloadError for private, removed or unknown links
        text = str(exc)
        if "429" in text or "Too Many Requests" in text:
            raise ListError(429, "REQUEST_BLOCKED", "YouTube tạm chặn yêu cầu. Hãy thử lại sau ít phút.") from exc
        raise ListError(404, "NOT_FOUND", "Không đọc được link này (video riêng tư, đã xoá hoặc link sai).") from exc

    entries = info.get("entries")
    if entries is None:   # a single video
        one = _entry(info)
        videos = [one] if one else []
        kind = "video"
    else:
        videos = [v for v in (_entry(e) for e in list(entries)[:limit] if e) if v]
        kind = "channel" if _CHANNEL.match(url.strip()) or info.get("_type") == "playlist" and "/videos" in target else "playlist"
    return {
        "kind": kind,
        "title": info.get("title") or info.get("channel") or "",
        "channel": info.get("channel") or info.get("uploader"),
        "channelUrl": info.get("channel_url") or info.get("uploader_url"),
        "start": start,
        "limit": limit,
        "hasMore": kind != "video" and len(videos) >= limit,
        "videos": videos,
    }


def _channel_root(url: str) -> str:
    """The channel's own address from a channel link or handle ("@name", /channel/UC…, /c/…, /user/…)."""
    url = url.strip()
    if url.startswith("@"):
        url = f"https://www.youtube.com/{url}"
    m = _CHANNEL.match(url)
    if not m:
        raise ListError(400, "INVALID_URL", "Hãy dán link kênh YouTube.")
    return f"https://www.youtube.com/{m.group(2)}"


def _pick(thumbnails: list[dict], square: bool) -> str | None:
    """The avatar (square, about 176–900 px) or the banner (the widest wide one up to about 2200 px)."""
    sized = [t for t in thumbnails if t.get("url") and t.get("width") and t.get("height")]
    if square:
        found = [t for t in sized if t["width"] == t["height"]]
        if found:
            best = min(found, key=lambda t: abs(t["width"] - 400))["url"]
            return re.sub(r"=s\d+(?=-|$)", "=s400", best)  # YouTube's picture server sizes it on request
        loose = next((t for t in thumbnails if t.get("id") == "avatar_uncropped" and t.get("url")), None)
        return re.sub(r"=s0$", "=s400", loose["url"]) if loose else None
    wide = [t for t in sized if t["width"] > t["height"] * 2]
    if wide:
        fitting = [t for t in wide if t["width"] <= 2200] or wide
        return max(fitting, key=lambda t: t["width"])["url"]
    loose = next((t for t in thumbnails if t.get("id") == "banner_uncropped" and t.get("url")), None)
    return loose["url"] if loose else None


def channel_info(url: str, ydl_factory=None) -> dict:
    """Name, @handle, avatar, banner, subscriber count and description of a channel, for its page in the library."""
    target = _channel_root(url) + "/videos"
    if ydl_factory is None:
        from yt_dlp import YoutubeDL as ydl_factory  # noqa: N813
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "extract_flat": "in_playlist",
            "playlistend": 1, "lazy_playlist": True}
    try:
        with ydl_factory(opts) as ydl:
            info = ydl.extract_info(target, download=False)
    except Exception as exc:
        text = str(exc)
        if "429" in text or "Too Many Requests" in text:
            raise ListError(429, "REQUEST_BLOCKED", "YouTube tạm chặn yêu cầu. Hãy thử lại sau ít phút.") from exc
        raise ListError(404, "NOT_FOUND", "Không đọc được kênh này.") from exc
    thumbnails = info.get("thumbnails") or []
    followers = info.get("channel_follower_count")
    handle = info.get("uploader_id")
    return {
        "id": info.get("channel_id") or info.get("id"),
        "name": info.get("channel") or info.get("uploader") or "",
        "handle": handle if isinstance(handle, str) and handle.startswith("@") else None,
        "url": info.get("channel_url") or _channel_root(url),
        "avatarUrl": _pick(thumbnails, square=True),
        "bannerUrl": _pick(thumbnails, square=False),
        "followers": int(followers) if isinstance(followers, (int, float)) else None,
        "description": (info.get("description") or "").strip()[:2000] or None,
    }
