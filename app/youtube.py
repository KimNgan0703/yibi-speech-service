"""Reads the subtitle tracks of a YouTube video with youtube-transcript-api, no Google API key needed.

Only the caller decides whether a video may be used; this module just reads what YouTube already shows
under "Show transcript". Machine-translated tracks are never offered, and a traditional Chinese track is
never passed off as simplified.
"""

import re
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import (
    AgeRestricted,
    CouldNotRetrieveTranscript,
    InvalidVideoId,
    IpBlocked,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    VideoUnplayable,
    YouTubeTranscriptApi,
)

VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com",
                 "www.youtube-nocookie.com"}

# Simplified first, then the bare "zh", whose script YouTube does not say. Traditional is never picked on its own.
PREFERRED = ("zh-Hans", "zh-CN", "zh-SG", "zh")
SIMPLIFIED = {"zh-Hans", "zh-CN", "zh-SG"}
TRADITIONAL = {"zh-Hant", "zh-TW", "zh-HK", "zh-MO"}


class TranscriptError(Exception):
    """A failure the admin can act on; ``code`` is stable for the backend, ``status`` is the HTTP status."""

    def __init__(self, code, status, message, available=None):
        super().__init__(message)
        self.code, self.status, self.message = code, status, message
        self.available = available or []


def parse_video_id(value):
    """The 11-character id from a bare id or any common YouTube link, or a TranscriptError."""
    value = (value or "").strip()
    if VIDEO_ID.match(value):
        return value
    url = urlparse(value if "://" in value else "https://" + value)
    host = (url.hostname or "").lower()
    candidate = ""
    if host in ("youtu.be", "www.youtu.be"):
        candidate = url.path.lstrip("/").split("/")[0]
    elif host in YOUTUBE_HOSTS:
        if url.path == "/watch":
            candidate = parse_qs(url.query).get("v", [""])[0]
        else:
            parts = [p for p in url.path.split("/") if p]
            if len(parts) >= 2 and parts[0] in ("shorts", "embed", "live", "v"):
                candidate = parts[1]
    if VIDEO_ID.match(candidate):
        return candidate
    raise TranscriptError("INVALID_VIDEO_ID", 400, "Link hoặc mã video YouTube không hợp lệ.")


def script_of(language_code):
    """'simplified', 'traditional' or 'unknown' (plain 'zh' can be either), or None for a non-Chinese track."""
    if language_code in SIMPLIFIED or language_code.startswith("zh-Hans"):
        return "simplified"
    if language_code in TRADITIONAL or language_code.startswith("zh-Hant"):
        return "traditional"
    if language_code == "zh" or language_code.startswith("zh-"):
        return "unknown"
    return None


def describe(transcript):
    return {
        "languageCode": transcript.language_code,
        "language": transcript.language,
        "isGenerated": transcript.is_generated,
        "script": script_of(transcript.language_code),
    }


def choose(tracks):
    """The best Chinese track: hand-made before auto-generated, then in PREFERRED order. None when there is none."""
    for generated in (False, True):
        for code in PREFERRED:
            for track in tracks:
                if track.language_code == code and track.is_generated == generated:
                    return track
    return None


@dataclass
class Segment:
    text: str
    start: float
    duration: float

    def as_dict(self):
        return {"text": self.text, "start": round(self.start, 3), "duration": round(self.duration, 3),
                "end": round(self.start + self.duration, 3)}


def clean_segments(snippets):
    """Joins the line breaks inside a caption and drops captions that are empty after that."""
    out = []
    for snippet in snippets:
        text = " ".join(snippet.text.split())
        if text:
            out.append(Segment(text, max(0.0, float(snippet.start)), max(0.0, float(snippet.duration))))
    return out


class YouTubeTranscripts:
    def __init__(self, api=None):
        self.api = api or YouTubeTranscriptApi()

    def _tracks(self, video_id):
        try:
            return list(self.api.list(video_id))
        except Exception as exc:
            raise translate(exc) from exc

    def languages(self, video_id):
        tracks = self._tracks(video_id)
        best = choose(tracks)
        return {
            "videoId": video_id,
            "languages": [describe(t) for t in tracks],
            "recommended": best.language_code if best else None,
            "recommendedIsGenerated": best.is_generated if best else None,
        }

    def transcript(self, video_id, language=None, generated=None):
        """One track as segments. Without ``language`` the best simplified/plain-zh track is chosen."""
        tracks = self._tracks(video_id)
        available = [describe(t) for t in tracks]
        if language:
            if script_of(language) is None:
                raise TranscriptError("NOT_CHINESE", 400, "Chỉ lấy được phụ đề tiếng Trung.", available)
            matches = [t for t in tracks if t.language_code == language
                       and (generated is None or t.is_generated == generated)]
            matches.sort(key=lambda t: t.is_generated)  # a hand-made track wins over an auto one
            track = matches[0] if matches else None
            if track is None:
                raise TranscriptError("LANGUAGE_NOT_FOUND", 404,
                                      f"Video không có phụ đề '{language}'.", available)
        else:
            track = choose(tracks)
            if track is None:
                has_traditional = any(script_of(t.language_code) == "traditional" for t in tracks)
                message = ("Video chỉ có phụ đề tiếng Trung phồn thể. Hãy chọn nó nếu vẫn muốn dùng."
                           if has_traditional else "Video không có phụ đề tiếng Trung.")
                raise TranscriptError("NO_SIMPLIFIED_CHINESE", 404, message, available)
        try:
            fetched = track.fetch()
        except Exception as exc:
            raise translate(exc, available) from exc
        segments = clean_segments(fetched.snippets)
        if not segments:
            raise TranscriptError("EMPTY_TRANSCRIPT", 404, "Phụ đề này không có nội dung.", available)
        return {
            "videoId": video_id,
            "language": track.language,
            "languageCode": track.language_code,
            "isGenerated": track.is_generated,
            "script": script_of(track.language_code),
            "segments": [s.as_dict() for s in segments],
            "availableLanguages": available,
        }


def translate(exc, available=None):
    """Maps the library's exceptions to messages an admin understands. Order matters: IpBlocked is a RequestBlocked."""
    if isinstance(exc, TranscriptError):
        return exc
    if isinstance(exc, InvalidVideoId):
        return TranscriptError("INVALID_VIDEO_ID", 400, "Mã video YouTube không hợp lệ.")
    if isinstance(exc, (IpBlocked, RequestBlocked)):
        return TranscriptError("REQUEST_BLOCKED", 429,
                               "YouTube đang chặn yêu cầu từ máy chủ này. Hãy thử lại sau ít phút.")
    if isinstance(exc, AgeRestricted):
        return TranscriptError("AGE_RESTRICTED", 403, "Video giới hạn độ tuổi nên không đọc được phụ đề.")
    if isinstance(exc, (VideoUnavailable, VideoUnplayable)):
        return TranscriptError("VIDEO_UNAVAILABLE", 404, "Video không tồn tại, đã bị gỡ hoặc ở chế độ riêng tư.")
    if isinstance(exc, TranscriptsDisabled):
        return TranscriptError("TRANSCRIPTS_DISABLED", 404, "Video này đã tắt phụ đề.", available)
    if isinstance(exc, NoTranscriptFound):
        return TranscriptError("LANGUAGE_NOT_FOUND", 404, "Không tìm thấy phụ đề đã chọn.", available)
    if isinstance(exc, CouldNotRetrieveTranscript):
        return TranscriptError("YOUTUBE_FAILED", 502, "Không đọc được phụ đề từ YouTube. Hãy thử lại sau.", available)
    return TranscriptError("YOUTUBE_FAILED", 502, "Không kết nối được tới YouTube. Hãy thử lại sau.", available)
