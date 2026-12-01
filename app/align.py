"""Puts a lesson's lines on the times they are actually said.

Lines read off the picture or written down by an AI carry times to about a second, so a cut often falls in the middle
of a sentence. Whisper hears the audio with a time for every word; the lines' characters are matched against what it
heard, and each line then runs from its first matched character to just after its last one. A line Whisper did not
hear keeps its old times, fitted between its neighbours.
"""
from __future__ import annotations

import difflib
import functools
import os
import re
import tempfile

LEAD = 0.15        # seconds kept before the first character
TAIL = 0.35        # seconds kept after the last character, so the sentence is heard to its end
GAP = 0.05         # at least this much between two lines
MIN_RATIO = 0.4    # share of a line's characters that must be found for its new times to count
MAX_AUDIO_BYTES = int(os.environ.get("MAX_ALIGN_AUDIO_BYTES", 80 * 1024 * 1024))
MAX_SECONDS = float(os.environ.get("MAX_ALIGN_SECONDS", 1800))

_KEEP = re.compile(r"[㐀-鿿豈-﫿0-9A-Za-z]")


class AlignError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _chars(text: str) -> list[str]:
    return [c.lower() for c in text if _KEEP.match(c)]


_LOOSE = (("zh", "z"), ("ch", "c"), ("sh", "s"))


@functools.lru_cache(maxsize=20000)
def _sound(c: str) -> str:
    """A character by its sound: toneless pinyin with zh/z, ch/c, sh/s and -ng/-n taken as one (Whisper and accents
    blur them); letters and digits as themselves."""
    if not ("\u3400" <= c <= "\u9fff" or "\uf900" <= c <= "\ufaff"):
        return c
    try:
        from pypinyin import Style, pinyin
    except ImportError:  # without pypinyin the characters themselves are compared
        return c
    py = pinyin(c, style=Style.NORMAL, heteronym=False)[0][0].lower()
    for a, b in _LOOSE:
        if py.startswith(a):
            py = b + py[len(a):]
            break
    if py.endswith("ng"):
        py = py[:-1]
    return py


def heard_chars(segments: list[dict]) -> list[tuple[str, float, float]]:
    """Every character Whisper heard with its time; a word's time is shared evenly among its characters."""
    out: list[tuple[str, float, float]] = []
    for seg in segments:
        words = seg.get("words") or [{"w": seg.get("text", ""), "start": seg["start"], "end": seg["end"]}]
        for w in words:
            cs = _chars(w.get("w", ""))
            if not cs:
                continue
            start, end = float(w["start"]), float(w["end"])
            step = max(0.0, end - start) / len(cs)
            for i, c in enumerate(cs):
                out.append((c, start + i * step, start + (i + 1) * step))
    return out


def align(lines: list[dict], heard: list[tuple[str, float, float]], duration: float | None = None) -> list[dict]:
    """New start and end for each line ({text, start, end}), with ``matched`` telling whether Whisper heard it.

    Characters are compared by sound (toneless pinyin), since Whisper often writes a name or a rare word with other
    characters that sound the same (鲍比 heard as 暴笔). A line's first or last characters that still match nothing
    take the words Whisper heard right before or after it, so a misheard name is not cut off the line.
    """
    flat: list[str] = []
    owner: list[int] = []
    local: list[int] = []
    sizes: list[int] = []
    for i, line in enumerate(lines):
        cs = _chars(line.get("text", ""))
        flat.extend(_sound(c) for c in cs)
        owner.extend([i] * len(cs))
        local.extend(range(len(cs)))
        sizes.append(len(cs))
    found: dict[int, list[tuple[int, int]]] = {}
    if flat and heard:
        matcher = difflib.SequenceMatcher(None, flat, [_sound(h[0]) for h in heard], autojunk=False)
        for block in matcher.get_matching_blocks():
            for k in range(block.size):
                found.setdefault(owner[block.a + k], []).append((local[block.a + k], block.b + k))

    # Which lines count as heard, and where their matched characters are (in the line and in what Whisper heard).
    spans: list[tuple[int, int, int, int] | None] = []
    for i in range(len(lines)):
        hits = sorted(found.get(i, []))
        total = sizes[i]
        if total and hits and (len(hits) / total >= MIN_RATIO or len(hits) >= 6):
            spans.append((hits[0][0], hits[0][1], hits[-1][0], hits[-1][1]))
        else:
            spans.append(None)

    out: list[dict] = []
    for i, line in enumerate(lines):
        total = sizes[i]
        span = spans[i]
        if span is None:
            hits = found.get(i, [])
            out.append({"start": line.get("start"), "end": line.get("end"), "matched": False,
                        "ratio": round(len(hits) / total, 2) if total else 0})
            continue
        first_local, first_heard, last_local, last_heard = span
        prev_heard = next((spans[j][3] for j in range(i - 1, -1, -1) if spans[j] is not None), -1)
        next_heard = next((spans[j][1] for j in range(i + 1, len(lines)) if spans[j] is not None), len(heard))
        said = max(1, last_local - first_local + 1)
        per_char = min(0.5, max(0.12, (heard[last_heard][2] - heard[first_heard][1]) / said))

        # Characters before the first match: the words heard just before it (after the previous line) are theirs.
        spoken_start = heard[first_heard][1]
        missing = first_local
        if missing:
            room = max(0, first_heard - prev_heard - 1)
            take = min(missing, room)
            if take:
                spoken_start = heard[first_heard - take][1]
            spoken_start -= (missing - take) * per_char
        # Characters after the last match: the words heard just after it (before the next line).
        spoken_end = heard[last_heard][2]
        missing = total - 1 - last_local
        if missing:
            room = max(0, next_heard - last_heard - 1)
            take = min(missing, room)
            if take:
                spoken_end = heard[last_heard + take][2]
            spoken_end += (missing - take) * per_char
        hits = found.get(i, [])
        out.append({"start": spoken_start - LEAD, "end": spoken_end + TAIL, "matched": True,
                    "ratio": round(len(hits) / total, 2),
                    # when the line's first and last words are actually said, without the padding
                    "spokenStart": round(max(0.0, spoken_start), 2), "spokenEnd": round(spoken_end, 2)})

    _fit_unmatched(out, lines)
    _tidy(out, duration)
    return out


def _fit_unmatched(out: list[dict], lines: list[dict]) -> None:
    """A line Whisper missed keeps its length, moved by the same shift as the nearest heard line before it."""
    shift = 0.0
    for i, r in enumerate(out):
        old = lines[i]
        if r["matched"]:
            if old.get("start") is not None:
                shift = r["start"] - float(old["start"])
            continue
        if r["start"] is None or r["end"] is None:
            continue
        r["start"] = float(r["start"]) + shift
        r["end"] = float(r["end"]) + shift


def _tidy(out: list[dict], duration: float | None) -> None:
    """Times in order, inside the video, and no overlap: where two lines touch, the cut falls between their words."""
    for i, r in enumerate(out):
        if r["start"] is None or r["end"] is None:
            continue
        r["start"] = max(0.0, r["start"])
        if duration:
            r["end"] = min(r["end"], duration)
        if i > 0 and out[i - 1]["end"] is not None and out[i - 1]["start"] is not None:
            prev = out[i - 1]
            if r["start"] < prev["start"] + 0.2:
                r["start"] = prev["start"] + 0.2
            if prev["end"] > r["start"] - GAP:
                # The two lines' padding overlaps: cut halfway between the last word said in the one and the first
                # word said in the other, so neither loses the end of its own words nor plays the start of the other's.
                said_end = prev.get("spokenEnd", prev["end"])
                said_start = r.get("spokenStart", r["start"])
                cut = max((said_end + said_start) / 2, prev["start"] + 0.2)
                prev["end"] = round(cut - GAP / 2, 2)
                r["start"] = max(r["start"], cut + GAP / 2)
        if r["end"] <= r["start"]:
            r["end"] = r["start"] + 0.8
        r["start"] = round(r["start"], 2)
        r["end"] = round(r["end"], 2)
    for i in range(len(out) - 1):  # rounding may have brought two lines back together
        if out[i]["end"] is not None and out[i + 1]["start"] is not None and out[i]["end"] > out[i + 1]["start"]:
            out[i]["end"] = out[i + 1]["start"]


def download_audio(video_id: str, folder: str, ydl_factory=None) -> str:
    """The video's audio track only (m4a or webm, no conversion), into ``folder``; its path."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id or ""):
        raise AlignError(400, "INVALID_VIDEO", "Mã video YouTube không hợp lệ.")
    if ydl_factory is None:
        from yt_dlp import YoutubeDL as ydl_factory  # noqa: N813
    opts = {"quiet": True, "no_warnings": True, "noprogress": True, "format": "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio",
            "outtmpl": os.path.join(folder, "audio.%(ext)s"), "max_filesize": MAX_AUDIO_BYTES,
            "match_filter": lambda info, *a, **k: "Video quá dài" if (info.get("duration") or 0) > MAX_SECONDS else None,
            "noplaylist": True}
    try:
        with ydl_factory(opts) as ydl:
            ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
    except Exception as exc:
        text = str(exc)
        if "429" in text or "Too Many Requests" in text:
            raise AlignError(429, "REQUEST_BLOCKED", "YouTube tạm chặn yêu cầu. Hãy thử lại sau ít phút.") from exc
        raise AlignError(404, "DOWNLOAD_FAILED", "Không tải được tiếng của video này.") from exc
    files = [f for f in os.listdir(folder) if f.startswith("audio.")]
    if not files:
        raise AlignError(422, "TOO_LONG_OR_EMPTY", f"Không lấy được tiếng (video dài quá {MAX_SECONDS / 60:.0f} phút hoặc không có tiếng).")
    return os.path.join(folder, files[0])


def align_video(video_id: str, lines: list[dict], transcriber, ydl_factory=None) -> dict:
    """Downloads the audio to a temporary folder, hears it, aligns the lines, and removes the audio."""
    with tempfile.TemporaryDirectory(prefix="yibi-align-") as folder:
        path = download_audio(video_id, folder, ydl_factory)
        duration, segments = transcriber.transcribe_segments(path, MAX_SECONDS)
    heard = heard_chars(segments)
    if not heard:
        raise AlignError(422, "NO_SPEECH", "Whisper không nghe thấy lời tiếng Trung trong video.")
    result = align(lines, heard, duration)
    matched = sum(1 for r in result if r["matched"])
    return {"duration": duration, "matched": matched, "lines": result}
