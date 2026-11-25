"""Cut a mock test recording into one clip per listening item, using what the recording says as marks.

Each item starts with its number read alone ("十六", "22") or at the head of the first line ("三，你觉得…"). A
passage shared by several questions is announced ("第29-30题是根据下面一段话") and becomes one clip for the group.
Numbers are searched in order inside each part, so a "一" inside a sentence is never taken. Numbers Whisper did not
hear (or misheard: "久" for 九, "时" for 十) are placed together: between two numbers that were heard, the missing
ones go to the longest silences, in time order. Such clips are flagged ``needsReview``.

overrides (optional, from a person checking by ear) fix a clip by its key: {"q02": {"start": 114.8},
"q29-30": {"transcript": "…"}, "q05": {"needsReview": false}}.
"""
from __future__ import annotations

import re
from pathlib import Path

import av
import numpy as np

DIGITS = "零一二三四五六七八九"
CN_PART = {1: "一", 2: "二", 3: "三", 4: "四", 5: "五"}
LEAD = 1.5        # at most this much before a mark is kept (the silence before the number)
GUESS_LEAD = 3.0  # a guessed mark keeps more, so an unheard number is not cut off
TAIL_PAD = 0.4    # the cut never comes closer than this to the next speech
KEEP_AFTER = 1.2  # silence kept after the last sound of an item (the paper's answering pause is dropped)

# What Whisper writes for a number read alone, when it gets it wrong.
HOMOPHONES = {
    "时": "十", "是": "十", "事": "十", "实": "十", "石": "十", "使": "十", "食": "十",
    "久": "九", "酒": "九", "就": "九", "期": "七", "其": "七", "起": "七", "奇": "七",
    "而": "二", "儿": "二", "耳": "二", "山": "三", "伞": "三", "死": "四", "思": "四",
    "无": "五", "午": "五", "舞": "五", "武": "五", "留": "六", "流": "六", "吧": "八", "把": "八",
    "衣": "一", "依": "一", "医": "一",
}


def cn(n: int) -> str:
    if n < 10:
        return DIGITS[n]
    if n < 20:
        return "十" + (DIGITS[n % 10] if n % 10 else "")
    if n < 100:
        return DIGITS[n // 10] + "十" + (DIGITS[n % 10] if n % 10 else "")
    return str(n)


def parse_number(text: str) -> int | None:
    """'16', '十六', '二十', '一百' → int; anything else → None."""
    if text.isdigit():
        return int(text)
    if not text or any(c not in DIGITS + "十百" for c in text):
        return None
    if text == "一百":
        return 100
    if "十" in text:
        tens, _, ones = text.partition("十")
        t = DIGITS.index(tens) if tens else 1
        o = DIGITS.index(ones) if ones else 0
        return t * 10 + o if len(tens) <= 1 and len(ones) <= 1 else None
    return DIGITS.index(text) if len(text) == 1 else None


def norm(text: str) -> str:
    return re.sub(r"[\s,，。.!！?？:：、\"“”'‘’-]", "", text)


NUMBER_HEAD = re.compile(r"^第?([0-9]{1,3}|[零一二三四五六七八九十]{1,4})题?(?:[,，。.、:：\s]+(.*)|$)", re.S)


def leading_number(text: str) -> tuple[int | None, str]:
    """('三，你觉得这件衬衫怎么样？') → (3, '你觉得这件衬衫怎么样？'); a lone '十六。' → (16, '')."""
    m = NUMBER_HEAD.match(text.strip())
    if not m:
        return None, text
    return parse_number(m.group(1)), (m.group(2) or "").strip()


def heard_number(seg: dict) -> int | None:
    """The number a segment starts with, allowing the usual mishearings when the segment is only the number."""
    n, _ = leading_number(seg["text"])
    if n is not None:
        return n
    short = norm(seg["text"])
    if 0 < len(short) <= 3:
        return parse_number("".join(HOMOPHONES.get(c, c) for c in short))
    return None


GROUP_HEAD = re.compile(r"^(?:现在开始)?第?(.{1,5}?)[到道至的\-–—～~](.{1,5}?)题")
BARRIER = re.compile(r"^(现在开始)?第.{1,6}?[到道至\-–—～~].{1,6}?题")
# The part's own announcement: "第二部分", "第20-35题 听短文 选择正确答案", "每题听一次", "现在开始第20题".
ANNOUNCE = re.compile(r"第.部分|^第.{1,6}题|听(对话|短文|一段话)|每题听|选择|请选出|现在开始")


def light(text: str) -> str:
    """Like norm, but keeps the dash of "第29-30题"."""
    return re.sub(r"[\s,，。.!！?？:：、\"“”'‘’]", "", text)


def group_announcement(segments: list[dict], i: int) -> tuple[int, int] | None:
    """"第29-30题是根据下面一段话", also when Whisper splits it in two lines or hears 到 as 的."""
    text = light(segments[i]["text"])
    m = GROUP_HEAD.match(text)
    if not m:
        return None
    tail = text[m.end():] + (light(segments[i + 1]["text"]) if i + 1 < len(segments) else "")
    if "根据" not in tail[:6]:
        return None
    a, b = parse_number(m.group(1)), parse_number(m.group(2))
    return (a, b) if a and b and a < b else None


# ── Times ─────────────────────────────────────────────────────────────────────

def speech_start(seg: dict) -> float:
    """Whisper sometimes pins the first word on earlier sound, far from the rest ("十 … 九", "听 … 力考试现在结束");
    then the speech really starts just before the second word."""
    words = seg.get("words") or []
    if len(words) >= 2 and words[1]["start"] - words[0]["end"] > 2:
        return max(seg["start"], words[1]["start"] - 0.4 * max(1, len(words[0]["w"])))
    return seg["start"]


def speech_end(seg: dict) -> float:
    words = seg.get("words") or []
    return words[-1]["end"] if words else seg["end"]


def boundary_before(segments: list[dict], i: int, lead: float = LEAD) -> float:
    """Cut point before segment i: in the silence after the previous speech, at most `lead` before i starts."""
    if i >= len(segments):
        return speech_end(segments[-1]) + TAIL_PAD if segments else 0.0
    begin = speech_start(segments[i])
    prev_end = speech_end(segments[i - 1]) if i > 0 else 0.0
    return max(prev_end + TAIL_PAD, begin - lead) if prev_end + TAIL_PAD < begin else (prev_end + begin) / 2


def gap_before(segments: list[dict], i: int) -> float:
    return speech_start(segments[i]) - speech_end(segments[i - 1]) if i > 0 else 0.0


def find_section_starts(segments: list[dict], parts: list[int]) -> dict[int, int]:
    """Index of the segment announcing each part ("第二部分…")."""
    found: dict[int, int] = {}
    after = 0
    for part in parts:
        for i in range(after, len(segments)):
            if norm(segments[i]["text"]).startswith(f"第{CN_PART[part]}部分"):
                found[part] = i
                after = i + 1
                break
    return found


def find_end(segments: list[dict]) -> int:
    return next((i for i, s in enumerate(segments) if re.search(r"听.考试现在结束", norm(s["text"]))), len(segments))


# ── Transcript of a clip ──────────────────────────────────────────────────────

def transcript_of(texts: list[str], twice: bool = True) -> tuple[str, bool]:
    """Items of HSK 1-3 are played twice; keep one playing. False when the two playings do not match."""
    texts = [t for t in texts if t.strip()]
    if not twice:
        return " ".join(texts), True
    keys = [norm(t) for t in texts]
    for k in range(1, len(keys) // 2 + 1):
        if keys[:k] == keys[k:2 * k]:
            return " ".join(texts[:k]), True
    # Whisper often drops a line of the second playing; a first half found again later still counts.
    half = (len(texts) + 1) // 2
    first = keys[:half]
    if len(texts) >= 3 and all(k in keys[half:] for k in first[1:]):
        return " ".join(texts[:half]), False
    return " ".join(texts), False


# ── Audio ─────────────────────────────────────────────────────────────────────

class Recording:
    def __init__(self, path: str | Path, rate: int = 44_100):
        self.rate = rate
        resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
        chunks = []
        with av.open(str(path)) as container:
            for frame in container.decode(audio=0):
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
        self.samples = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)

        # 50 ms loudness frames; "sound" is well above the quiet floor of this recording.
        hop = self.rate // 20
        frames = self.samples[: len(self.samples) // hop * hop].reshape(-1, hop)
        self.rms = np.sqrt((frames ** 2).mean(axis=1)) if len(frames) else np.zeros(1)
        self.peak = np.abs(frames).max(axis=1) if len(frames) else np.zeros(1)
        floor = float(np.percentile(self.rms, 20))
        self.threshold = max(floor * 6, float(np.percentile(self.rms, 90)) * 0.08, 1e-3)

    @property
    def duration(self) -> float:
        return len(self.samples) / self.rate

    def peaks(self) -> list[float]:
        """Loudness every 50 ms, 0..1, for drawing a waveform."""
        top = float(self.peak.max()) or 1.0
        return [round(float(v) / top, 3) for v in self.peak]

    def last_sound(self, start: float, end: float) -> float:
        """Time the last sound between start and end stops (start if the span is silent)."""
        a, b = int(start * 20), min(int(end * 20), len(self.rms))
        loud = np.nonzero(self.rms[a:b] > self.threshold)[0]
        return start if len(loud) == 0 else (a + loud[-1] + 1) / 20

    def save(self, start: float, end: float, path: Path, fade: float = 0.03) -> None:
        a, b = int(max(0, start) * self.rate), int(min(self.duration, end) * self.rate)
        clip = self.samples[a:b].copy()
        n = min(int(fade * self.rate), len(clip) // 2)
        if n:
            ramp = np.linspace(0, 1, n, dtype=np.float32)
            clip[:n] *= ramp
            clip[-n:] *= ramp[::-1]
        path.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(path), "w") as out:
            stream = out.add_stream("libmp3lame", rate=self.rate)
            stream.layout = "mono"
            stream.bit_rate = 64_000
            frame_size = 1152
            for i in range(0, len(clip), frame_size):
                part = clip[i:i + frame_size]
                frame = av.AudioFrame.from_ndarray(part.reshape(1, -1), format="flt", layout="mono")
                frame.sample_rate = self.rate
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode(None):
                out.mux(packet)


# ── Splitting ─────────────────────────────────────────────────────────────────

class Unit:
    """One clip to cut: a single question, or a group of questions on one passage."""

    def __init__(self, numbers: list[int], mark: int | None = None, group: bool = False):
        self.numbers = numbers
        self.mark = mark
        self.group = group
        self.guessed = False

    @property
    def key(self) -> str:
        a, b = self.numbers[0], self.numbers[-1]
        return f"q{a:02d}-{b:02d}" if self.group else f"q{a:02d}"


def place_marks(segments: list[dict], units: list[Unit], lo: int, hi: int, barriers: set[int]) -> None:
    """Finds each single question's spoken number in order, then places the missing ones."""
    after = lo + 1
    for k, u in enumerate(units):
        if u.group:
            after = u.mark + 1
            continue
        upper = next((v.mark for v in units[k + 1:] if v.group), hi)
        n = u.numbers[0]
        for i in range(after, upper):
            if i not in barriers and heard_number(segments[i]) == n:
                u.mark, after = i, i + 1
                break

    # Missing numbers between two known marks go, together, to the longest silences in between (time order kept).
    k = 0
    while k < len(units):
        if units[k].mark is not None:
            k += 1
            continue
        run_end = k
        while run_end < len(units) and units[run_end].mark is None:
            run_end += 1
        a = units[k - 1].mark if k > 0 else lo
        b = units[run_end].mark if run_end < len(units) else hi
        if k == 0:
            head = norm(" ".join(seg["text"] for seg in segments[lo:lo + 4]))
            if "例如" not in head:
                # No example: the first item follows the part's announcement directly.
                i = lo + 1
                while i < b and ANNOUNCE.search(light(segments[i]["text"])) and i not in [u.mark for u in units]:
                    i += 1
                if i < b:
                    units[0].mark, units[0].guessed = i, True
                    k += 1
                    continue
            # The example comes first; the questions start after "现在开始第…题" when it is said.
            a = max([a] + [i for i in barriers if a < i < b])
        candidates = [i for i in range(a + 1, b) if i not in barriers]
        scored = sorted(candidates, key=lambda i: -(gap_before(segments, i) + (3 if heard_number(segments[i]) else 0)))
        chosen = sorted(scored[: run_end - k])
        for u, i in zip(units[k:run_end], chosen):
            u.mark, u.guessed = i, True
        for u in units[k:run_end][len(chosen):]:   # not enough speech left: give up on these
            u.mark, u.guessed = None, True
        k = run_end


def split(exam: dict, segments: list[dict], rec: Recording, out: Path, overrides: dict | None = None,
          prefix: str | None = None) -> list[str]:
    """Cuts every listening item of ``exam`` (in place: audio, transcript, introAudio, listening groups) and writes
    the clips to out/audio/. Returns the problems a person should check by ear."""
    overrides = overrides or {}
    prefix = prefix or f"hsk{exam['level']}"
    listening = [s for s in exam["sections"] if s["skill"] == "listening"]
    for s in listening:   # splitting again starts from the paper alone
        s.pop("introAudio", None)
        s["groups"] = [g for g in s.get("groups", []) if not g["id"].startswith("a")]
        if not s["groups"]:
            del s["groups"]
        for q in s["questions"]:
            q.pop("audio", None)
            q.pop("transcript", None)
            if q.get("group", "").startswith("a"):
                del q["group"]
    starts = find_section_starts(segments, [s["part"] for s in listening])
    end_index = find_end(segments)
    problems: list[str] = []
    for s in listening:
        if s["part"] not in starts:
            problems.append(f"Không nghe thấy lời giới thiệu 第{CN_PART[s['part']]}部分")

    def save_clip(key: str, start: float, end: float, review: bool) -> dict:
        o = overrides.get(key, {})
        start, end = o.get("start", start), o.get("end", end)
        rel = f"audio/{prefix}_{key}.mp3"
        rec.save(start, end, out / rel)
        if "needsReview" in o:
            review = o["needsReview"]
        return {"file": rel, "start": round(start, 2), "end": round(end, 2), "needsReview": review}

    for k, s in enumerate(listening):
        lo = starts.get(s["part"], 0)
        hi = next((starts[t["part"]] for t in listening[k + 1:] if t["part"] in starts), end_index)
        head = norm(" ".join(seg["text"] for seg in segments[lo:lo + 6]))
        twice = "听一次" not in head
        numbers = [q["no"] for q in s["questions"]]

        groups: list[Unit] = []
        barriers: set[int] = set()
        for i in range(lo + 1, hi):
            g = group_announcement(segments, i)
            if g and g[0] in numbers and g[1] in numbers:
                groups.append(Unit(list(range(g[0], g[1] + 1)), i, group=True))
            elif BARRIER.match(light(segments[i]["text"])) and not light(segments[i]["text"]).startswith("第" + CN_PART.get(s["part"], "")):
                barriers.add(i)
        grouped = {n for g in groups for n in g.numbers}
        units = sorted(groups + [Unit([n]) for n in numbers if n not in grouped], key=lambda u: u.numbers[0])
        place_marks(segments, units, lo, hi, barriers)
        for u in units:
            if u.guessed:
                where = f" ở {speech_start(segments[u.mark]):.1f}s" if u.mark is not None else ""
                problems.append(f"{u.key}: không nghe rõ số câu, mốc được đoán theo khoảng lặng{where}")

        found = [u for u in units if u.mark is not None]
        stops = sorted({u.mark for u in found} | barriers | {hi})

        def stop_after(i: int) -> int:
            return next(j for j in stops if j > i)

        # The part's announcement and its example run until the first item.
        intro_start = boundary_before(segments, lo) if lo else 0.0
        first = min((u.mark for u in found), default=hi)
        cut_at = {u.mark: boundary_before(segments, u.mark, GUESS_LEAD if u.guessed else LEAD) for u in found}
        intro_end = cut_at.get(first) or (boundary_before(segments, first) if first < len(segments) else rec.duration)
        intro_end = min(intro_end, rec.last_sound(intro_start, intro_end) + KEEP_AFTER)
        s["introAudio"] = save_clip(f"L{s['part']}_intro", intro_start, intro_end, False)
        s["introAudio"].pop("needsReview", None)

        by_no = {q["no"]: q for q in s["questions"]}
        for u in units:
            if u.mark is None:
                problems.append(f"{u.key}: không tìm được đoạn audio")
                continue
            start = cut_at[u.mark]
            j = stop_after(u.mark)
            end = cut_at.get(j) or (boundary_before(segments, j) if j < len(segments) else rec.duration)
            end = min(end, rec.last_sound(start, end) + KEEP_AFTER)

            content = segments[u.mark + (1 if u.group else 0): j]
            texts = []
            for seg in content:
                n, rest = leading_number(seg["text"])
                texts.append(rest if (n in u.numbers and not u.group) else seg["text"])
            text, clean = transcript_of(texts, twice)
            o = overrides.get(u.key, {})
            text = o.get("transcript", text)
            lo_len, hi_len = (10, 300) if u.group else (3, 60)
            review = u.guessed or not clean or not (lo_len <= end - start <= hi_len)
            clip = save_clip(u.key, start, end, review)
            if not clean and "needsReview" not in o:
                problems.append(f"{u.key}: hai lần đọc không khớp nhau trong bản nhận dạng, cần nghe lại lời thoại")
            if not (lo_len <= end - start <= hi_len) and "needsReview" not in o:
                problems.append(f"{u.key}: đoạn dài {end - start:.0f}s, bất thường")

            if not u.group:
                q = by_no[u.numbers[0]]
                q["audio"], q["transcript"] = clip, text
            elif not any(not g.get("audio") for g in s.get("groups", [])):
                gid = f"a{u.numbers[0]}"
                s.setdefault("groups", []).append({"id": gid, "range": [u.numbers[0], u.numbers[-1]],
                                                   "audio": clip, "transcript": text})
                for n in u.numbers:
                    by_no[n]["group"] = gid
            else:   # the part already has groups from the paper: give each question the shared clip
                for n in u.numbers:
                    by_no[n]["audio"], by_no[n]["transcript"] = dict(clip), text

    # Clips a person has checked (overrides: "needsReview": false) no longer appear in the list.
    checked = {k for k, v in overrides.items() if v.get("needsReview") is False}
    problems = [p for p in problems if p.split(":")[0] not in checked]
    exam["audio"] = {"duration": round(rec.duration, 2), "problems": problems}
    return problems


def clips_of(exam: dict) -> list[dict]:
    """Every clip of a paper with its key, for re-cutting after a person moved the marks."""
    out = []
    for s in exam["sections"]:
        if s.get("introAudio"):
            out.append({"key": f"L{s['part']}_intro", "audio": s["introAudio"]})
        for g in s.get("groups", []):
            if g.get("audio"):
                out.append({"key": f"q{g['range'][0]:02d}-{g['range'][1]:02d}", "audio": g["audio"]})
        for q in s["questions"]:
            if q.get("audio") and not q.get("group", "").startswith("a"):
                out.append({"key": f"q{q['no']:02d}", "audio": q["audio"]})
    return out
