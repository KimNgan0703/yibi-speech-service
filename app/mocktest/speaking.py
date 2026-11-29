"""HSK 口语 (speaking) sample papers: the PDF gives the parts, timings, questions and pictures; the recording gives
the sentences to repeat and the passages to retell, which the PDF does not print.

A paper has three parts (HSK 3.0 口语):
  level 3:   听后重复 (repeat a sentence, 8) · 看图说话 (one sentence per picture, 5) · 回答问题 (2)
  level 4–6: 听后复述 (retell a passage, 2) · 看图说话 (a talk about a set of pictures, 1) · 回答问题 (2)
Questions are ``{"type": "speak", "kind": REPEAT | RETELL | PICTURE | ANSWER}`` with prepSeconds, answerSeconds and
expectedChars (how much a full answer says, for scoring free speech by length until it is graded otherwise).
"""
from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from . import audio
from .paper import PaperError

CN_LEVEL = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
KINDS = {"听后重复": "REPEAT", "听后复述": "RETELL", "看图说话": "PICTURE", "回答问题": "ANSWER"}
LAYOUT = {"REPEAT": "listen_repeat", "RETELL": "listen_retell", "PICTURE": "picture_talk", "ANSWER": "answer_question"}
PART_HEAD = re.compile(r"第\s*(\d+)\s*[～~\-–—]?\s*(\d+)?\s*题\s*[：:]\s*(听后重复|听后复述|看图说话|回答问题)")
PROMPT = re.compile(r"^(\d{1,2})\s*[．.、]\s*(.+?)\s*（\s*准备时间\s*([\d.]+)\s*分钟\s*[，,]\s*回答时间\s*([\d.]+)\s*分钟\s*）", re.S)
MIN_PICTURE = 60   # points; smaller pictures are the number badges of a picture set


class SpeakingError(PaperError):
    """A speaking PDF that cannot be used; shown to the admin like any unreadable paper."""


def is_speaking(pdf_path: str | Path) -> bool:
    """True for an HSK 口语 paper; False for anything else, including a file that is not a PDF (the written-paper
    reader then reports that)."""
    try:
        with pymupdf.open(stream=Path(pdf_path).read_bytes(), filetype="pdf") as doc:
            return len(doc) > 0 and "口语" in doc[0].get_text()
    except Exception:
        return False


def _seconds(text: str | None) -> int:
    """'10 秒' → 10, '1.5 分钟' → 90."""
    if not text:
        return 0
    m = re.search(r"([\d.]+)\s*(秒|分钟)", text)
    if not m:
        return 0
    value = float(m.group(1))
    return int(round(value * 60 if m.group(2) == "分钟" else value))


def read_cover(doc: pymupdf.Document) -> dict:
    text = re.sub(r"\s+", "", doc[0].get_text())
    m = re.search(r"HSK[（(]([一二三四五六七八九])级[）)]口语", text)
    level = CN_LEVEL.get(m.group(1)) if m else None
    total = re.search(r"全部考试约(\d+)分钟", text)
    count = re.search(r"共(\d+)题", text)
    return {"level": level, "totalMinutes": int(total.group(1)) if total else None,
            "questionCount": int(count.group(1)) if count else None}


def inspect(pdf_path: str | Path) -> dict:
    with pymupdf.open(stream=Path(pdf_path).read_bytes(), filetype="pdf") as doc:
        cover = read_cover(doc)
        cover["skills"] = {"speaking": {"minutes": cover["totalMinutes"]}} if cover["totalMinutes"] else {}
        return {"pages": len(doc), "hasText": len(doc[0].get_text().strip()) > 50, "hasAnswers": True, "cover": cover,
                "level": cover["level"], "supported": cover["level"] is not None, "exam": "speaking"}


def extract(pdf_path: str | Path, out_dir: str | Path) -> dict:
    """The paper without the heard words (see :func:`split`); pictures go to out_dir/img/."""
    out = Path(out_dir)
    (out / "img").mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf_path) as doc:
        cover = read_cover(doc)
        level = cover["level"]
        if not level:
            raise SpeakingError("Không nhận ra cấp HSK 口语 trên bìa đề.")
        prefix = f"hskk{level}"
        page = doc[1] if len(doc) > 1 else doc[0]
        text = page.get_text()
        flat = re.sub(r"[ \t]+", " ", text)

        sections = []
        heads = list(PART_HEAD.finditer(flat))
        if not heads:
            raise SpeakingError("Không tìm thấy các phần của đề (第1～8题：听后重复…).")
        problems: list[str] = []
        for part, m in enumerate(heads, start=1):
            first = int(m.group(1))
            last = int(m.group(2) or m.group(1))
            kind = KINDS[m.group(3)]
            body = flat[m.end(): heads[part].start() if part < len(heads) else len(flat)]
            timing = body.split("\n")[0:3]
            timing_text = " ".join(timing)
            each = re.search(r"每题\s*([\d.]+\s*(?:秒|分钟))", timing_text)
            prep = re.search(r"准备时间\s*([\d.]+\s*分钟)", timing_text)
            answer = re.search(r"(?:答题|回答)时间\s*([\d.]+\s*分钟)", timing_text)
            section = {"skill": "speaking", "part": part, "layout": LAYOUT[kind], "range": [first, last],
                       "instructionZh": f"{m.group(3)}", "questions": []}
            for no in range(first, last + 1):
                q = {"no": no, "type": "speak", "kind": kind,
                     "prepSeconds": _seconds(prep.group(1)) if prep and kind != "ANSWER" else 0,
                     "answerSeconds": _seconds(each.group(1)) if each else _seconds(answer.group(1)) if answer else 0}
                section["questions"].append(q)
            if kind == "ANSWER":
                _read_prompts(body, section, problems)
            sections.append(section)

        _read_pictures(page, sections, out, prefix, problems)
        for s in sections:
            for q in s["questions"]:
                q["expectedChars"] = expected_chars(q, level)

        numbers = [q["no"] for s in sections for q in s["questions"]]
        if cover["questionCount"] and cover["questionCount"] != len(numbers):
            problems.append(f"Bìa ghi {cover['questionCount']} câu, đọc được {len(numbers)} câu")
        return {"id": Path(str(pdf_path)).stem, "exam": "speaking", "level": level,
                "cover": {"totalMinutes": cover["totalMinutes"], "questionCount": cover["questionCount"],
                          "skills": {"speaking": {"minutes": cover["totalMinutes"]}}},
                "sections": sections, "problems": problems}


def _read_prompts(body: str, section: dict, problems: list[str]) -> None:
    # A question runs over lines ("…（准备时\n间3.5 分钟…）"): join them before reading.
    joined = re.sub(r"\s*\n\s*", "", body)
    found = {}
    for m in re.finditer(r"(\d{1,2})\s*[．.]\s*(.+?（\s*准备时间[^）]*）)", joined):
        pm = PROMPT.match(f"{m.group(1)}．{m.group(2)}")
        if pm:
            found[int(pm.group(1))] = (pm.group(2).strip(), _seconds(pm.group(3) + "分钟"), _seconds(pm.group(4) + "分钟"))
    for q in section["questions"]:
        if q["no"] in found:
            q["prompt"], q["prepSeconds"], q["answerSeconds"] = found[q["no"]]
        else:
            problems.append(f"Câu {q['no']}: không đọc được câu hỏi")


def _read_pictures(page: pymupdf.Page, sections: list[dict], out: Path, prefix: str, problems: list[str]) -> None:
    rects = []
    for img in page.get_images(full=True):
        for r in page.get_image_rects(img[0]):
            if r.width >= MIN_PICTURE and r.height >= MIN_PICTURE:
                rects.append(r)
    # Reading order: rows top to bottom (pictures of a row start within 30 points), then left to right.
    rects.sort(key=lambda r: (r.y0, r.x0))
    rows: list[list[pymupdf.Rect]] = []
    for r in rects:
        if rows and abs(rows[-1][0].y0 - r.y0) < 30:
            rows[-1].append(r)
        else:
            rows.append([r])
    ordered = [r for row in rows for r in sorted(row, key=lambda r: r.x0)]
    pictures = [s for s in sections if s["layout"] == "picture_talk"]
    if not pictures:
        return
    questions = [q for s in pictures for q in s["questions"]]
    files = []
    for i, r in enumerate(ordered, start=1):
        rel = f"img/{prefix}_pic{i}.png"
        page.get_pixmap(clip=r, dpi=200).save(out / rel)
        files.append(rel)
    if len(questions) == len(files):        # one picture per question (level 3)
        for q, f in zip(questions, files):
            q["image"] = f
    elif len(questions) == 1 and files:     # one talk about a set of pictures (level 4–6)
        questions[0]["images"] = files
    else:
        problems.append(f"Có {len(files)} tranh cho {len(questions)} câu nhìn tranh nói: cần gán tranh bằng tay")
        if files:
            questions[0]["images"] = files


def expected_chars(q: dict, level: int) -> int:
    """How many characters a full answer has, for scoring by length: a short sentence for a level 3 picture, else
    about one and a half characters a second of the answer time."""
    if q["kind"] == "PICTURE" and q["answerSeconds"] <= 20:
        return 10
    if q["kind"] in ("REPEAT", "RETELL"):
        return 0  # judged against the words heard
    return max(10, int(q["answerSeconds"] * 1.5))


# ── Recording ─────────────────────────────────────────────────────────────────

START_FIRST = re.compile(r"现在开始第一题")
PART_END = re.compile(r"(第.{1,4}[到至].{1,4}题结束|现在开始(准备)?第.{1,3}题|第.{1,3}题你会看到)")
CLEAN_HEAD = re.compile(r"^\s*(?:第?[0-9一二三四五六七八九十]{1,3}题?\s*[,，。.、:：]\s*)")


def split(exam: dict, segments: list[dict], rec: audio.Recording, out: Path) -> list[str]:
    """Cuts the instructions and each sentence or passage to hear, and writes the words heard as each question's
    reference (to check by ear: Whisper writes 自行车 as 次行车 now and then). Returns the problems found."""
    problems: list[str] = []
    prefix = f"hskk{exam['level']}"
    heard = [s for s in exam["sections"] if s["layout"] in ("listen_repeat", "listen_retell")]
    if not heard:
        return problems
    section = heard[0]
    questions = section["questions"]
    start = next((i for i, s in enumerate(segments) if START_FIRST.search(audio.norm(s["text"]))), None)
    if start is None:
        problems.append("Không nghe thấy “现在开始第一题”: cần cắt audio phần 1 bằng tay")
        return problems

    # The part's instructions: from "好，现在开始第一到八题" (a few lines before) to "现在开始第一题".
    intro_from = start
    while intro_from > 0 and intro_from > start - 4 and "开始第一到" not in audio.norm(segments[intro_from]["text"]) \
            and "开始第一至" not in audio.norm(segments[intro_from]["text"]):
        intro_from -= 1
    section["introAudio"] = _clip(rec, out, f"{prefix}_L1_intro", audio.speech_start(segments[intro_from]) - 0.3,
                                  audio.speech_end(segments[start]) + 0.4, False)

    # What is heard until the part ends.
    end = next((i for i in range(start + 1, len(segments)) if PART_END.search(audio.norm(segments[i]["text"]))), len(segments))
    items: list[list[dict]] = []
    numbered = False   # the item just begun with a number said alone ("一"), its words come next
    for seg in segments[start + 1:end]:
        short = audio.norm(seg["text"])
        if short in FILLERS:
            continue
        n, _ = audio.leading_number(seg["text"])
        alone = n is not None and len(short) <= 2
        gap = seg["start"] - (items[-1][-1]["end"] if items else 0)
        if numbered or not (not items or n is not None or section["layout"] == "listen_repeat" or gap > 12):
            items[-1].append(seg)
        else:
            items.append([seg])
        numbered = alone
    if len(items) != len(questions):
        problems.append(f"Phần 1: nghe được {len(items)} đoạn cho {len(questions)} câu, cần kiểm tra bằng tay")
    for q, segs in zip(questions, items):
        q["reference"] = _words(segs)
        begin = audio.speech_start(segs[0]) - 0.3
        finish = audio.speech_end(segs[-1]) + 0.5
        q["audio"] = _clip(rec, out, f"{prefix}_q{q['no']:02d}", begin, finish, True)
    return problems


FILLERS = {"好", "好的", "嗯"}
PUNCT_END = "，。！？；：,.!?;:、"


def _words(segs: list[dict]) -> str:
    """The words heard, without the leading number, and with commas where Whisper left lines unpunctuated."""
    parts = []
    for i, seg in enumerate(segs):
        text = seg["text"].strip()
        if i == 0:
            text = CLEAN_HEAD.sub("", text)
            n, rest = audio.leading_number(text)
            if n is not None and len(audio.norm(text)) <= 2:
                continue   # the number said alone
        if text:
            parts.append(text)
    out = ""
    for part in parts:
        if out and out[-1] not in PUNCT_END:
            out += "，"
        out += part
    if out and out[-1] not in "。！？.!?":
        out = out.rstrip("，,") + "。"
    return out.replace(",", "，").replace("?", "？").replace("!", "！")


def _clip(rec: audio.Recording, out: Path, name: str, start: float, end: float, review: bool) -> dict:
    rel = f"audio/{name}.mp3"
    rec.save(max(0.0, start), end, out / rel)
    return {"file": rel, "start": round(max(0.0, start), 2), "end": round(end, 2), "needsReview": review}
