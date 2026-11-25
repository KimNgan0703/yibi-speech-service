"""Turn an HSK 3.0 sample paper (PDF with a text layer) into JSON: parts, questions, options, pictures, answers.

The paper is read word by word with coordinates (PyMuPDF), not as plain text: on HSK 1-2 the pinyin line sits
above each Chinese line, pictures are matched to their A/B/C label by position, and HSK 4-6 print listening options
in two columns. Each layout of a part ("pictures above A/B/C", "word bank", "passage with blanks"…) has a handler;
LAYOUTS says which part of which level uses which. Anything that does not add up (missing answer, wrong count, a
picture nobody uses) is listed in ``problems`` instead of being guessed.

Output shape (what the app reads):
  section  {skill, part, layout, range, instructionZh?, sharedOptions?, groups?, example?, questions}
  group    {id, range, passage?, sharedOptions?, images?}          — a passage, or a block with its own options
  question {no, type?, question?, passage?, options? | optionsFrom: "shared" | "group", group?, answer, ...}
           type "fill"  (write the character for the pinyin in the blank; answer is text, auto-scored)
           type "write" (open writing: word + picture, or an essay prompt; reference answer, not auto-scored)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

LABELS = set("ABCDEF")
CN_NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
SKILLS = {"听力": "listening", "阅读": "reading", "书写": "writing", "写作": "writing"}

L, R, W = "listening", "reading", "writing"

# (skill, part) → layout. A level is supported when every part of its paper is listed here.
LAYOUTS: dict[int, dict[tuple[str, int], str]] = {
    1: {
        (L, 1): "image_choice",       # hear a phrase, pick picture A/B/C
        (L, 2): "text_choice",        # hear a question, pick reply A/B/C
        (L, 3): "shared_images",      # hear a dialogue, pick from pictures A-F
        (L, 4): "text_choice",        # hear a passage + question, pick A/B/C
        (R, 1): "shared_images",      # read a sentence, pick picture A-F
        (R, 2): "shared_text_right",  # match question to reply A-F (right column)
        (R, 3): "word_bank",          # fill the blank from words A-F
        (R, 4): "passage_choice",     # read, answer ★ with A/B/C
    },
    2: {
        (L, 1): "image_choice", (L, 2): "shared_images", (L, 3): "text_choice",
        (R, 1): "shared_images", (R, 2): "word_bank", (R, 3): "shared_text", (R, 4): "passage_choice",
        (W, 1): "radical_choice",     # pick the missing part of a character from A-F
        (W, 2): "fill_char",          # write the character for the pinyin in the blank
    },
    3: {
        (L, 1): "shared_images", (L, 2): "text_choice", (L, 3): "text_choice",
        (R, 1): "shared_text", (R, 2): "word_bank", (R, 3): "passage_choice",
        (W, 1): "fill_char",
        (W, 2): "picture_word",       # make a sentence with the word about the picture
    },
    4: {
        (L, 1): "text_choice", (L, 2): "text_choice",
        (R, 1): "word_bank", (R, 2): "passage_choice",
        (R, 3): "cloze_shared",       # passage with numbered gaps, sentences A-F shared by the gaps
        (W, 1): "picture_word", (W, 2): "essay",
    },
    5: {
        (L, 1): "text_choice", (L, 2): "text_choice",
        (R, 1): "cloze_choice",       # passage with numbered gaps, each gap has its own A-D
        (R, 2): "ordering",           # put paragraphs A-E in order
        (R, 3): "group_choice",       # passage followed by several questions
        (W, 1): "essay", (W, 2): "essay",
    },
    6: {
        (L, 1): "text_choice", (L, 2): "text_choice", (L, 3): "text_choice",
        (R, 1): "cloze_choice", (R, 2): "cloze_shared", (R, 3): "group_choice",
        (W, 1): "essay", (W, 2): "essay",
    },
}
SUPPORTED_LEVELS = sorted(LAYOUTS)

RIGHT_COLUMN_X = 370   # HSK 1 reading part 2: replies A-F sit in the right column
ROW_KINDS = ("text", "label", "num", "check", "star")


class PaperError(Exception):
    """The PDF cannot be read as a sample paper at all (scanned, no answer page, unknown level)."""


@dataclass(eq=False)
class Span:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    size: float
    font: str
    kind: str = "text"
    pinyin: list["Span"] = field(default_factory=list)
    col: int = 0
    band: float | None = None   # top of the two-column band this span belongs to

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass(eq=False)
class Image:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    used: bool = False

    @property
    def small(self) -> bool:   # glyph pictures (radicals) and decorations, not answer pictures
        return self.x1 - self.x0 <= 30 or self.y1 - self.y0 <= 30

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass(eq=False)
class Row:
    page: int
    y: float
    spans: list[Span]
    col: int = 0
    band: float | None = None

    def text(self) -> str:
        return "".join(s.text for s in self.spans if s.kind == "text").strip()

    def full(self) -> str:
        return "".join(s.text for s in self.spans).replace(" ", "")

    @property
    def y0(self) -> float:
        return min(s.y0 for s in self.spans)

    @property
    def y1(self) -> float:
        return max(s.y1 for s in self.spans)

    def has(self, kind: str) -> bool:
        return any(s.kind == kind for s in self.spans)


# ── Reading the PDF ───────────────────────────────────────────────────────────

def classify(span: Span) -> str:
    t = span.text.strip()
    if "PinYin" in span.font:
        return "pinyin"
    if t == "√":
        return "check"
    if t == "★":
        return "star"
    if span.size < 11:  # pinyin-line punctuation, page footers
        return "small"
    if "TimesNewRoman" in span.font and span.size >= 11.5 and t in LABELS:
        return "label"
    return "text"


def split_marks(span: Span) -> list[Span]:
    """'跳舞√', '★会议…', 'A 2012': a check mark, star or option letter printed in the same run as its text."""
    t = span.text
    m = re.fullmatch(r"([A-F])\s+(\S.*)", t)
    if m and "TimesNewRoman" in span.font:
        w = span.size * 0.75
        return [Span(span.page, span.x0, span.y0, span.x0 + w, span.y1, m.group(1), span.size, span.font),
                Span(span.page, span.x0 + w + 2, span.y0, span.x1, span.y1, m.group(2), span.size, span.font)]
    for mark in ("★", "√"):
        i = t.find(mark)
        if i < 0 or t == mark:
            continue
        per = (span.x1 - span.x0) / max(1, len(t))
        out = []
        if t[:i].strip():
            out.append(Span(span.page, span.x0, span.y0, span.x0 + per * i, span.y1, t[:i].strip(), span.size, span.font))
        out.append(Span(span.page, span.x0 + per * i, span.y0, span.x0 + per * (i + 1), span.y1, mark, span.size, span.font))
        if t[i + 1:].strip():
            out.append(Span(span.page, span.x0 + per * (i + 1), span.y0, span.x1, span.y1, t[i + 1:].strip(), span.size, span.font))
        return [p for part in out for p in split_marks(part)]
    return [span]


def read_spans(doc: pymupdf.Document, pages: range) -> tuple[list[Span], list[Image]]:
    spans: list[Span] = []
    images: list[Image] = []
    for pn in pages:
        page = doc[pn]
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for s in line["spans"]:
                    if not s["text"].strip():
                        continue
                    x0, y0, x1, y1 = s["bbox"]
                    for span in split_marks(Span(pn, x0, y0, x1, y1, s["text"].strip(), s["size"], s["font"])):
                        span.kind = classify(span)
                        spans.append(span)
        for info in page.get_image_info():
            x0, y0, x1, y1 = info["bbox"]
            if pn > 0 and (x1 - x0) > 4 and (y1 - y0) > 4 and (x1 - x0) < 400:  # skip the cover and full-page art
                images.append(Image(pn, x0, y0, x1, y1))
    mark_numbers(spans)
    mark_speakers(spans)
    attach_pinyin(spans)
    assign_columns(spans)
    return spans, images


def same_line(a: Span, b: Span, tol: float = 5) -> bool:
    return a.page == b.page and abs(a.cy - b.cy) < tol


def mark_numbers(spans: list[Span]) -> None:
    """A question number is a digit run followed by '．' or '.' ("12．", "41."). A run right after '～' ends a range
    ("41～45.") and a run without the dot is a gap number inside a passage or plain text."""
    for s in spans:
        if s.kind != "text" or s.size < 11.5:
            continue
        m = re.fullmatch(r"(\d{1,3})([．.])?", s.text)
        if not m:
            continue
        if any(o.text.endswith("～") and same_line(o, s) and -1 <= s.x0 - o.x1 < 4 for o in spans):
            continue
        if m.group(2):
            s.text, s.kind = m.group(1), "num"
            continue
        dot = next((o for o in spans if o.text[:1] in "．." and o is not s and same_line(o, s)
                    and -2 <= o.x0 - s.x1 < 6), None)
        if dot is not None:
            s.kind = "num"
            rest = dot.text[1:].strip()
            if rest:   # "．A：" — the speaker after the dot stays text
                dot.text, dot.x0 = rest, dot.x0 + (dot.x1 - dot.x0) / max(1, len(dot.text))
            else:
                dot.kind = "small"


def mark_speakers(spans: list[Span]) -> None:
    """In a dialogue the speakers are 'A：' / 'B：'; such a letter is text, not an answer label."""
    for s in spans:
        if s.kind == "label" and any(o.page == s.page and o.text.startswith("：") and abs(o.cy - s.cy) < 5
                                     and -2 <= o.x0 - s.x1 < 4 for o in spans):
            s.kind = "text"


def attach_pinyin(spans: list[Span]) -> None:
    """Each pinyin word belongs to the Chinese word just below it that it overlaps most."""
    texts = [s for s in spans if s.kind == "text"]
    for p in (s for s in spans if s.kind == "pinyin"):
        best, best_overlap = None, 0.0
        for t in texts:
            if t.page != p.page or not (5 <= t.y0 - p.y0 <= 22):
                continue
            overlap = min(p.x1, t.x1) - max(p.x0, t.x0)
            if overlap > best_overlap:
                best, best_overlap = t, overlap
        if best is not None:
            best.pinyin.append(p)


def assign_columns(spans: list[Span]) -> None:
    """HSK 4-6 print listening options (and some writing items) in two columns: question numbers both near the left
    margin and past the middle. Inside that band each column is read top to bottom before the next."""
    for page in sorted({s.page for s in spans}):
        on_page = [s for s in spans if s.page == page]
        nums = [s for s in on_page if s.kind == "num"]
        right = [n for n in nums if n.x0 > 280]
        if not right or not any(n.x0 < 200 for n in nums):
            continue
        boundary = min(n.x0 for n in right) - 4
        top = min(n.y0 for n in nums) - 12
        bottom = max(s.y1 for s in on_page if s.kind in ROW_KINDS and s.x0 >= boundary and s.y0 >= top)
        for s in on_page:
            if top <= s.cy <= bottom + 2:
                s.band = top
                s.col = 1 if s.x0 >= boundary else 0


def build_rows(spans: list[Span]) -> list[Row]:
    rows: list[Row] = []
    ordered = sorted((s for s in spans if s.kind in ROW_KINDS),
                     key=lambda s: (s.page, s.band if s.band is not None else s.cy, s.col, s.cy, s.x0))
    for s in ordered:
        last = rows[-1] if rows else None
        if last and last.page == s.page and last.col == s.col and last.band == s.band and abs(last.y - s.cy) < 6:
            last.spans.append(s)
        else:
            rows.append(Row(s.page, s.cy, [s], s.col, s.band))
    for r in rows:
        r.spans.sort(key=lambda s: s.x0)
    return rows


def join(spans: list[Span]) -> tuple[str, str]:
    """Chinese text and its pinyin (words separated by spaces) for a run of spans."""
    words = [s for s in spans if s.kind == "text"]
    text = "".join(s.text for s in words)
    pinyin = " ".join(p.text for s in words for p in sorted(s.pinyin, key=lambda p: p.x0))
    return clean(text), pinyin.strip()


def clean(text: str) -> str:
    text = text.replace("√", "").strip()
    return re.sub(r"（\s*）", "（　）", text)


# ── Cover and answers ─────────────────────────────────────────────────────────

LEVEL_NAMES = {"一级": 1, "二级": 2, "三级": 3, "四级": 4, "五级": 5, "六级": 6}


def read_cover(doc: pymupdf.Document) -> dict:
    """Level, number of questions and minutes per skill, as printed on the cover ("听力（20 题，约12 分钟）")."""
    text = re.sub(r"\s+", "", doc[0].get_text()) if len(doc) else ""
    level = next((v for k, v in LEVEL_NAMES.items() if f"HSK（{k}）" in text), None)
    if level is None and re.search(r"HSK（七[—–-]?九级）|七至九级|7-9级", text):
        level = 7
    skills = {}
    for name, count, minutes in re.findall(r"(听力|阅读|书写|写作)（(\d+)题，约?(\d+)分钟）", text):
        skills[SKILLS[name]] = {"questions": int(count), "minutes": int(minutes)}
    total = re.search(r"全部考试约(\d+)分钟", text)
    count = re.search(r"共(\d+)题", text)
    return {"level": level, "skills": skills, "totalMinutes": int(total.group(1)) if total else None,
            "questionCount": int(count.group(1)) if count else None}


def find_answer_page(doc: pymupdf.Document) -> int | None:
    return next((i for i in range(len(doc)) if "样卷答案" in doc[i].get_text()), None)


def read_answers(doc: pymupdf.Document, first_page: int) -> dict[str, list[tuple[int, str]]]:
    """Answers per skill in printed order: {"listening": [(1, "B"), …], "writing": [(66, "姐姐羽毛球…"), …]}."""
    text = "\n".join(doc[i].get_text() for i in range(first_page, len(doc)))
    out: dict[str, list[tuple[int, str]]] = {}
    skill = "listening"
    for m in re.finditer(r"[一二三四]、\s*(听力|阅读|书写|写作)|(\d+)[．.]\s*(?!\d)(?=\S)([^\n]+)", text):
        if m.group(1):
            skill = SKILLS[m.group(1)]
            continue
        out.setdefault(skill, []).append((int(m.group(2)), m.group(3).strip()))
    return out


def inspect(pdf_path: str | Path) -> dict:
    """Quick checks for an upload form: is there text to read, an answer page, which level, is it supported."""
    try:   # opened from memory: on Windows a failed open would keep the file locked
        doc = pymupdf.open(stream=Path(pdf_path).read_bytes(), filetype="pdf")
    except Exception as exc:  # not a PDF, or damaged
        raise PaperError("File không phải PDF hoặc bị hỏng.") from exc
    with doc:
        chars = sum(len(doc[i].get_text().strip()) for i in range(min(len(doc), 6)))
        cover = read_cover(doc) if chars else {"level": None, "skills": {}, "totalMinutes": None, "questionCount": None}
        level = cover["level"]
        return {
            "pages": len(doc),
            "hasText": chars > 200,
            "hasAnswers": find_answer_page(doc) is not None,
            "cover": cover,
            "level": level,
            "supported": level in LAYOUTS,
        }


# ── Sections ──────────────────────────────────────────────────────────────────

@dataclass(eq=False)
class Group:
    first: int = 0
    last: int = 0
    kind: str = "range"           # "range": a block of questions under 第N～M题; "passage": N～M．with a text
    rows: list[Row] = field(default_factory=list)
    start: tuple[int, float] = (0, 0.0)
    end: tuple[int, float] = (10_000, 0.0)


@dataclass(eq=False)
class Section:
    skill: str
    part: int
    explicit: bool                # announced by 第N部分 (else one part per 第N题 line, as in HSK 5-6 writing)
    groups: list[Group] = field(default_factory=list)
    instruction: str = ""

    @property
    def first(self) -> int:
        return min((g.first for g in self.groups if g.first), default=0)

    @property
    def last(self) -> int:
        return max((g.last for g in self.groups if g.last), default=0)


DIVIDER = re.compile(r"-{5,}|下面是(阅读|书写|写作)部分|请在(阅读|书写|写作)考试开始后作答")


def split_sections(rows: list[Row]) -> list[Section]:
    sections: list[Section] = []
    skill = None
    for row in rows:
        text, full = row.text(), row.full()
        if DIVIDER.fullmatch(text):
            continue
        m = re.fullmatch(r"[一二三四]、(听力|阅读|书写|写作)", text)
        if m:
            skill = SKILLS[m.group(1)]
            continue
        if skill is None:
            continue   # the cover
        m = re.fullmatch(r"第([一二三四五六七])部分", text)
        if m:
            sections.append(Section(skill, CN_NUM[m.group(1)], explicit=True))
            continue
        m = re.match(r"第(\d+)(?:～(\d+))?题(?:[：:](.*))?$", full)
        if m:
            first, last = int(m.group(1)), int(m.group(2) or m.group(1))
            sec = sections[-1] if sections and sections[-1].skill == skill else None
            if sec is None or (not sec.explicit and sec.groups):
                sec = Section(skill, sum(1 for s in sections if s.skill == skill) + 1, explicit=False)
                sections.append(sec)
            sec.groups.append(Group(first, last, "range", start=(row.page, row.y0)))
            if m.group(3) and not sec.instruction:
                sec.instruction = m.group(3).strip()
            continue
        m = re.fullmatch(r"(\d+)～(\d+)[．.]", full)
        if m and sections:
            sections[-1].groups.append(Group(int(m.group(1)), int(m.group(2)), "passage", start=(row.page, row.y0)))
            continue
        if sections:
            sec = sections[-1]
            if not sec.groups:
                sec.groups.append(Group(start=(row.page, row.y0)))
            sec.groups[-1].rows.append(row)
    # A range line only announcing passages ("第58～64题" before "58～60．") holds no rows of its own.
    all_groups = []
    for sec in sections:
        if any(g.kind == "passage" for g in sec.groups):
            sec.groups = [g for g in sec.groups if g.rows or g.kind == "passage"]
        all_groups += sec.groups
    for a, b in zip(all_groups, all_groups[1:]):
        a.end = b.start
    return sections


def blocks_of(rows: list[Row]) -> tuple[list[Row], list[Row], dict[int, list[Row]]]:
    """Rows before the example (shared options or a passage), the example's rows, and each question's rows."""
    preamble: list[Row] = []
    example: list[Row] = []
    questions: dict[int, list[Row]] = {}
    current = preamble
    for row in rows:
        num = next((s for s in row.spans if s.kind == "num"), None)
        if any(s.text.startswith("例如") for s in row.spans):
            current = example
        elif num is not None:
            current = questions.setdefault(int(num.text), [])
        current.append(row)
    return preamble, example, questions


def options_in(rows: list[Row], min_x: float = 0, max_x: float = 10_000,
               multiline: bool = False) -> tuple[list[dict], set[Span]]:
    """Options A-F on these rows: each label with the text after it up to the next label on the row. With
    ``multiline`` an option's text runs on over the following unlabelled rows (paragraphs to order)."""
    options: list[dict] = []
    used: set[Span] = set()
    for row in rows:
        labels = [s for s in row.spans if s.kind == "label" and min_x <= s.x0 <= max_x]
        if not labels:
            if multiline and options and not row.has("num"):
                more = [s for s in row.spans if s.kind == "text" and s.text.strip("→ ")]
                if more:
                    options[-1]["text"] = options[-1].get("text", "") + join(more)[0]
                    used.update(more)
            continue
        for i, label in enumerate(labels):
            right = labels[i + 1].x0 if i + 1 < len(labels) else max_x
            spans = [s for s in row.spans if s.kind == "text" and label.x1 - 1 <= s.x0 < right]
            used.update(spans)
            used.add(label)
            text, pinyin = join(spans)
            option = {"key": label.text, "_label": label}
            if text:
                option["text"] = text
            if pinyin:
                option["pinyin"] = pinyin
            options.append(option)
    return options, used


def checked_label(rows: list[Row]) -> str | None:
    """The example's answer: the label just left of a √ on its row."""
    for row in rows:
        for check in (s for s in row.spans if s.kind == "check"):
            left = [s for s in row.spans if s.kind == "label" and s.x0 < check.x0]
            if left:
                return max(left, key=lambda s: s.x0).text
    return None


def text_of(rows: list[Row], skip: set[Span] = frozenset(), max_x: float = 10_000) -> tuple[str, str]:
    spans = [s for r in rows for s in r.spans if s.kind == "text" and s not in skip and s.x0 < max_x
             and not s.text.startswith("例如")]
    return join(spans)


def strip_private(option: dict) -> dict:
    return {k: v for k, v in option.items() if not k.startswith("_")}


def drop_empty(q: dict) -> dict:
    return {k: v for k, v in q.items() if v not in ("", None, []) or k in ("no", "answer")}


class Extractor:
    def __init__(self, doc: pymupdf.Document, spans: list[Span], images: list[Image], out_dir: Path, prefix: str):
        self.doc = doc
        self.spans = spans
        self.images = images
        self.out_dir = out_dir
        self.prefix = prefix
        self.problems: list[str] = []
        self._lines: dict[int, list] = {}
        (out_dir / "img").mkdir(parents=True, exist_ok=True)

    # Pictures --------------------------------------------------------------

    def picture_for(self, anchor: Span, where: str, small: bool = False) -> Image | None:
        """'above': the picture sits over its label (A/B/C rows). 'right': the label sits left of the picture (A-F
        grids, radicals). 'item': the picture follows a question number (writing with a picture)."""
        best, best_score = None, 1e9
        for img in self.images:
            if img.used or img.page != anchor.page or img.small != small:
                continue
            if where == "above":
                if not (img.y1 <= anchor.y0 + 4 and abs(img.cx - anchor.cx) < 80):
                    continue
                score = anchor.y0 - img.y1 + abs(img.cx - anchor.cx) * 0.3
            elif where == "right":
                limit = 25 if small else 80
                if not (img.x0 >= anchor.x1 - 4 and abs(img.cy - anchor.cy) < limit):
                    continue
                score = img.x0 - anchor.x1 + abs(img.cy - anchor.cy) * 0.5
            else:
                if not (img.x0 >= anchor.x1 - 12 and anchor.y0 - 20 <= img.y1 <= anchor.y1 + 30
                        and img.x0 - anchor.x1 < 160):
                    continue
                score = abs(img.y1 - anchor.y1) + (img.x0 - anchor.x1) * 0.2
            if score < best_score:
                best, best_score = img, score
        if best is not None:
            best.used = True
        return best

    def save_clip(self, page: int, rect: tuple[float, float, float, float], name: str) -> str:
        pix = self.doc[page].get_pixmap(clip=pymupdf.Rect(*rect), dpi=200)
        rel = f"img/{self.prefix}_{name}.png"
        pix.save(self.out_dir / rel)
        return rel

    def save_picture(self, img: Image, name: str) -> str:
        return self.save_clip(img.page, (img.x0, img.y0, img.x1, img.y1), name)

    def attach_pictures(self, options: list[dict], where: str, name: str) -> None:
        for opt in options:
            img = self.picture_for(opt["_label"], where)
            if img is None:
                self.problems.append(f"{name}: không tìm thấy ảnh cho đáp án {opt['key']}")
            else:
                opt["image"] = self.save_picture(img, f"{name}_{opt['key']}")

    def images_between(self, start: tuple[int, float], end: tuple[int, float]) -> list[Image]:
        return [img for img in self.images if not img.used and not img.small and start <= (img.page, img.cy) < end]

    # Parts -----------------------------------------------------------------

    def section(self, sec: Section, layout: str) -> dict:
        tag = f"{sec.skill[0].upper()}{sec.part}"
        out: dict = {"skill": sec.skill, "part": sec.part, "layout": layout, "range": [sec.first, sec.last]}
        if sec.instruction:
            out["instructionZh"] = sec.instruction
        groups = [g for g in sec.groups if g.rows or g.kind == "passage"]
        results = [self.group(g, layout, tag if len(groups) == 1 else f"{tag}g{i + 1}") for i, g in enumerate(groups)]

        questions: list[dict] = []
        if len(results) == 1 and not results[0]["passage"]:
            res = results[0]
            if res["shared"]:
                out["sharedOptions"] = res["shared"]
            if res["example"]:
                out["example"] = res["example"]
            questions = res["questions"]
        else:
            out["groups"] = []
            for i, (g, res) in enumerate(zip(groups, results)):
                gid = f"g{i + 1}"
                nos = [q["no"] for q in res["questions"]]
                group = {"id": gid, "range": [min(nos), max(nos)] if nos else [g.first, g.last]}
                for key in ("passage", "passagePinyin", "images"):
                    if res.get(key):
                        group[key] = res[key]
                if res["shared"]:
                    group["sharedOptions"] = res["shared"]
                out["groups"].append(group)
                if res["example"] and "example" not in out:
                    out["example"] = {**res["example"], "group": gid}
                for q in res["questions"]:
                    if q.get("optionsFrom") == "shared":
                        q["optionsFrom"] = "group"
                    questions.append({**q, "group": gid})
        out["questions"] = sorted(questions, key=lambda q: q["no"])
        expected = sec.last - sec.first + 1 if sec.last else None
        if expected and len(out["questions"]) != expected:
            self.problems.append(f"{tag}: có {len(out['questions'])} câu, tiêu đề ghi {expected}")
        return out

    def group(self, g: Group, layout: str, tag: str) -> dict:
        """One block of a part: its shared options, passage, example and questions."""
        res: dict = {"shared": [], "example": None, "questions": [], "passage": "", "passagePinyin": "", "images": []}
        preamble, example_rows, qrows = blocks_of(g.rows)
        numbers = range(g.first, g.last + 1) if g.first else sorted(qrows)

        if layout in ("cloze_shared", "ordering"):
            label_rows = [i for i, r in enumerate(preamble) if r.has("label")]
            cut = label_rows[0] if label_rows else len(preamble)
            res["passage"], res["passagePinyin"] = self.passage(preamble[:cut], g)
            shared, _ = options_in(preamble[cut:], multiline=layout == "ordering")
            res["shared"] = [strip_private(o) for o in shared]
            res["images"] = [self.save_picture(img, f"{tag}_img{i + 1}") for i, img in
                             enumerate(self.images_between(g.start, g.end))]
            for img in self.images_between(g.start, g.end):
                img.used = True
            for n in numbers:
                q = {"no": n, "optionsFrom": "shared"}
                if layout == "ordering":
                    q["question"] = f"第{n - g.first + 1}段"
                res["questions"].append(q)
            if not shared:
                self.problems.append(f"{tag}: không tìm thấy các câu A-F")
            return res

        if layout == "passage_choice" and g.kind == "passage":
            # "57～58．" one passage, then ★question + options for each number in turn (no numbers printed).
            stars = [i for i, r in enumerate(g.rows) if r.has("star")]
            if stars:
                res["passage"], res["passagePinyin"] = text_of(g.rows[: stars[0]])
                for k, i in enumerate(stars):
                    block = g.rows[i: stars[k + 1] if k + 1 < len(stars) else len(g.rows)]
                    q = self.choice_question(g.first + k, block, "text_choice")
                    res["questions"].append(q)
            if len(stars) != g.last - g.first + 1:
                self.problems.append(f"{tag}: nhóm câu {g.first}–{g.last} có {len(stars)} câu hỏi ★")
            return res

        if layout in ("cloze_choice", "group_choice"):
            res["passage"], res["passagePinyin"] = self.passage(preamble, g)
            imgs = self.images_between(g.start, g.end)
            res["images"] = [self.save_picture(img, f"{tag}_img{i + 1}") for i, img in enumerate(imgs)]
            for img in imgs:
                img.used = True
            res["questions"] = [self.choice_question(n, qrows[n], "text_choice") for n in sorted(qrows)]
            return res

        if layout == "essay":
            rows = g.rows
            prompt, _ = text_of(rows)
            prompt = re.sub(r"^\d+[．.]", "", prompt)
            imgs = self.images_between(g.start, g.end)
            for n in numbers:
                q = {"no": n, "type": "write", "prompt": prompt}
                chars = re.search(r"不少于\s*(\d+)\s*字", prompt)
                if chars:
                    q["minChars"] = int(chars.group(1))
                if imgs:
                    q["images"] = [self.save_picture(img, f"q{n:02d}_{i + 1}") for i, img in enumerate(imgs)]
                    for img in imgs:
                        img.used = True
                res["questions"].append(q)
            return res

        if layout == "picture_word":
            if example_rows:
                res["example"] = self.picture_word(None, example_rows, tag)
            res["questions"] = [self.picture_word(n, qrows[n], tag) for n in sorted(qrows)]
            return res

        if layout == "fill_char":
            if example_rows:
                res["example"] = self.fill_char(None, example_rows, tag)
            res["questions"] = [self.fill_char(n, qrows[n], tag) for n in sorted(qrows)]
            return res

        shared: list[dict] = []
        if layout in ("shared_images", "word_bank", "shared_text", "radical_choice"):
            shared, _ = options_in([r for r in preamble if r.has("label")])
            if layout == "shared_images":
                self.attach_pictures(shared, "right", f"{tag}_shared")
            if layout == "radical_choice":
                for opt in shared:
                    if "text" not in opt:
                        img = self.picture_for(opt["_label"], "right", small=True)
                        if img is None:
                            self.problems.append(f"{tag}: không tìm thấy bộ thủ cho đáp án {opt['key']}")
                        else:
                            opt["image"] = self.save_picture(img, f"{tag}_shared_{opt['key']}")
                if any("image" in o for o in shared):
                    self.problems.append(f"{tag}: bộ thủ và chữ của phần này là ảnh; nên nhập lại dạng chữ Hán khi soát đề")
        elif layout == "shared_text_right":
            shared, _ = options_in(example_rows + [r for rows in qrows.values() for r in rows], min_x=RIGHT_COLUMN_X)
        res["shared"] = [strip_private(o) for o in shared]

        if layout in ("image_choice", "text_choice", "passage_choice"):
            if example_rows:
                res["example"] = self.choice_question(None, example_rows, layout, tag)
            res["questions"] = [self.choice_question(n, qrows[n], layout, tag) for n in sorted(qrows)]
        else:
            if example_rows:
                res["example"] = self.shared_question(None, example_rows, layout, tag, shared)
            res["questions"] = [self.shared_question(n, qrows[n], layout, tag, shared) for n in sorted(qrows)]
        return res

    def passage(self, rows: list[Row], g: Group) -> tuple[str, str]:
        """A passage's text with its gaps written as （36）, whether printed as '（36）' or a bare 36."""
        spans = [s for r in rows for s in r.spans if s.kind == "text"]
        wanted = set(range(g.first, g.last + 1)) if g.first else set()
        for s in spans:
            if s.text.isdigit() and int(s.text) in wanted:
                s.text = f"（{s.text}）"
                wanted.discard(int(s.text.strip("（）")))
            else:
                self.mark_underline(s)
        text, pinyin = join(spans)
        text = re.sub(r"（\s*(\d+)\s*）", r"（\1）", text)
        text = re.sub(r"（（(\d+)））", r"（\1）", text)
        return text.replace("</u><u>", ""), pinyin

    def mark_underline(self, span: Span) -> None:
        """'第一段中画线部分…': the underlined words of a passage become <u>…</u>. The PDF draws the underline as a
        line just below the text; Chinese characters are all as wide as the font size, so the line's ends give the
        characters it covers."""
        if span.page not in self._lines:
            self._lines[span.page] = [d["rect"] for d in self.doc[span.page].get_drawings()
                                      if d["rect"].height < 2.5 and d["rect"].width > 30]
        for line in sorted(self._lines[span.page], key=lambda r: -r.x0):
            if not (span.y1 - 3 <= line.y0 <= span.y1 + 4) or line.x1 <= span.x0 or line.x0 >= span.x1:
                continue
            per = (span.x1 - span.x0) / max(1, len(span.text))
            a = max(0, round((line.x0 - span.x0) / per))
            b = min(len(span.text), round((line.x1 - span.x0) / per))
            if b > a:
                span.text = span.text[:a] + "<u>" + span.text[a:b] + "</u>" + span.text[b:]

    # Questions ----------------------------------------------------------------

    def choice_question(self, number: int | None, rows: list[Row], layout: str, tag: str = "") -> dict:
        name = f"q{number:02d}" if number else f"{tag}_example"
        q: dict = {"no": number} if number else {}
        options, used = options_in(rows)
        if layout == "image_choice":
            self.attach_pictures(options, "above", name)
        if layout == "passage_choice":
            star_row = next((r for r in rows if r.has("star")), None)
            before = rows[: rows.index(star_row)] if star_row else rows
            q["passage"], q["passagePinyin"] = text_of(before, used)
            if star_row:
                q["question"], q["questionPinyin"] = text_of([star_row], used)
        else:
            q["question"], q["questionPinyin"] = text_of(rows, used)
        q["options"] = [strip_private(o) for o in options]
        if not options:
            self.problems.append(f"{name}: không tìm thấy đáp án A/B/C")
        if number is None:
            q["answer"] = checked_label(rows)
        return drop_empty(q)

    def shared_question(self, number: int | None, rows: list[Row], layout: str, tag: str, shared: list[dict]) -> dict:
        name = f"q{number:02d}" if number else f"{tag}_example"
        q: dict = {"no": number} if number else {}
        option_labels = {o["_label"] for o in shared}
        max_x = RIGHT_COLUMN_X if layout == "shared_text_right" else 10_000
        text, pinyin = text_of(rows, max_x=max_x)
        if layout == "shared_text":   # the answer box "（ ）" after the sentence is not a gap
            text = re.sub(r"（　）$", "", text).strip()
        q["question"], q["questionPinyin"] = text, pinyin
        if layout == "radical_choice":
            q["image"] = self.item_picture(rows, name)
        q["optionsFrom"] = "shared"
        if number is None:
            # The example shows its answer as a lone label that is not one of the shared options' own labels.
            lone = [s for r in rows for s in r.spans if s.kind == "label" and s not in option_labels
                    and (layout != "shared_text_right" or s.x0 < RIGHT_COLUMN_X)]
            q["answer"] = lone[-1].text if lone else None
        return drop_empty(q)

    def item_picture(self, rows: list[Row], name: str) -> str | None:
        """The picture(s) printed on a question's line (HSK 2 radicals: the word with a part missing)."""
        page = rows[0].page
        y0, y1 = min(r.y0 for r in rows) - 25, max(r.y1 for r in rows) + 25
        found = [img for img in self.images if img.page == page and not img.small and not img.used
                 and y0 <= img.cy <= y1 and img.x0 < 360]
        if not found:
            self.problems.append(f"{name}: không tìm thấy hình của câu")
            return None
        for img in found:
            img.used = True
        for img in self.images:   # glyph pieces drawn inside the picture
            if img.small and img.page == page and any(f.x0 - 2 <= img.cx <= f.x1 + 2 and f.y0 - 2 <= img.cy <= f.y1 + 2 for f in found):
                img.used = True
        rect = (min(i.x0 for i in found) - 2, min(i.y0 for i in found) - 2, max(i.x1 for i in found) + 2, max(i.y1 for i in found) + 2)
        return self.save_clip(page, rect, name)

    def fill_char(self, number: int | None, rows: list[Row], tag: str) -> dict:
        """'我（ de ）车坏了。': the pinyin printed in the blank is the hint; the example also has the character."""
        name = f"q{number:02d}" if number else f"{tag}_example"
        q: dict = {"no": number, "type": "fill"} if number else {"type": "fill"}
        texts = [s for r in rows for s in r.spans if s.kind == "text" and not s.text.startswith("例如")]
        opener = next((s for s in texts if "（" in s.text), None)
        closer = next((s for s in texts if "）" in s.text and (opener is None or s.x0 >= opener.x0 or s.page != opener.page)), None)
        hint: list[Span] = []
        if opener is not None and closer is not None:
            left = opener.x0 + (opener.x1 - opener.x0) * (opener.text.index("（") + 0.5) / len(opener.text)
            right = closer.x0 + (closer.x1 - closer.x0) * (closer.text.index("）") + 0.5) / len(closer.text)
            hint = [p for p in self.spans if p.kind == "pinyin" and p.page == opener.page
                    and left - 2 <= p.cx <= right + 2 and -4 <= opener.cy - p.cy <= 22]
            for t in texts:
                t.pinyin = [p for p in t.pinyin if p not in hint]
        text, pinyin = join(texts)
        inner = re.search(r"（([^）]*)）", text)
        if inner:
            if number is None and inner.group(1).strip("　 "):
                q["answer"] = inner.group(1).strip("　 ")
            text = text[: inner.start()] + "（　）" + text[inner.end():]
        else:
            self.problems.append(f"{name}: không thấy chỗ trống （ ）")
        q["question"], q["questionPinyin"] = text, pinyin
        q["blankPinyin"] = " ".join(p.text for p in sorted(hint, key=lambda p: p.x0))
        if not q["blankPinyin"]:
            self.problems.append(f"{name}: không thấy pinyin gợi ý trong chỗ trống")
        return drop_empty(q)

    def picture_word(self, number: int | None, rows: list[Row], tag: str) -> dict:
        """A picture and a word; write a sentence. The example also prints a model sentence."""
        name = f"q{number:02d}" if number else f"{tag}_example"
        q: dict = {"no": number, "type": "write"} if number else {"type": "write"}
        anchor = next((s for r in rows for s in r.spans if s.kind == "num" or s.text.startswith("例如")), rows[0].spans[0])
        img = self.picture_for(anchor, "item")
        if img is None:
            self.problems.append(f"{name}: không tìm thấy hình")
        else:
            q["image"] = self.save_picture(img, name)
        words = [s for r in rows for s in r.spans if s.kind == "text" and s is not anchor and not s.text.startswith("例如")]
        if words:
            q["word"] = clean(words[0].text)
            if number is None and len(words) > 1:
                q["reference"] = join(words[1:])[0]
        return drop_empty(q)


# ── Whole paper ───────────────────────────────────────────────────────────────

def match_answers(sections: list[dict], answers: dict[str, list[tuple[int, str]]], problems: list[str]) -> None:
    """Puts the answer page onto the questions. Answers are matched by number; when a skill's numbers on the answer
    page are off (HSK 2 prints 54–63 for writing 51–60) but the count is right, they are matched in order."""
    for skill in ("listening", "reading", "writing"):
        qs = [q for s in sections if s["skill"] == skill for q in s["questions"]]
        given = answers.get(skill, [])
        if not qs:
            continue
        numbers = [q["no"] for q in qs]
        if [n for n, _ in given] != numbers and len(given) == len(qs):
            problems.append(f"Trang đáp án phần {skill} ghi số {given[0][0]}–{given[-1][0]} cho câu "
                            f"{numbers[0]}–{numbers[-1]}; đã ghép theo thứ tự")
            pairs = dict(zip(numbers, (v for _, v in given)))
        else:
            pairs = dict(given)
        for q in qs:
            value = pairs.get(q["no"])
            kind = q.get("type")
            if kind == "write":
                q["answer"] = None
                if value and "略" not in value and "参考答案" not in value:
                    q["reference"] = value
                continue
            if value is None:
                q["answer"] = None
                problems.append(f"q{q['no']:02d}: thiếu đáp án")
            elif kind == "fill":
                q["answer"] = value.strip("。．. ")
            elif re.fullmatch(r"[A-F]", value):
                q["answer"] = value
            else:
                q["answer"] = None
                problems.append(f"q{q['no']:02d}: đáp án '{value}' không phải A-F")


def apply_content(exam: dict, content: dict) -> None:
    """Hand-written fixes for what cannot be read from the PDF (text drawn as pictures, like HSK 2's radicals).

    content = {"sections": {"writing:1": {"sharedOptions": [...]}}, "examples": {"writing:1": {...}},
               "questions": {"51": {"question": "写字", "image": null}}}; a null value removes the field."""
    def merge(target: dict, fields: dict) -> None:
        for key, value in fields.items():
            if value is None:
                target.pop(key, None)
            else:
                target[key] = value

    for s in exam["sections"]:
        tag = f"{s['skill']}:{s['part']}"
        merge(s, content.get("sections", {}).get(tag, {}))
        if s.get("example") and tag in content.get("examples", {}):
            merge(s["example"], content["examples"][tag])
        for q in s["questions"]:
            merge(q, content.get("questions", {}).get(str(q["no"]), {}))


def extract(pdf_path: str | Path, out_dir: str | Path, level: int | None = None) -> dict:
    """Reads the paper's pictures into out_dir/img/ and returns the paper (the caller writes exam.json)."""
    with pymupdf.open(pdf_path) as doc:
        return _extract(doc, pdf_path, Path(out_dir), level)


def _extract(doc: pymupdf.Document, pdf_path: str | Path, out_dir: Path, level: int | None) -> dict:
    cover = read_cover(doc)
    level = level or cover["level"]
    if level not in LAYOUTS:
        raise PaperError(f"Chưa hỗ trợ đọc đề cấp {level}." if level else "Không nhận ra cấp HSK trên bìa đề.")
    answer_page = find_answer_page(doc)
    if answer_page is None:
        raise PaperError("Không tìm thấy trang đáp án (样卷答案).")
    spans, images = read_spans(doc, range(0, answer_page))
    if sum(len(s.text) for s in spans) < 200:
        raise PaperError("PDF không có lớp chữ (bản scan), không đọc được.")
    rows = build_rows(spans)

    extractor = Extractor(doc, spans, images, out_dir, f"hsk{level}")
    layouts = LAYOUTS[level]
    sections = []
    for sec in split_sections(rows):
        layout = layouts.get((sec.skill, sec.part))
        if layout is None:
            extractor.problems.append(f"Chưa hỗ trợ dạng bài: {sec.skill} phần {sec.part} (câu {sec.first}–{sec.last})")
            continue
        sections.append(extractor.section(sec, layout))

    match_answers(sections, read_answers(doc, answer_page), extractor.problems)
    numbers = [q["no"] for s in sections for q in s["questions"]]
    if numbers != list(range(1, len(numbers) + 1)):
        extractor.problems.append(f"Số câu không liên tục: {numbers}")
    if cover["questionCount"] and cover["questionCount"] != len(numbers):
        extractor.problems.append(f"Bìa đề ghi {cover['questionCount']} câu, đọc được {len(numbers)}")

    unused = [img for img in images if not img.used and not img.small]
    if unused:
        extractor.problems.append(f"{len(unused)} ảnh trong đề chưa được gán (trang {sorted({i.page + 1 for i in unused})})")

    exam = {
        "id": f"HSK{level}-sample-{Path(pdf_path).stem.split('_')[-1]}",
        "level": level,
        "source": {"pdf": Path(pdf_path).name, "publisher": "中外语言交流合作中心 (HSK 3.0 样卷)"},
        "cover": cover,
        "questionCount": len(numbers),
        "sections": sections,
        "problems": extractor.problems,
    }
    return exam
