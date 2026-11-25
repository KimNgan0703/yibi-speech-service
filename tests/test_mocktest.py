import io
import json
import math
import struct
import tempfile
import time
import unittest
import wave
import zipfile
from pathlib import Path

try:
    import pymupdf
    from fastapi.testclient import TestClient

    from app.main import app
    from app.mocktest import audio, jobs, paper
except ImportError:  # the dependencies are not installed
    TestClient = None


def seg(text, start, end):
    return {"text": text, "start": start, "end": end, "words": []}


def sample_pdf(level_name="一级", answers=True) -> bytes:
    doc = pymupdf.open()
    cover = doc.new_page()
    cover.insert_text((72, 72), f"中文水平考试 HSK（{level_name}） 样卷", fontname="china-s", fontsize=16)
    cover.insert_text((72, 110), "1．听力（20 题，约12 分钟） 2．阅读（20 题，17 分钟）", fontname="china-s", fontsize=12)
    for i in range(8):
        cover.insert_text((72, 140 + 14 * i), "注意事项" * 12, fontname="china-s", fontsize=8)
    cover.insert_text((72, 300), "全部考试约40 分钟", fontname="china-s", fontsize=12)
    if answers:
        doc.new_page().insert_text((72, 72), "样卷答案 1．A 2．B", fontname="china-s", fontsize=12)
    return doc.tobytes()


def tone_wav(seconds=3.0, rate=16_000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate)))
                               for i in range(int(seconds * rate))))
    return buf.getvalue()


@unittest.skipIf(TestClient is None, "dependencies are not installed")
class NumbersTest(unittest.TestCase):
    def test_parse_number(self):
        self.assertEqual(audio.parse_number("十六"), 16)
        self.assertEqual(audio.parse_number("二十"), 20)
        self.assertEqual(audio.parse_number("三十五"), 35)
        self.assertEqual(audio.parse_number("22"), 22)
        self.assertIsNone(audio.parse_number("你好"))

    def test_number_at_the_head_of_a_line(self):
        self.assertEqual(audio.leading_number("三,你觉得这件衬衫怎么样?"), (3, "你觉得这件衬衫怎么样?"))
        self.assertEqual(audio.leading_number("十六。"), (16, ""))
        self.assertEqual(audio.leading_number("第一,你这次买的西瓜真甜。")[0], 1)
        # A number that starts a sentence without a pause is part of the sentence.
        self.assertIsNone(audio.leading_number("一杯茶多少钱?")[0])

    def test_common_mishearings_of_a_lone_number(self):
        self.assertEqual(audio.heard_number(seg("久。", 0, 1)), 9)
        self.assertEqual(audio.heard_number(seg("时。", 0, 1)), 10)
        self.assertIsNone(audio.heard_number(seg("好的,谢谢。", 0, 1)))

    def test_group_announcements(self):
        segments = [seg("第29-30题,是根据下面一段话。", 0, 2), seg("第24的26题", 3, 4), seg("是根据下面一段话", 4, 5),
                    seg("现在开始第六到十题", 6, 7), seg("33-36 题是根据下面一段采访", 8, 9)]
        self.assertEqual(audio.group_announcement(segments, 0), (29, 30))
        self.assertEqual(audio.group_announcement(segments, 1), (24, 26))
        self.assertIsNone(audio.group_announcement(segments, 3))
        self.assertEqual(audio.group_announcement(segments, 4), (33, 36))

    def test_transcript_keeps_one_of_two_playings(self):
        self.assertEqual(audio.transcript_of(["你好。", "你好吗?", "你好。", "你好吗?"]), ("你好。 你好吗?", True))
        self.assertEqual(audio.transcript_of(["只读一次。"], twice=False), ("只读一次。", True))

    def test_missing_numbers_go_to_the_longest_silences_in_order(self):
        # Part announcement with an example, then four items; "二" and "三" were not heard.
        segments = [seg("第一部分 例如", 0, 2), seg("一", 5, 5.5), seg("甲说话", 6, 9),
                    seg("乙说话", 20, 23), seg("丙接着说", 24, 26), seg("丁说话", 40, 43), seg("四", 55, 55.5), seg("戊", 56, 58)]
        units = [audio.Unit([n]) for n in (1, 2, 3, 4)]
        audio.place_marks(segments, units, 0, len(segments), set())
        self.assertEqual([u.mark for u in units], [1, 3, 5, 6])
        self.assertEqual([u.guessed for u in units], [False, True, True, False])

    def test_without_an_example_the_first_item_follows_the_announcement(self):
        segments = [seg("第一部分 第一到三题 每题听一次", 0, 4), seg("现在开始第一题", 4, 5), seg("对话一", 6, 9),
                    seg("二", 25, 25.5), seg("对话二", 26, 29), seg("三", 45, 45.5), seg("对话三", 46, 49)]
        units = [audio.Unit([n]) for n in (1, 2, 3)]
        audio.place_marks(segments, units, 0, len(segments), set())
        self.assertEqual([u.mark for u in units], [2, 3, 5])


@unittest.skipIf(TestClient is None, "dependencies are not installed")
class InspectTest(unittest.TestCase):
    def test_reads_level_answers_and_cover_times(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.pdf"
            path.write_bytes(sample_pdf())
            info = paper.inspect(path)
        self.assertTrue(info["hasText"])
        self.assertTrue(info["hasAnswers"])
        self.assertEqual(info["level"], 1)
        self.assertTrue(info["supported"])
        self.assertEqual(info["cover"]["skills"]["listening"], {"questions": 20, "minutes": 12})
        self.assertEqual(info["cover"]["totalMinutes"], 40)

    def test_a_paper_without_answers_cannot_be_imported(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.pdf"
            path.write_bytes(sample_pdf(answers=False))
            self.assertFalse(paper.inspect(path)["hasAnswers"])
            with self.assertRaises(paper.PaperError):
                paper.extract(path, Path(tmp) / "out")


@unittest.skipIf(TestClient is None, "dependencies are not installed")
class JobQueueTest(unittest.TestCase):
    def wait(self, q, job_id):
        for _ in range(100):
            state = q.status(job_id)
            if state["status"] in ("done", "failed"):
                return state
            time.sleep(0.05)
        self.fail("job did not finish")

    def make(self, worker):
        q = jobs.JobQueue(tempfile.mkdtemp(), worker)
        folder = q.folder("t1")
        folder.mkdir(parents=True)
        (folder / "paper.pdf").write_bytes(b"%PDF")
        (folder / "audio.mp3").write_bytes(b"x")
        return q, folder

    def test_a_finished_job_has_its_result(self):
        def worker(pdf, audio_path, work, level, progress):
            progress("pdf", 50, "half")
            work.mkdir(parents=True, exist_ok=True)
            (work / "result.zip").write_bytes(b"zip")
            return work / "result.zip"

        q, folder = self.make(worker)
        q.submit("t1", folder / "paper.pdf", folder / "audio.mp3", 1)
        self.assertEqual(self.wait(q, "t1")["status"], "done")
        self.assertIsNotNone(q.result("t1"))
        self.assertTrue(q.delete("t1"))

    def test_an_unusable_paper_fails_with_its_message(self):
        def worker(*_):
            raise paper.PaperError("PDF không có lớp chữ")

        q, folder = self.make(worker)
        q.submit("t1", folder / "paper.pdf", folder / "audio.mp3", None)
        state = self.wait(q, "t1")
        self.assertEqual(state["status"], "failed")
        self.assertIn("lớp chữ", state["error"])
        self.assertIsNone(q.result("t1"))

    def test_job_ids_cannot_leave_the_folder(self):
        q = jobs.JobQueue(tempfile.mkdtemp(), lambda *a: None)
        with self.assertRaises(ValueError):
            q.folder("../x")


@unittest.skipIf(TestClient is None, "dependencies are not installed")
class MockTestApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_inspect(self):
        body = self.client.post("/mocktests/inspect", files={"pdf": ("p.pdf", sample_pdf("二级"))}).json()
        self.assertEqual(body["level"], 2)
        self.assertTrue(body["supported"])

    def test_inspect_rejects_a_file_that_is_not_a_pdf(self):
        self.assertEqual(self.client.post("/mocktests/inspect", files={"pdf": ("p.pdf", b"hello")}).status_code, 422)

    def test_unknown_and_bad_job_ids(self):
        self.assertEqual(self.client.get("/mocktests/jobs/nope-123").status_code, 404)
        self.assertEqual(self.client.get("/mocktests/jobs/bad.id").status_code, 400)

    def test_cut_returns_the_clips(self):
        clips = json.dumps([{"key": "q01", "start": 0.5, "end": 2.0}, {"key": "q02", "start": 1, "end": 3}])
        res = self.client.post("/mocktests/cut", files={"audio": ("a.wav", tone_wav())}, data={"clips": clips})
        self.assertEqual(res.status_code, 200)
        names = zipfile.ZipFile(io.BytesIO(res.content)).namelist()
        self.assertEqual(sorted(names), ["q01.mp3", "q02.mp3"])

    def test_cut_rejects_bad_clip_lists(self):
        for clips in ("[]", '[{"key": "../x", "start": 0, "end": 1}]', '[{"key": "q1", "start": 5, "end": 1}]', "nope"):
            res = self.client.post("/mocktests/cut", files={"audio": ("a.wav", tone_wav(1))}, data={"clips": clips})
            self.assertEqual(res.status_code, 400, clips)


if __name__ == "__main__":
    unittest.main()
