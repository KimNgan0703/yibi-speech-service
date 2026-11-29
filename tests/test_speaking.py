import unittest
from pathlib import Path

from app.mocktest import speaking


class StubRecording:
    def __init__(self):
        self.saved = []

    def save(self, start, end, path):
        self.saved.append((round(start, 2), round(end, 2), Path(path).name))


def seg(start, end, text):
    return {"start": start, "end": end, "text": text, "words": []}


def paper(layout, kind, count):
    return {"level": 4, "sections": [{"skill": "speaking", "part": 1, "layout": layout, "range": [1, count],
                                      "questions": [{"no": n, "type": "speak", "kind": kind} for n in range(1, count + 1)]}]}


class SpeakingTest(unittest.TestCase):
    def test_times_are_read_in_seconds(self):
        self.assertEqual(speaking._seconds("10 秒"), 10)
        self.assertEqual(speaking._seconds("1.5 分钟"), 90)
        self.assertEqual(speaking._seconds(None), 0)

    def test_words_drop_the_number_and_get_punctuation(self):
        self.assertEqual(speaking._words([seg(0, 1, "三，现在已经是夏天了。")]), "现在已经是夏天了。")
        self.assertEqual(speaking._words([seg(0, 1, "一"), seg(1, 2, "有个盲人在夜晚走路"), seg(2, 3, "手里提着灯笼")]),
                         "有个盲人在夜晚走路，手里提着灯笼。")

    def test_sentences_to_repeat_are_cut_one_by_one(self):
        exam = paper("listen_repeat", "REPEAT", 2)
        segments = [seg(99, 103, "好,现在开始第一到二题。"), seg(111, 115, "现在开始第一题。"),
                    seg(118, 122, "一,汉字的历史很长。"), seg(137, 140, "它是我以前的邻居。"),
                    seg(261, 263, "第一到二题结束。")]
        rec = StubRecording()
        problems = speaking.split(exam, segments, rec, Path("."))
        self.assertEqual(problems, [])
        questions = exam["sections"][0]["questions"]
        self.assertEqual([q["reference"] for q in questions], ["汉字的历史很长。", "它是我以前的邻居。"])
        self.assertTrue(all(q["audio"]["needsReview"] for q in questions))
        self.assertEqual(exam["sections"][0]["introAudio"]["file"], "audio/hskk4_L1_intro.mp3")

    def test_a_passage_runs_over_lines_and_a_closing_filler_is_not_a_question(self):
        exam = paper("listen_retell", "RETELL", 2)
        segments = [seg(94, 97, "好，现在开始第一到二题。"), seg(105, 107, "现在开始第一题。"),
                    seg(111, 111.2, "一"), seg(112, 114, "有个盲人在夜晚走路的时候"), seg(114, 116, "手里总是提着一个灯笼"),
                    seg(235, 237, "很多人都有这种感觉"), seg(237, 240, "当我们在做自己喜欢的事情时"),
                    seg(360, 361, "好"), seg(361, 364, "现在开始准备第三题")]
        problems = speaking.split(exam, segments, StubRecording(), Path("."))
        self.assertEqual(problems, [])
        refs = [q["reference"] for q in exam["sections"][0]["questions"]]
        self.assertEqual(refs, ["有个盲人在夜晚走路的时候，手里总是提着一个灯笼。", "很多人都有这种感觉，当我们在做自己喜欢的事情时。"])

    def test_expected_length_of_a_free_answer(self):
        self.assertEqual(speaking.expected_chars({"kind": "PICTURE", "answerSeconds": 15}, 3), 10)
        self.assertEqual(speaking.expected_chars({"kind": "ANSWER", "answerSeconds": 90}, 3), 135)
        self.assertEqual(speaking.expected_chars({"kind": "RETELL", "answerSeconds": 90}, 5), 0)


if __name__ == "__main__":
    unittest.main()
