import unittest

from app.align import align, heard_chars


def words(*items):
    """Whisper segments from (text, start, end) words."""
    return [{"text": "".join(w for w, _, _ in items), "start": items[0][1], "end": items[-1][2],
             "words": [{"w": w, "start": s, "end": e} for w, s, e in items]}]


class AlignTest(unittest.TestCase):
    def test_a_line_runs_until_its_last_word_is_said(self):
        heard = heard_chars(words(("我是", 2.3, 2.9), ("佩奇", 2.9, 3.4), ("这是", 4.6, 5.0), ("我的", 5.0, 5.4), ("弟弟", 5.4, 5.8), ("乔治", 5.8, 6.2)))
        lines = [{"text": "我是佩奇。", "start": 2.0, "end": 3.0}, {"text": "这是我的弟弟乔治。", "start": 5.0, "end": 6.0}]
        out = align(lines, heard, 10.0)
        self.assertTrue(all(r["matched"] for r in out))
        self.assertAlmostEqual(out[0]["start"], 2.15, places=2)
        self.assertAlmostEqual(out[0]["end"], 3.75, places=2)   # 3.4 + tail: the cut no longer falls inside 佩奇
        self.assertAlmostEqual(out[1]["end"], 6.55, places=2)

    def test_a_line_whisper_missed_moves_with_its_neighbour(self):
        heard = heard_chars(words(("你好", 11.0, 11.6)))
        lines = [{"text": "你好", "start": 10.0, "end": 11.0}, {"text": "啦啦啦", "start": 12.0, "end": 13.0}]
        out = align(lines, heard)
        self.assertFalse(out[1]["matched"])
        self.assertAlmostEqual(out[1]["start"], 12.85, places=2)  # shifted like the line before (+0.85)
        self.assertGreater(out[1]["start"], out[0]["end"])

    def test_lines_never_overlap(self):
        heard = heard_chars(words(("一二三", 1.0, 2.0), ("四五六", 2.05, 3.0)))
        out = align([{"text": "一二三", "start": 1, "end": 2}, {"text": "四五六", "start": 2, "end": 3}], heard)
        self.assertLessEqual(out[0]["end"], out[1]["start"])


class BoundaryTest(unittest.TestCase):
    def test_lines_said_back_to_back_keep_their_own_words(self):
        # 佩奇 ends at 3.00 and 这是 starts at 3.10: the cut goes at 3.05, not inside either word.
        heard = heard_chars(words(("我是", 2.3, 2.7), ("佩奇", 2.7, 3.0), ("这是", 3.1, 3.5), ("乔治", 3.5, 3.9)))
        out = align([{"text": "我是佩奇", "start": 2, "end": 3}, {"text": "这是乔治", "start": 3, "end": 4}], heard)
        self.assertGreaterEqual(out[0]["end"], 3.0)
        self.assertLessEqual(out[1]["start"], 3.1)
        self.assertLessEqual(out[0]["end"], out[1]["start"])

    def test_a_pause_keeps_the_full_padding(self):
        heard = heard_chars(words(("你好", 1.0, 1.6), ("再见", 4.0, 4.6)))
        out = align([{"text": "你好", "start": 1, "end": 2}, {"text": "再见", "start": 4, "end": 5}], heard)
        self.assertAlmostEqual(out[0]["end"], 1.95, places=2)
        self.assertAlmostEqual(out[1]["start"], 3.85, places=2)


class MisheardNameTest(unittest.TestCase):
    def test_a_name_written_with_other_characters_of_the_same_sound_still_matches(self):
        # Whisper wrote 鲍比 as 暴笔 and 和 as 盒.
        heard = heard_chars(words(("在", 9.27, 9.9), ("一", 9.95, 10.2), ("盒", 10.21, 10.4), ("暴", 10.45, 10.6), ("笔", 10.65, 11.0),
                                  ("把", 11.31, 11.5), ("所有", 11.53, 11.9), ("的", 11.91, 12.1), ("金币", 12.11, 12.5)))
        out = align([{"text": "赛伊和鲍比把所有的金币。", "start": 11.2, "end": 13}], heard)
        # 赛 (sai) still does not match 在 (zai): the word heard just before 一 is taken as its sound.
        self.assertAlmostEqual(out[0]["start"], 9.27 - 0.15, places=2)

    def test_an_unheard_name_at_the_start_is_not_cut_off(self):
        heard = heard_chars(words(("你好", 1.0, 1.5), ("嗯啊", 3.0, 3.6), ("我们", 3.7, 4.0), ("走吧", 4.0, 4.5)))
        out = align([{"text": "你好。", "start": 1, "end": 2}, {"text": "佩德罗我们走吧。", "start": 3.5, "end": 5}], heard)
        self.assertLessEqual(out[1]["start"], 3.0)          # 佩德罗 heard as 嗯啊, kept in the line
        self.assertGreaterEqual(out[0]["end"], 1.5)


if __name__ == "__main__":
    unittest.main()
