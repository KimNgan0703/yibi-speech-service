import unittest

from app.scoring import accuracy, normalize


class ScoringTest(unittest.TestCase):
    def test_exact_reading_scores_one(self):
        self.assertEqual(accuracy("你好，我叫王明。", "你好我叫王明"), 1.0)

    def test_punctuation_and_spaces_are_ignored(self):
        self.assertEqual(normalize("你 好, 世界!"), "你好世界")

    def test_arabic_digits_count_as_chinese_numerals(self):
        self.assertEqual(accuracy("我有三个朋友", "我有3个朋友"), 1.0)

    def test_one_wrong_character_in_ten_scores_ninety_percent(self):
        self.assertAlmostEqual(accuracy("今天天气非常好啊啊", "今天天气非常好啊吧"), 8 / 9, places=3)

    def test_missing_characters_lower_the_score(self):
        self.assertAlmostEqual(accuracy("明天有运动会", "明天有"), 0.5)

    def test_nothing_heard_scores_zero(self):
        self.assertEqual(accuracy("你好", ""), 0.0)

    def test_extra_noise_never_scores_below_zero(self):
        self.assertEqual(accuracy("好", "完全不同的一长串话语"), 0.0)

    def test_target_without_chinese_is_an_error(self):
        with self.assertRaises(ValueError):
            accuracy("hello", "你好")


if __name__ == "__main__":
    unittest.main()
