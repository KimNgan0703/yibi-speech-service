"""Compares what the learner said with the sentence they were asked to read."""
import re

_DIGITS = str.maketrans("0123456789", "零一二三四五六七八九")
_NOT_CJK = re.compile(r"[^一-鿿]")


def normalize(text: str) -> str:
    """Keeps Chinese characters only; Whisper may write 3 for 三 or add punctuation."""
    return _NOT_CJK.sub("", text.translate(_DIGITS))


def _edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def accuracy(target: str, heard: str) -> float:
    """Character-level similarity from 0 to 1; 1 means the sentence was read exactly."""
    want, got = normalize(target), normalize(heard)
    if not want:
        raise ValueError("target text has no Chinese characters")
    return max(0.0, 1.0 - _edit_distance(want, got) / len(want))
