import numpy as np
import pytest

CORPUS = [
    {"_id": "1", "title": "How to mount a USB drive", "text": "<p>I plugged in a USB stick; how do I mount it?</p>"},
    {"_id": "2", "title": "Edit /etc/fstab safely", "text": "What happens if /etc/fstab has an error at boot?"},
    {"_id": "3", "title": "Kill a hung process", "text": "Use kill -9 on the PID of the stuck process."},
    {"_id": "4", "title": "Old question", "text": "Possible Duplicate: unix.stackexchange.com/questions/1 mount usb"},
    {"_id": "5", "title": "Bash loop over files", "text": "for f in *.txt; do echo $f; done"},
]


class HashEncoder:
    """Deterministic bag-of-words encoder: stands in for a neural model in tests."""

    dim = 64

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                out[row, hash(word.strip(".,;:?!")) % self.dim] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@pytest.fixture
def corpus():
    return [dict(d) for d in CORPUS]


@pytest.fixture
def encoder():
    return HashEncoder()
