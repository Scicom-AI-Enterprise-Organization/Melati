"""The tags in a Melati `tagged_text`, read back from any text: what the round trip writes, speaks and hears again.

    <happy>hello [coughs] sorry</happy> [laughs]

Point tags are `[...]` (a sound at a place); scopes are `<name>...</name>` (emotion, whisper). A scope counts once, by
its name; a point tag once per occurrence. Words are what is left with every tag removed.
"""
import hashlib
import re
from collections import Counter

POINT = re.compile(r"\[([a-z][a-z ]*[a-z])\]")
OPEN = re.compile(r"<([a-z]+)>")
ANY = re.compile(r"\[[a-z][a-z ]*[a-z]\]|</?[a-z]+>")
EMOTIONS = ("happy", "sad", "angry", "surprised", "fearful", "disgusted")
SOUNDS = ("breathes", "laughs", "sniffs", "coughs", "clears throat", "sighs", "gasps", "sneezes", "cries", "hums",
          "screams", "groans", "pause")
DELIVERY = ("whisper", "shout", "fast", "slow", "loud", "soft")
KINDS = [*SOUNDS, *DELIVERY, *EMOTIONS]


def tags(text: str) -> Counter:
    """Every tag in `text`, as a count per name (`laughs`, `happy`, `whisper`)."""
    return Counter(POINT.findall(text)) + Counter(OPEN.findall(text))


def words(text: str) -> str:
    """The text with every tag removed, spaces collapsed."""
    return " ".join(ANY.sub(" ", text).split())


def has_tags(text: str) -> bool:
    return bool(ANY.search(text))


def match(ref: Counter, hyp: Counter):
    """Per tag name: (in both, in the reference, in the hypothesis), counted as multisets within one utterance."""
    out = {}
    for k in set(ref) | set(hyp):
        out[k] = (min(ref[k], hyp[k]), ref[k], hyp[k])
    return out


def repeats(texts, floor: int = 0, cap: int = 8) -> list[int]:
    """How many times to show each row so a kind with fewer than `floor` tags is seen about `floor` times, at most
    `cap` times a row (a row with several kinds takes its rarest kind's factor). floor 0: every row once."""
    if not floor:
        return [1] * len(texts)
    per = [tags(t) for t in texts]
    total = Counter()
    for c in per:
        total.update(c)
    factor = {k: max(1, min(cap, -(-floor // n))) for k, n in total.items()}
    return [max([factor[k] for k in c] or [1]) for c in per]


def fold(recording: str, n: int, salt: str = "") -> int:
    """A recording's fold of n, stable across runs and machines. Another salt gives a split independent of the first,
    so a row can have two held-out models that never saw its recording."""
    return int(hashlib.md5((salt + recording).encode()).hexdigest(), 16) % n


def parse_fold(spec: str) -> tuple[int, int, str]:
    """"i/n" or "i/n/salt" -> (i, n, salt)."""
    parts = spec.split("/")
    return int(parts[0]), int(parts[1]), parts[2] if len(parts) > 2 else ""
