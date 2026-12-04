"""The tags in a Melati `tagged_text`, read back from any text: what the round trip writes, speaks and hears again.

    <happy>hello [coughs] sorry</happy> [laughs]

Point tags are `[...]` (a sound at a place); scopes are `<name>...</name>` (emotion, whisper). A scope counts once, by
its name; a point tag once per occurrence. Words are what is left with every tag removed.
"""
import re
from collections import Counter

POINT = re.compile(r"\[([a-z][a-z ]*[a-z])\]")
OPEN = re.compile(r"<([a-z]+)>")
ANY = re.compile(r"\[[a-z][a-z ]*[a-z]\]|</?[a-z]+>")
EMOTIONS = ("happy", "sad", "angry", "surprised", "fearful")
KINDS = ["breathes", "laughs", "sniffs", "coughs", "clears throat", "whisper", *EMOTIONS]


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
