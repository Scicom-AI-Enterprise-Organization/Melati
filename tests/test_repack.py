"""scripts/repack_release.py on an annotation as published: a filler of several tokens becomes one word a filler,
and the spans that index words move with them."""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from melati.tags import Annotation, render  # noqa: E402


def published():
    words = [{"text": "- hmm", "start": 0.1, "end": 0.4, "conf": 1.0, "filler": True},
             {"text": "saya", "start": 0.5, "end": 0.8, "conf": 0.9, "filler": False},
             {"text": "uh, uh", "start": 0.9, "end": 1.5, "conf": 1.0, "filler": True},
             {"text": "suka", "start": 1.6, "end": 1.9, "conf": 0.9, "filler": False},
             {"text": "erm", "start": 2.0, "end": 2.2, "conf": 1.0, "filler": True}]
    ann = {"words": words, "events": [],
           "emotion": [{"label": "happy", "first": 1, "last": 3, "conf": 0.9, "source": "x"}], "delivery": []}
    return {"annotation": json.dumps(ann), "text": "- hmm saya uh, uh suka erm", "n_fillers": 3, "squeezed_words": 0,
            "duration": 2.35,
            "tagged_text": "- hmm <happy>saya uh, uh suka</happy> erm",
            "tagged_text_hesitates": "[hesitates] <happy>saya [hesitates] suka</happy> [hesitates]"}


def test_a_filler_of_several_tokens_is_split_and_the_spans_follow():
    from repack_release import fix_row
    r = published()
    assert fix_row(r) == (2, 0)
    ann = json.loads(r["annotation"])
    assert [w["text"] for w in ann["words"]] == ["hmm", "saya", "uh,", "uh", "suka", "erm"]
    assert [(w["start"], w["end"]) for w in ann["words"][2:4]] == [(0.9, 1.2), (1.2, 1.5)]
    assert ann["emotion"][0]["first"] == 1 and ann["emotion"][0]["last"] == 4       # saya .. suka, one word longer
    assert r["text"] == "hmm saya uh, uh suka erm" and r["n_fillers"] == 4
    assert r["tagged_text"] == "hmm <happy>saya uh, uh suka</happy> erm"
    assert r["tagged_text_hesitates"] == "[hesitates] <happy>saya [hesitates] [hesitates] suka</happy> [hesitates]"
    assert r["tagged_text"] == render(Annotation.from_json(ann))


def test_a_row_with_nothing_to_split_is_left_as_published():
    from repack_release import fix_row
    r = published()
    ann = json.loads(r["annotation"])
    ann["words"] = [w for w in ann["words"] if " " not in w["text"]]
    ann["emotion"] = []
    r["annotation"] = before = json.dumps(ann)
    assert fix_row(r) == (0, 0) and r["annotation"] == before


def test_an_event_past_the_row_ends_with_its_audio():
    from repack_release import fix_row
    r = published()
    ann = json.loads(r["annotation"])
    ann["events"] = [{"kind": "laughs", "start": 2.25, "end": 2.45, "conf": 0.99, "source": "heads-frames",
                      "overlap": 0.0}]
    r["annotation"] = json.dumps(ann)
    assert fix_row(r) == (2, 1)
    ev = json.loads(r["annotation"])["events"]
    assert ev[0]["end"] == 2.35 and r["tagged_text"].endswith("erm [laughs]")
