import json

from melati import join as J
from melati.tags import Annotation, Event, Span, Word


def row(seg, spk, start, words, emotion=(), events=(), version="mix"):
    ann = Annotation(words=[Word(w, s, e) for w, s, e in words], events=list(events), emotion=list(emotion))
    dur = max(e for _, _, e in words) + 0.15
    return {"id": seg, "speaker": spk, "start": start, "end": round(start + dur, 3), "duration": round(dur, 3),
            "language": "de", "annotation": json.dumps(ann.to_json()), "audio_version": version, "mos": 3.0,
            "dnsmos": 3.1, "align_score": 0.9, "sounds": None, "edge_clip_start": False, "edge_clip_end": False}


SEGS = [{"seg": f"r_{k:04d}", "islands": isl} for k, isl in
        enumerate([[[0.1, 1.0]], [[1.5, 2.4]], [[3.0, 3.8]], [[6.0, 6.8]]])]
ISL = [[0.1, 1.0], [1.5, 2.4], [3.0, 3.8], [6.0, 6.8]]
CFG = {"join_max_gap_s": 1.0, "join_max_s": 20.0, "join_pause_tag_s": 1.0}


def rows4():
    return [row("r_0000", "A", 0.0, [("guten", 0.15, 0.5), ("Tag", 0.55, 0.9)], emotion=[Span("happy", 0, 1)]),
            row("r_0001", "A", 1.4, [("wie", 0.15, 0.4), ("geht's", 0.45, 0.9)], emotion=[Span("happy", 0, 1)],
                events=[Event("laughs", 0.9, 1.0)]),
            row("r_0002", "B", 2.9, [("gut", 0.15, 0.8)]),
            row("r_0003", "B", 5.9, [("danke", 0.15, 0.8)])]


def test_groups_join_one_speaker_across_silence_only():
    assert J.groups(rows4(), SEGS, ISL, CFG) == [[0, 1], [2], [3]]   # B's rows are 2.05 s apart


def test_no_join_across_unheld_speech_or_a_dropped_segment():
    isl = ISL + [[1.1, 1.3]]                                         # someone speaks in A's pause
    assert J.groups(rows4(), SEGS, isl, CFG)[0] == [0]
    r = rows4()
    del r[1]                                                         # r_0001 left out of the release
    r[1]["speaker"] = "A"
    assert [len(g) for g in J.groups(r, SEGS, ISL, dict(CFG, join_max_gap_s=5))] == [1, 1, 1]


def test_no_join_across_versions_or_past_the_cap():
    r = rows4()
    r[1]["audio_version"] = "vocal"
    assert J.groups(r, SEGS, ISL, CFG)[0] == [0]
    assert J.groups(rows4(), SEGS, ISL, dict(CFG, join_max_s=2.0))[0] == [0]


def test_build_shifts_words_and_merges_spans():
    r = rows4()
    out = J.rows("r", r, SEGS, ISL, CFG)
    j, (t0, t1), version = out[0]
    ann = json.loads(j["annotation"])
    assert [w["text"] for w in ann["words"]] == ["guten", "Tag", "wie", "geht's"]
    assert ann["words"][2]["start"] == 1.55 and (t0, t1) == (0.0, r[1]["end"])
    assert ann["emotion"] == [{"label": "happy", "first": 0, "last": 3, "conf": 1.0, "source": ""}]
    assert ann["events"][0]["kind"] == "laughs" and ann["events"][0]["start"] == 2.3
    assert j["segments"] == ["r_0000", "r_0001"] and j["n_pauses"] == 0 and j["n_events"] == 1
    assert j["text"] == "guten Tag wie geht's" and j["tagged_text"].startswith("<happy>")
    assert [x[0]["prev"] for x in out] == [None, "r_j0000", "r_j0001"]


def test_a_long_silence_across_a_join_is_a_pause():
    r = [row("r_0000", "A", 0.0, [("eins", 0.15, 0.5)]), row("r_0001", "A", 0.9, [("zwei", 0.9, 1.2)])]
    segs = [{"seg": "r_0000", "islands": [[0.1, 0.6]]}, {"seg": "r_0001", "islands": [[1.7, 2.1]]}]
    j = J.rows("r", r, segs, [[0.1, 0.6], [1.7, 2.1]], CFG)[0][0]
    assert j["n_pauses"] == 1 and "[pause]" in j["tagged_text"]


def test_unknown_islands_join_nothing():
    assert J.groups(rows4(), SEGS, None, CFG) == [[0], [1], [2], [3]]
