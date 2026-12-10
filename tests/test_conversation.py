import json

import numpy as np
import soundfile as sf

from melati import conversation as C
from melati import pipeline as P
from melati import stage_export as SE
from melati.tags import Annotation, Event, Span, Word, render, well_formed

CFG = dict(SE.DEFAULTS, conv_min_s=5.0)


def seg_row(rid, k, speaker, start, words, events=(), emotion=(), **more):
    """A released segment row: `words` are (text, start, end) in the row's own time."""
    ann = Annotation(words=[Word(t, s, e) for t, s, e in words], events=list(events), emotion=list(emotion))
    end = start + words[-1][2] + 0.15
    return dict({"id": f"{rid}_{k:04d}", "recording": rid, "speaker": f"{rid}_{speaker}", "start": start, "end": end,
                 "duration": end - start, "language": "en", "annotation": json.dumps(ann.to_json()), "mos": 3.5,
                 "audio_version": "mix", "align_score": 0.9, "sounds": [{"label": "Speech", "p": 0.9}]}, **more)


def seg_of(row, **more):
    return dict({"seg": row["id"], "speaker": row["speaker"].split("_", 1)[1], "start": row["start"],
                 "end": row["end"], "speech_start": row["start"] + 0.1, "speech_end": row["end"] - 0.1}, **more)


def piece(rid, k, s, e, speakers, text, score=0.9, **more):
    n = len(text.split())
    words = [{"w": w, "s": 0.1 + i * (e - s) / n, "e": 0.1 + (i + 1) * (e - s) / n, "c": 0.9}
             for i, w in enumerate(text.split())]
    return dict({"id": f"{rid}_p{k:04d}", "s": s, "e": e, "speakers": speakers,
                 "kind": "overlap" if len(speakers) > 1 else "turn" if speakers else "unowned",
                 "clip": [s - 0.1, e + 0.1], "text": text, "language": "en", "detected_language": "en",
                 "words": words if text else [], "score": score}, **more)


def talk():
    """Two speakers: a row each, a "yeah" under a second between them, a second row of the first speaker after a
    long silence in their own turn, and speech two of them shared."""
    rows = [seg_row("r1", 0, "S01", 0.0, [("so", 0.2, 0.5), ("we", 0.6, 0.8), ("went", 0.9, 3.0)],
                    events=[Event("laughs", 2.2, 2.8, 0.99, "heads-frames")], emotion=[Span("happy", 0, 2, 0.8)]),
            seg_row("r1", 1, "S02", 4.5, [("on", 0.2, 0.5), ("a", 0.6, 0.7), ("Saturday", 0.8, 3.2)]),
            seg_row("r1", 2, "S02", 10.0, [("really", 0.2, 2.0)]),
            seg_row("r1", 3, "S01", 13.5, [("it", 0.2, 0.4), ("was", 0.5, 0.8), ("closed", 0.9, 2.5)])]
    conv = {"pieces": [piece("r1", 0, 3.6, 4.0, ["S02"], "yeah"),
                       piece("r1", 1, 12.4, 13.2, ["S01", "S02"], "no no")],
            "between": [{"s": 7.9, "e": 10.0, "cands": [{"s": 8.6, "e": 9.0, "dist": {"breath": 0.95}, "by": "heads"}]}]}
    turns = [(0.0, 3.3, "S01"), (3.5, 13.0, "S02"), (12.3, 16.5, "S01")]       # both talk from 12.3 to 13.0
    return rows, [seg_of(r) for r in rows], conv, turns


def test_the_speech_no_segment_holds_is_found_with_its_speakers():
    islands = [(0.0, 3.0), (3.4, 3.8), (5.0, 8.0), (9.0, 9.1), (20.0, 21.0)]
    segs = [{"speech_start": 0.0, "speech_end": 2.0}, {"speech_start": 5.0, "speech_end": 8.0}]
    turns = [(0.0, 2.6, "S01"), (2.4, 4.0, "S02")]
    got = C.pieces("r1", islands, segs, turns, 30.0)
    assert [(p["s"], p["e"], p["kind"], p["speakers"]) for p in got] == [
        (2.0, 3.0, "overlap", ["S01", "S02"]), (3.4, 3.8, "turn", ["S02"]), (20.0, 21.0, "unowned", [])]
    assert got[0]["clip"] == [2.0, 3.15]            # no context taken from the segment it was cut out of
    assert got[1]["clip"] == [3.25, 3.95] and got[2]["id"] == "r1_p0002"
    assert C.between([{"start": 0.0, "end": 2.2}, {"start": 2.3, "end": 3.0}, {"start": 4.0, "end": 8.0},
                      {"start": 20.0, "end": 21.0}]) == [(3.0, 4.0)]


def test_a_conversation_row_holds_every_speaker_the_pauses_and_the_tags():
    rows, segs, conv, turns = talk()
    out = C.rows("r1", rows, segs, conv, turns, CFG)
    assert len(out) == 1
    row, (a, b), version = out[0]
    assert (a, b, version) == (0.0, rows[-1]["end"], "mix") and row["id"] == "r1_c0000"
    assert row["tagged_text"] == ("<|speaker:0|><happy>so we went</happy> [laughs]\n"
                                  "<|speaker:1|>yeah on a Saturday [pause] [breathes] really\n"
                                  "<|speaker:0|><overlap>no</overlap> no it was closed")
    assert row["text"] == "<|speaker:0|>so we went\n<|speaker:1|>yeah on a Saturday really\n<|speaker:0|>no no it was closed"
    assert all(well_formed(line.split("|>", 1)[1]) for line in row["tagged_text"].split("\n"))
    assert (row["n_speakers"], row["n_turns"], row["n_segments"], row["n_added_turns"], row["n_overlaps"]) == (2, 3, 4, 2, 1)
    assert row["speakers"] == ["r1_S01", "r1_S02"] and row["segments"] == [r["id"] for r in rows]
    assert (row["n_events"], row["n_between_events"], row["n_pauses"]) == (2, 1, 1)
    ann = json.loads(row["annotation"])
    assert [w["speaker"] for w in ann["words"]] == [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    assert [(t["speaker"], t["first"], t["last"]) for t in ann["turns"]] == [(0, 0, 2), (1, 3, 7), (0, 8, 12)]
    breath = next(e for e in ann["events"] if e["kind"] == "breathes")
    assert (breath["start"], breath["speaker"], breath["source"]) == (8.6, 1, "heads-between")
    assert row["longest_pause_s"] > 2.0 and row["unwritten_s"] == 0.0 and row["mos"] == 3.5
    # the second "no" is the first speaker's alone: only the word both turns hold is overlap
    assert ann["turns"][2]["ids"] == ["r1_p0001", "r1_p0001_1", "r1_0003"] and ann["overlap"][0]["first"] == 8 \
        and ann["overlap"][0]["last"] == 8


def test_a_piece_two_speakers_share_is_given_out_word_by_word():
    p = piece("r1", 0, 10.0, 13.0, ["S02", "S01"], "naik sekarang betul kan minyak sama")
    turns = [(5.0, 12.0, "S01"), (11.0, 14.0, "S02")]             # S01 alone, both, S02 alone
    got = C.runs_of(p, turns, 0.15)
    assert [(i["speaker"], i["kind"], " ".join(w["w"] for w in i["words"])) for i in got] == [
        ("S01", "turn", "naik sekarang"), ("S01", "overlap", "betul kan"), ("S02", "turn", "minyak sama")]
    assert [i["id"] for i in got] == ["r1_p0000", "r1_p0000_1", "r1_p0000_2"]
    assert all(a["e"] <= b["s"] + 1e-9 for a, b in zip(got, got[1:])) and got[0]["s"] >= p["clip"][0]


def test_a_word_the_aligner_ends_over_the_next_keeps_the_runs_in_order():
    p = piece("r1", 0, 10.0, 13.0, ["S02", "S01"], "naik sekarang betul kan minyak sama")
    ends = [(0.1, 0.5), (0.5, 0.9), (0.9, 2.2), (1.0, 1.3), (1.3, 1.6), (1.6, 2.0)]   # "betul" ends over three
    p["words"] = [dict(w, s=a, e=b) for w, (a, b) in zip(p["words"], ends)]
    turns = [(5.0, 10.95, "S01"), (10.95, 14.0, "S02"), (10.5, 11.2, "S01")]
    got = C.runs_of(p, turns, 0.15)
    assert all(i["s"] <= i["e"] for i in got) and all(a["s"] <= b["s"] for a, b in zip(got, got[1:]))
    assert all(i["s"] - 1e-6 <= w["s"] <= w["e"] <= i["e"] + 1e-6 for i in got for w in i["words"])
    assert [i["speaker"] for i in got] == ["S01", "S01", "S02"] and got[0]["words"][-1]["e"] == got[1]["words"][0]["s"]


def test_a_piece_whose_words_go_back_is_left_unwritten_and_a_row_always_stays():
    from collections import Counter
    it = lambda i, s, starts, row=None: {"id": i, "s": s, "e": max(starts) + 0.3, "row": row,   # noqa: E731
                                         "words": [{"w": "x", "s": t, "e": t + 0.2} for t in starts]}
    items = [it("A", 0.0, [0.2, 3.0], row={}), it("p1", 1.0, [1.2]), it("p2", 3.5, [3.6]), it("p3", 4.0, [6.0]),
             it("B", 4.5, [4.6, 5.0], row={})]
    unwritten, why = [], Counter()
    got = C.in_order(items, unwritten, why)
    assert [i["id"] for i in got] == ["A", "p2", "B"] and why["out_of_order"] == 2
    assert sorted(unwritten) == [(1.0, 1.5), (4.0, 6.3)]
    words = [w["s"] for i in got for w in i["words"]]
    assert all(a <= b + 0.5 for a, b in zip(words, words[1:]))


def test_a_stretch_ends_at_speech_nobody_wrote_at_a_long_pause_and_at_a_window_edge():
    rows, segs, conv, turns = talk()
    conv["pieces"][0]["score"] = 0.3                     # the "yeah" does not fit its audio: speech with no text
    stats = {}
    out = C.rows("r1", rows, segs, conv, turns, CFG, stats=stats)
    assert [r["segments"] for r, _, _ in out] == [[r["id"] for r in rows[1:]]] and stats["align"] == 1
    assert out[0][0]["tagged_text"].startswith("<|speaker:0|>on a Saturday")       # numbered within the stretch
    rows, segs, conv, turns = talk()
    assert C.rows("r1", rows, segs, conv, turns, dict(CFG, conv_max_pause_s=1.0, conv_min_s=1.0))[0][0]["segments"] == \
        [rows[0]["id"], rows[1]["id"]]
    rows, segs, conv, turns = talk()                     # a row the release left out is speech nobody wrote
    assert [r["segments"] for r, _, _ in C.rows("r1", rows[:1] + rows[2:], segs, conv, turns, dict(CFG, conv_min_s=1.0))] \
        == [[rows[0]["id"]], [rows[2]["id"], rows[3]["id"]]]       # the first with the "yeah" after it
    rows, segs, conv, turns = talk()
    for r in rows[2:]:
        r["speaker"] = r["speaker"].replace("_S", "_w1S")
    conv["pieces"][1]["speakers"] = ["w1S01", "w1S02"]
    got = C.rows("r1", rows, segs, conv, turns, dict(CFG, conv_min_s=1.0))
    assert [r["segments"] for r, _, _ in got] == [[rows[0]["id"], rows[1]["id"]], [rows[2]["id"], rows[3]["id"]]]
    assert got[0][0]["next"] == got[1][0]["id"] and got[1][0]["prev"] == got[0][0]["id"]


def test_a_sound_tagged_between_segments_is_not_speech_nobody_wrote():
    rows, segs, conv, turns = talk()
    conv["pieces"].append(piece("r1", 2, 8.5, 9.1, ["S02"], ""))      # voiced, no words: the breath of the gap
    conv["pieces"].sort(key=lambda p: p["s"])
    stats = {}
    out = C.rows("r1", rows, segs, conv, turns, CFG, stats=stats)
    assert stats["no_text"] == 1 and [r["segments"] for r, _, _ in out] == [[r["id"] for r in rows]]
    assert "[breathes]" in out[0][0]["tagged_text"] and out[0][0]["unwritten_s"] <= 0.3
    conv["between"] = []                                 # with no tag over it, it is speech with no text
    assert [r["segments"] for r, _, _ in C.rows("r1", rows, segs, conv, turns, dict(CFG, conv_min_s=1.0))] == \
        [[rows[0]["id"], rows[1]["id"]], [rows[2]["id"], rows[3]["id"]]]


def test_a_long_run_is_cut_at_its_longest_pause():
    items = [{"s": 10.0 * k, "e": 10.0 * k + (9.0 if k != 7 else 7.0), "speaker": "S01"} for k in range(20)]
    cfg = dict(CFG, conv_max_s=120.0, conv_prefer_s=60.0, conv_max_pause_s=5.0)
    got = C.plan(items, [], cfg)
    assert [len(st) for st in got] == [8, 12] and got[0][-1]["e"] == 77.0
    assert C.plan(items, [(77.5, 79.0)], cfg)[0][-1]["e"] == 77.0 and C.plan(items[:1], [], cfg) == []


def test_an_overlap_can_be_left_unwritten():
    rows, segs, conv, turns = talk()
    out = C.rows("r1", rows, segs, conv, turns, dict(CFG, conv_overlap=False))
    assert [r["n_overlaps"] for r, _, _ in out] == [0] and out[0][0]["segments"] == [r["id"] for r in rows[:3]]


def test_a_pause_and_a_sound_between_rows_sit_in_the_gap_they_were_found_in():
    w = [Word("a", 0.0, 0.1), Word("b", 0.2, 0.3), Word("c", 2.0, 2.4)]
    assert render(Annotation(words=w, events=[Event("pause", 0.3, 2.0, 1.0, "pause")])) == "a b [pause] c"
    assert render(Annotation(words=w, events=[Event("laughs", 0.3, 2.0, 1.0, "frames-between")])) == "a b [laughs] c"
    assert render(Annotation(words=w, delivery=[Span("overlap", 1, 2)])) == "a <overlap>b c</overlap>"


def test_the_export_writes_conversation_rows_beside_the_segments(tmp_path):
    d = tmp_path / "work" / "r1"
    d.mkdir(parents=True)
    t = np.arange(P.SR24 * 30) / P.SR24
    voice = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    src = tmp_path / "episode.flac"
    sf.write(src, voice, P.SR24)
    sf.write(d / "vocal24k.flac", voice, P.SR24)
    n = int(30 / 0.05)
    np.savez(d / "stems.npz", frame_s=0.05, mix=np.full(n, -20, np.float16), speech=np.full(n, -20, np.float16),
             music=np.full(n, -80, np.float16), sfx=np.full(n, -80, np.float16))
    (d / "sep.json").write_text(json.dumps({"gain_db": 0.0, "duration_s": 30.0}))
    (d / "diar.json").write_text(json.dumps({"turns": [[0.0, 12.0, "S01"], [12.5, 30.0, "S02"]]}))
    spans = [(0.0, 11.0, "S01"), (13.0, 24.0, "S02")]
    P.write_jsonl(d / "segments.jsonl", [
        {"seg": f"r1_{k:04d}", "rec": "r1", "speaker": spk, "start": a, "end": b, "speech_start": a + 0.25,
         "speech_end": b - 0.4} for k, (a, b, spk) in enumerate(spans)])
    P.write_jsonl(d / "asr.jsonl", [{"seg": f"r1_{k:04d}", "text": "hello there", "language": "en",
                                     "detected_language": "en"} for k in range(2)])
    P.write_jsonl(d / "align.jsonl", [{"seg": f"r1_{k:04d}", "score": 0.9, "tail_s": 0.6, "words": [
        {"w": "hello", "s": 0.3, "e": 5.0, "c": 0.9}, {"w": "there", "s": 5.2, "e": 10.4, "c": 0.9}]} for k in range(2)])
    for name in ("mos", "tags", "fill"):
        P.write_jsonl(d / f"{name}.jsonl", [{"seg": f"r1_{k:04d}"} for k in range(2)])
    rec = {"id": "r1", "path": str(src), "stem": "episode"}
    assert P.conversation_rows(tmp_path / "work", rec, {}) == []          # the conv stage has not run
    (d / "conv.json").write_text(json.dumps({"pieces": [piece("r1", 0, 11.6, 12.0, ["S01"], "okay")], "between": []}))
    out = tmp_path / "export"
    assert P._export(tmp_path / "work", out, rec, {}) == 2
    talks = P.read_jsonl(d / "conversations.jsonl")
    assert len(talks) == 1 and talks[0]["text"] == "<|speaker:0|>hello there okay\n<|speaker:1|>hello there"
    x, sr = sf.read(str(out / talks[0]["audio"]))
    assert sr == P.SR24 and abs(len(x) / sr - talks[0]["duration"]) < 0.001 and talks[0]["duration"] > 23
    assert talks[0]["source_stem"] == "episode" and talks[0]["lufs"] is not None


def test_a_youtube_id_holding_p_is_not_a_piece():
    from melati.conversation import is_piece
    assert is_piece("ytja_83Fs_pOSIG4_p0003") and not is_piece("ytja_83Fs_pOSIG4_0003")
    assert not is_piece("ytja_83Fs_pOSIG4_c0000") and is_piece("ytja_83Fs_pOSIG4_p0000_2")
