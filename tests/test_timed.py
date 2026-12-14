from roundtrip.retext import tokens
from roundtrip.timed import chunks, timed_text, untimed


def W(*xs):
    return [{"text": t, "start": a, "end": b} for t, a, b in xs]


def test_point_tag_is_its_own_segment_with_the_event_times():
    words = W(("Okay,", 0.236, 0.614), ("leg,", 0.613, 0.889), ("minggu", 0.898, 1.154), ("ni.", 1.15, 1.42))
    ev = [{"kind": "laughs", "start": 0.0, "end": 0.2}]
    t = timed_text("[laughs] <happy>Okay, leg, minggu ni.</happy>", words, ev, 1.5)
    assert t == "<|0.00|>[laughs]<|0.20|><|0.24|><happy>Okay, leg, minggu ni.</happy><|1.42|>"
    assert chunks(t)[0] == (0.0, 0.2, "[laughs]")
    assert tokens(untimed(t)) == tokens("[laughs] <happy>Okay, leg, minggu ni.</happy>")


def test_tag_without_an_event_takes_the_gap_and_sentences_split():
    words = W(("Yes.", 0.1, 0.5), ("No", 1.0, 1.2), ("way", 1.2, 1.5), ("really", 2.4, 2.9))
    t = timed_text("Yes. No way [breathes] really", words, [], 3.0)
    assert chunks(t) == [(0.1, 0.5, "Yes."), (1.0, 1.5, "No way"), (1.5, 2.4, "[breathes]"), (2.4, 2.9, "really")]


def test_times_never_go_back_and_scope_spans_segments():
    words = W(("a", 0.0, 1.0), ("b", 0.9, 1.1), ("c", 2.0, 2.2))
    t = timed_text("<sad>a [sighs] b</sad> c", words, [{"kind": "sighs", "start": 0.2, "end": 0.6}], 2.5)
    c = chunks(t)
    assert [x[2] for x in c] == ["<sad>a", "[sighs]", "b</sad>", "c"]
    assert all(a <= b for a, b, _ in c) and all(c[i][1] <= c[i + 1][0] for i in range(len(c) - 1))


def test_rows_that_cannot_be_timed():
    words = W(("a", 0.0, 1.0))
    assert timed_text("a b", words, [], 2.0) is None            # words differ
    assert timed_text("a", words, [], 31.0) is None             # over 30 s
    assert timed_text("[laughs]", [], [], 1.0) is None          # no words


def test_scope_opening_inside_a_phrase():
    words = W(("lokal", 0.0, 0.4), ("ke,", 0.4, 0.6), ("dekat", 0.6, 0.9), ("luar.", 0.9, 1.2))
    t = timed_text("lokal ke, <happy>dekat luar.</happy>", words, [], 1.5)
    assert t == "<|0.00|>lokal ke, <happy>dekat luar.</happy><|1.20|>"


def test_text_without_spaces_is_timed_by_letter():
    words = W(("你", 0.0, 0.2), ("好", 0.2, 0.4), ("再", 1.0, 1.2), ("见", 1.2, 1.5))
    t = timed_text("你好 [laughs] 再见", words, [], 2.0)
    assert chunks(t) == [(0.0, 0.4, "你好"), (0.4, 1.0, "[laughs]"), (1.0, 1.5, "再见")]
    assert timed_text("你好 [laughs] 再会", words, [], 2.0) is None
