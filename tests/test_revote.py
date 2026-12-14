from roundtrip.revote import revote


def test_a_tag_stays_with_either_other_voter_and_goes_with_neither():
    ref = "<happy>saya [laughs] suka</happy> makan [breathes] nasi"
    same = "saya [laughs] suka makan nasi"
    text, who = revote(ref, same, {"breathes"})
    assert text == ref
    assert who[("laughs", "row+stt")] == 1 and who[("breathes", "row+outside")] == 1
    text, who = revote(ref, "saya suka makan nasi", set())
    assert text == "<happy>saya suka</happy> makan nasi"
    assert who[("laughs", "dropped")] == 1 and who[("breathes", "dropped")] == 1


def test_a_tag_is_added_where_the_whisper_put_it_when_the_outside_recogniser_heard_it():
    ref = "<happy>saya suka</happy> makan nasi"
    text, who = revote(ref, "saya suka [coughs] makan nasi [laughs]", {"coughs"})
    assert text == "<happy>saya suka [coughs]</happy> makan nasi"
    assert who[("coughs", "stt+outside")] == 1 and ("laughs", "stt+outside") not in who


def test_an_absent_voter_never_drops_a_tag():
    ref = "saya [laughs] suka"
    assert revote(ref, None, None)[0] == ref
    assert revote(ref, None, set())[0] == ref                       # no Whisper: the outside one alone cannot drop
    assert revote(ref, "completely other words here now", set())[0] == ref   # a far transcript casts no vote
    assert revote(ref, "saya suka", None)[0] == ref
    assert revote("saya [gasps] suka", "saya suka", set())[0] == "saya [gasps] suka"   # not a voted kind


def test_a_kept_kind_is_never_dropped():
    ref = "saya [laughs] suka [coughs] makan nasi"
    text, who = revote(ref, "saya suka makan nasi", set(), keep=("laughs",))
    assert text == "saya [laughs] suka makan nasi"
    assert who[("laughs", "row alone, kept")] == 1 and who[("coughs", "dropped")] == 1
