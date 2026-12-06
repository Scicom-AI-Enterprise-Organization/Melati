from roundtrip.vote import vote_row

KINDS = {"laughs", "cries", "happy", "sad", "angry"}


def text(ref, a, b, **kw):
    return vote_row(ref, [a, b], KINDS, **kw)[0]


def test_a_pseudo_label_one_stt_confirms_stays():
    assert text("ya betul [laughs] macam tu", "ya betul [laughs] macam tu", "ya betul macam tu") == "ya betul [laughs] macam tu"


def test_a_pseudo_label_no_stt_writes_goes():
    assert text("ya betul [laughs] macam tu", "ya betul macam tu", "ya betul macam tu") == "ya betul macam tu"


def test_a_sound_both_stts_write_is_added_once():
    assert text("ya betul macam tu", "ya betul [cries] macam tu", "ya betul macam [cries] tu") == "ya betul [cries] macam tu"


def test_one_stt_alone_adds_nothing():
    assert text("ya betul macam tu", "ya betul [cries] macam tu", "ya betul macam tu") == "ya betul macam tu"


def test_three_votes_are_one_tag():
    t, who, n = vote_row("ya [laughs] betul", ["ya [laughs] betul", "ya [laughs] betul"], KINDS)
    assert t == "ya [laughs] betul" and who == [("laughs", (0, 1, 2))] and n == 3


def test_scopes_vote_by_overlap_and_keep_the_first_voters_extent():
    assert text("<sad>saya penat</sad> sangat hari ini", "<sad>saya penat sangat</sad> hari ini", "saya penat sangat hari ini") \
        == "<sad>saya penat</sad> sangat hari ini"
    assert text("saya penat sangat hari ini", "<sad>saya penat sangat</sad> hari ini", "saya <sad>penat sangat hari ini</sad>") \
        == "<sad>saya penat sangat</sad> hari ini"


def test_an_stt_far_from_the_words_casts_no_vote():
    t, _, n = vote_row("ya betul macam tu", ["lain [cries] sekali ayat", "bukan [cries] ini juga"], KINDS)
    assert t == "ya betul macam tu" and n == 1
    t, _, n = vote_row("ya betul [laughs] macam tu", ["lain sekali ayat", "ya betul [laughs] macam tu"], KINDS)
    assert t == "ya betul [laughs] macam tu" and n == 2


def test_emotions_do_not_share_words():
    t = text("<happy>saya suka ini</happy>", "<happy>saya suka ini</happy>", "<angry>saya suka ini</angry>")
    assert t == "<happy>saya suka ini</happy>"
    t, who, _ = vote_row("<happy>saya suka ini</happy>", ["<angry>saya suka ini</angry>", "<angry>saya suka ini</angry>"], KINDS)
    assert t == "<angry>saya suka ini</angry>"


def test_a_kind_not_voted_on_is_dropped():
    assert text("ya [hums] betul", "ya [hums] betul", "ya [hums] betul") == "ya betul"
