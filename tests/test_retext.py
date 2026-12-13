from roundtrip.retext import AGREED, FOUR_POINTS, FOUR_SCOPES, transfer


def test_agreed_and_four():
    rt6 = "[breathes] <happy>Wuih. Agak seraga dari situ, [laughs] ya. [gasps] Lepas tu, dia terangkan lagi tu.</happy>"
    agreed = "[breathes] <happy>Wuih. Agak seraga dari situ, [laughs] ya. Lepas tu, dia terangkan lagi tu.</happy> [coughs]"
    assert transfer(rt6, agreed, AGREED) == ("[breathes] <happy>Wuih. Agak seraga dari situ, [laughs] ya. [gasps] Lepas "
                                             "tu, dia terangkan lagi tu. [coughs]</happy>")
    malay = "[cries] Gagak, ular, semua ada. Dapat suara lah dia. [cries] Hmm, nak nik. [laughs]"
    base = "Gagak, ular, semua ada. Dapat suara lah dia. Hmm, nak nik. [laughs] [gasps]"
    assert transfer(base, malay, FOUR_POINTS, FOUR_SCOPES) == \
        "[cries] Gagak, ular, semua ada. Dapat suara lah dia. [cries] Hmm, nak nik. [laughs]"


def test_scope():
    base = "<angry>jangan buat macam tu lagi</angry> okay"
    rel = "<angry><shout>jangan buat</shout> macam tu lagi</angry> okay"
    assert transfer(base, rel, FOUR_POINTS, FOUR_SCOPES) == "<angry><shout>jangan buat</shout> macam tu lagi</angry> okay"
    # a shout crossing the emotion's edge is left out
    assert transfer(base, "jangan buat macam tu <shout>lagi okay</shout>", FOUR_POINTS, FOUR_SCOPES) == base


def test_words_differ():
    assert transfer("hello there my friend", "hello [laughs] their my friend", {"laughs"}) == \
        "hello [laughs] there my friend"
