from roundtrip.expr_sets import EMOTION, SOUND, Script, confirm_row, cut_points, kind_of, placed, timed_script


def test_kinds():
    assert kind_of("laughs softly", SOUND) == "laughs"
    assert kind_of("Exasperated Sigh", SOUND) == "sighs"
    assert kind_of("clears throat", SOUND) == "clears throat"
    assert kind_of("Sharp Inhale", SOUND) == "gasps"
    assert kind_of("crying", SOUND) == "cries"
    assert kind_of("humming", SOUND) == "hums" and kind_of("human", SOUND) is None
    assert kind_of("scared", EMOTION) == "fearful" and kind_of("frustrated", EMOTION) == "angry"
    assert kind_of("sarcastic", EMOTION) is None and kind_of("warm", EMOTION) is None


def test_render():
    sc = Script("hello there friend".split(), [(1, "laughs"), (3, "sighs")], [(0, 3, "happy"), (1, 3, "whisper")])
    assert sc.render() == "<happy>hello [laughs] <whisper>there friend [sighs]</whisper></happy>"
    # two emotions over the same words: the first stays
    assert Script(["a"], [], [(0, 1, "sad"), (0, 1, "happy")]).render() == "<sad>a</sad>"


def test_placed():
    words = "Tak boleh, tak boleh, kelakar sangat!".split()
    assert placed(words, "Tak boleh tak boleh [laughs] kelakar sangat", {"laughs"}) == [(4, "laughs")]
    assert placed(words, "[laughs] tak boleh, tak boleh, kelakar sangat", {"laughs"}) == [(0, "laughs")]
    assert placed(words, "Tak boleh, tak boleh, kelakar sangat. [laughs]", {"laughs"}) == [(6, "laughs")]


def test_timed():
    words = [("a", 0.0, 0.5), ("b", 1.0, 1.5), ("c", 2.0, 2.5)]
    sc = timed_script(words, [(0.8, "sighs")], [(0.9, 2.6, "whisper")])
    assert sc.render() == "a [sighs] <whisper>b c</whisper>"
    long = [(f"w{i}", i * 2.0, i * 2.0 + 1.0) for i in range(30)]
    cuts = cut_points(long, 60.0)
    assert all(b - a <= 30 for a, b in cuts) and cuts[0][0] == 0 and cuts[-1][1] == 60.0


def row(source, origin="prompted", level=-20.0):
    return {"source": source.to_json(), "origin": origin, "level_db": level}


def test_confirm():
    sc = Script("I am so tired".split(), [(0, "sighs")], [(0, 4, "sad"), (0, 4, "whisper")])
    # the released Whisper heard a sigh after "so" and breathed: the sigh moves there, the breath is added;
    # emotion2vec+ hears sadness; the clip is 8 dB under its voice: a whisper
    out, wer, why = confirm_row(row(sc, level=-28), "I am so [sighs] tired [breathes]", None,
                                {"sad": 0.6, "neutral": 0.3}, -20.0, 0.3)
    assert out.render() == "<sad><whisper>I am so [sighs] tired [breathes]</whisper></sad>" and wer == 0
    # nobody heard the sigh, the emotion or the whisper
    out, _, why = confirm_row(row(sc), "I am so tired", "I am so tired", {"neutral": 0.9, "sad": 0.05}, -20.0, 0.3)
    assert out.render() == "I am so tired" and why[("sighs", "dropped")] == 1
    # NVASR heard it
    out, _, _ = confirm_row(row(sc), "I am so tired", "[sighs] I am so tired", {"neutral": 1.0}, -20.0, 0.3)
    assert out.render() == "[sighs] I am so tired"
    # annotated sounds stay without a labeller
    out, _, _ = confirm_row(row(sc, "annotated"), "I am so tired", None, {"neutral": 1.0}, -20.0, 0.3)
    assert "[sighs]" in out.render()
    # the words are not what was said
    out, cer, _ = confirm_row(row(sc), "something else entirely here", None, {}, -20.0, 0.15)
    assert out is None and cer > 0.15
    # spelled numbers against digits are not a difference; the transcript's words are kept
    sc2 = Script("Aku bayar sembilan ratus ringgit untuk telefon ni".split(), [(0, "sighs")], [])
    out, cer, _ = confirm_row(row(sc2), "[sighs] Aku bayar RM900 untuk telefon ni.", None, {}, -20.0, 0.15)
    assert cer == 0 and out.render() == "[sighs] Aku bayar RM900 untuk telefon ni."


def test_adopt_keeps_what_the_labeller_wrote():
    sc = Script("I am so tired today".split(), [(3, "sighs")], [(0, 5, "sad")])
    r = {"source": sc.to_json(), "origin": "prompted", "level_db": -20.0}
    heard = "<happy>I am [laughs] so tired</happy> today [breathes]"
    # as before: its breath alone, and the script's sadness that emotion2vec+ confirms
    out, _, _ = confirm_row(r, heard, None, {"sad": 0.7}, -20.0, 0.3)
    assert out.render() == "<sad>I am so tired today [breathes]</sad>"
    # adopted: its laugh and its emotion too, the earlier scope winning where two emotions overlap
    out, _, why = confirm_row(r, heard, None, {"sad": 0.7}, -20.0, 0.3, adopt=True)
    assert out.render() == "<happy>I am [laughs] so tired</happy> today [breathes]"
    assert why[("scopes", "adopted")] == 1 and why[("sighs", "dropped")] == 1
    # a kind left to the sources is not adopted
    out, _, _ = confirm_row(r, heard, None, {"sad": 0.7}, -20.0, 0.3, adopt=True, leave=("laughs", "happy"))
    assert out.render() == "<sad>I am so tired today [breathes]</sad>"
    # a scope that never closes is not adopted
    out, _, _ = confirm_row(r, "<happy>I am so tired today", None, {}, -20.0, 0.3, adopt=True)
    assert out.render() == "I am so tired today"

