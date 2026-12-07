from roundtrip.confirm import confirm_row


def test_a_tag_stays_where_the_recogniser_or_the_outside_labeller_wrote_its_kind():
    text, who = confirm_row("<sad>satu [coughs] dua</sad> [sighs] tiga [laughs]", {"sad", "laughs"}, {"coughs", "laughs"})
    assert text == "<sad>satu [coughs] dua</sad> tiga [laughs]"
    assert sorted(who) == [("coughs", "outside"), ("laughs", "both"), ("sad", "recogniser")]


def test_the_pipelines_rate_spans_are_dropped_and_nothing_is_added():
    text, who = confirm_row("<slow>satu dua</slow> tiga", {"slow", "laughs"}, {"coughs"})
    assert text == "satu dua tiga" and who == []
