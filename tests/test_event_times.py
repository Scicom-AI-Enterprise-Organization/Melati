from roundtrip.event_times import windows

W = [(0.15, 0.40), (0.60, 0.90), (2.00, 2.30)]


def test_a_tag_between_two_words_is_the_gap_between_them():
    assert windows("satu dua [laughs] tiga", W, 3.0) == [(0.8, 2.1, "laughs")]


def test_a_tag_before_the_first_word_starts_at_the_rows_start_and_one_after_the_last_ends_at_its_end():
    assert windows("[breathes] satu dua tiga [coughs]", W, 3.0) == [(0.0, 0.25, "breathes"), (2.2, 3.0, "coughs")]


def test_a_gap_that_is_no_gap_is_widened_to_the_least_width():
    t0, t1, _ = windows("satu [sniffs] dua tiga", [(0.15, 0.62), (0.60, 0.90), (2.0, 2.3)], 3.0, pad=0.0)[0]
    assert round(t1 - t0, 3) == 0.2 and t0 < 0.61 < t1


def test_a_long_gap_is_cut_to_the_most_seconds():
    assert windows("satu [pause] dua", [(0.1, 0.4), (9.0, 9.3)], 10.0) == [(0.3, 4.3, "pause")]


def test_scopes_give_no_window_and_other_words_give_none_at_all():
    assert windows("<happy>satu dua tiga</happy>", W, 3.0) == []
    assert windows("satu dua [laughs]", W, 3.0) is None


def test_text_without_spaces_places_a_tag_by_the_letters_before_it():
    wt = [(0.1, 0.3, 1), (0.3, 0.5, 2), (1.5, 1.8, 1), (1.8, 2.0, 2)]          # four words, six letters
    assert windows("甲乙丙 [laughs] 丁戊己", wt, 2.5) == [(0.4, 1.6, "laughs")]
    assert windows("甲乙 [laughs] 丙丁戊己", wt, 2.5) is None                    # the tag falls inside a word
    assert windows("甲乙丙丁 [laughs]", wt, 2.5) is None                         # other letters
