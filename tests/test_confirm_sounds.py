import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import confirm_sounds as cs  # noqa: E402


def test_kappa_is_one_when_the_labellers_agree_and_zero_by_chance():
    assert cs.kappa(10, 0, 0, 90) == 1.0
    assert cs.kappa(25, 25, 25, 25) == 0.0
    assert cs.kappa(0, 0, 0, 0) is None


def test_peaks_reads_only_the_taggers_four_kinds():
    ann = {"events": [{"kind": "sighs", "conf": 0.04, "source": "audioset"},
                      {"kind": "sighs", "conf": 0.09, "source": "audioset"},
                      {"kind": "laughs", "conf": 0.9, "source": "audioset"},
                      {"kind": "gasps", "conf": 0.5, "source": "heads-gap"}],
           "delivery": [{"label": "shout", "conf": 0.2, "source": "audioset"},
                        {"label": "whisper", "conf": 0.8, "source": "audioset"}]}
    assert cs.peaks(json.dumps(ann)) == {"sighs": 0.09, "shout": 0.2}


def test_candidates_are_found_below_the_export_thresholds_and_nothing_is_confirmed():
    low, base = cs.configs(0.5, 0.1)
    assert low["audioset_thresholds"]["sigh"] == 0.025 and low["audioset_thresholds"]["laugh"] == 0.3
    assert low["audioset_delivery"]["shout"] == 0.075 and low["audioset_delivery"]["whisper"] == 0.3
    assert low["audioset_confirm"] == [] and base["audioset_confirm"] == []
    assert base["min_language_share"] == 0.1 and "audioset_thresholds" not in base
