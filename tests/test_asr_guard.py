"""The loop guard on Whisper (melati.pipeline.decode): Whisper's own temperature fallback, on vLLM."""
import asyncio

import numpy as np

from melati.pipeline import LOOP_GZIP, SR16, decode, gzip_ratio

LOOP = " ".join(["ta"] * 37)          # what a replay fine-tune wrote for "ta" said 8 times


class FakeASR:
    """Answers with a loop at the temperatures listed in `loops_at`, a sentence otherwise; records calls."""

    def __init__(self, loops_at):
        self.loops_at, self.calls = set(loops_at), []

    async def transcribe(self, x, language=None, temperature=0.0, max_tokens=None, seed=None):
        self.calls.append({"t": temperature, "cap": max_tokens, "seed": seed})
        return {"text": LOOP if temperature in self.loops_at else "ta ta ta ta ta ta ta ta", "language": "ms"}


def run(client, seconds=3.0):
    return asyncio.run(decode(client, np.zeros(int(seconds * SR16), np.float32)))


def test_gzip_ratio_separates_a_loop_from_real_repetition():
    assert gzip_ratio(LOOP) > LOOP_GZIP
    assert gzip_ratio("ha ha ha ha ha") < LOOP_GZIP          # laughter said five times is not a loop
    assert gzip_ratio("") == 0.0


def test_greedy_kept_when_it_does_not_loop():
    c = FakeASR(loops_at=())
    r = run(c)
    assert r["fallback_t"] == 0.0 and len(c.calls) == 1 and c.calls[0]["t"] == 0.0


def test_loop_falls_back_to_the_first_temperature_that_does_not_loop():
    c = FakeASR(loops_at=(0.0, 0.2))
    r = run(c)
    assert r["fallback_t"] == 0.4 and r["text"] != LOOP and r["gzip_ratio"] <= LOOP_GZIP
    assert [k["t"] for k in c.calls] == [0.0, 0.2, 0.4]
    assert all(k["seed"] == 0 for k in c.calls[1:])           # a fallback is reproducible


def test_every_decode_is_capped_by_the_clip_length():
    c = FakeASR(loops_at=(0.0, 0.2, 0.4, 0.6))
    r = run(c, seconds=3.0)
    assert r["gzip_ratio"] > LOOP_GZIP                         # still a loop: kept, and flagged downstream
    assert {k["cap"] for k in c.calls} == {32 + 45}            # 32 + 15 tokens/s x 3 s, on every attempt


# ---------------------------------------------------------------------------- the transcript that is not its own
import json  # noqa: E402

import soundfile as sf  # noqa: E402

from melati import pipeline as P  # noqa: E402

OWN, OTHERS = "itu yang saya maksudkan tadi", "terima kasih kerana menonton video ini"


class FakeServers:
    """An ASR server that answers `second` when asked again, and an aligner that fits OWN well and anything else
    badly; records the transcriptions asked for."""

    def __init__(self, second):
        self.second, self.asked = second, 0

    async def transcribe(self, x, language=None, temperature=0.0, max_tokens=None, seed=None):
        self.asked += 1
        return {"text": self.second, "language": "ms", "segments": []}

    async def align(self, items):
        out = []
        for _, text, _ in items:
            n = len(text.split())
            out.append({"score": 0.92 if text == OWN else 0.31,
                        "words": [{"w": w, "s": 0.2 + 0.3 * i, "e": 0.45 + 0.3 * i, "c": 0.9} for i, w in enumerate(text.split())]
                        if n else []})
        return out


def aligned(tmp_path, first, second):
    d = tmp_path / "r1"
    d.mkdir(parents=True)
    sf.write(d / "speech16k.flac", np.zeros(SR16 * 8, np.float32), SR16)
    P.write_jsonl(d / "segments.jsonl", [{"seg": "r1_0000", "start": 0.0, "end": 4.0}])
    P.write_jsonl(d / "asr.jsonl", [{"seg": "r1_0000", "text": first, "language": "ms"}])
    c = FakeServers(second)
    asyncio.run(P.align(P.Ctx(work=tmp_path, client=c, cpu=None, io=None), {"id": "r1"}))
    return c, P.read_jsonl(d / "asr.jsonl")[0], P.read_jsonl(d / "align.jsonl")


def test_a_transcript_that_fits_its_audio_is_not_asked_for_again(tmp_path):
    c, asr, al = aligned(tmp_path, OWN, OTHERS)
    assert c.asked == 0 and asr["text"] == OWN and "asr_first" not in asr and al[0]["score"] == 0.92


def test_another_segments_transcript_is_replaced_by_the_one_that_fits(tmp_path):
    c, asr, al = aligned(tmp_path, OTHERS, OWN)
    assert c.asked == 1 and asr["text"] == OWN
    assert asr["asr_first"] == {"text": OTHERS, "align_score": 0.31}
    assert al[0]["score"] == 0.92 and [w["w"] for w in al[0]["words"]] == OWN.split()


def test_a_second_transcript_that_fits_no_better_changes_nothing(tmp_path):
    c, asr, al = aligned(tmp_path, OTHERS, "apa khabar semua orang di sana")
    assert c.asked == 1 and asr["text"] == OTHERS and "asr_first" not in asr and al[0]["score"] == 0.31


def test_an_empty_answer_is_asked_for_again(tmp_path):
    c, asr, al = aligned(tmp_path, "", OWN)
    assert c.asked == 1 and asr["text"] == OWN and asr["asr_first"] == {"text": "", "align_score": None}
    assert len(al) == 1 and al[0]["seg"] == "r1_0000"
    c, asr, al = aligned(tmp_path / "again", "", "")          # nothing said, twice: no row to align
    assert c.asked == 1 and asr["text"] == "" and al == []
