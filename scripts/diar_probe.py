#!/usr/bin/env python3
"""Does the diarization server give each of many requests in flight its own answer?

vLLM's Whisper route answered some requests with the transcript of another request it was decoding beside them
(scripts/release_text_check.py --probe). Who-Spoke-When is served through the same route, /v1/audio/transcriptions,
by another model class and another vLLM build, so the same is asked of it. --clips stretches of conversation, each
the first 40 to 120 seconds of one recording's released clips joined in order, are diarized as the pipeline asks
(melati.client.Client.diarize) one at a time, twice, and then at each of --levels requests at once on ONE replica,
--rounds times over in a new order. An answer that is not the clip's own and is nearer another clip's is an exchange;
the stretches differ in length, so an exchanged answer also ends at another time than its audio does. "Another
answer" alone is no fault: the model moves a boundary by 10 to 20 ms from one pass to the next, one at a time too,
and a short answer then shares under half its text with the first.
RUNS ON THE BOX, against melati-diar replicas (serve/launch.py).

    python scripts/diar_probe.py --hf $D/hf --urls http://127.0.0.1:18200 ... --out $D/out/diar_probe.json
"""
import argparse
import asyncio
import io
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from release_text_check import meta_of, read_clips  # noqa: E402

from melati.diarize import PROMPT, turns_of  # noqa: E402

SR = 16000
PAUSE_S = 0.25                 # between two joined clips
SAME = 0.5                     # shingles shared, as a share of both answers', under which two answers are not one


def stretch(rows, flac, seconds):
    """A recording's released clips, in order, joined until they hold `seconds` -> (16 kHz FLAC bytes, its length)."""
    import soundfile as sf
    from scipy.signal import resample_poly
    parts, total = [], 0.0
    for r in rows:
        x, sr = sf.read(io.BytesIO(flac[r["id"]]), dtype="float32")
        assert sr == 24000, sr
        parts += [resample_poly(x, 2, 3).astype(np.float32), np.zeros(int(PAUSE_S * SR), np.float32)]
        total += len(x) / sr + PAUSE_S
        if total >= seconds:
            break
    buf = io.BytesIO()
    sf.write(buf, np.concatenate(parts), SR, format="FLAC", subtype="PCM_16")
    return buf.getvalue(), total


def shingles(text, k=10):
    return {text[i:i + k] for i in range(max(1, len(text) - k + 1))}


def alike(a, b):
    return len(a & b) / max(1, len(a | b))


async def ask_all(clips, urls, at_once, order):
    """Every clip through the server, `at_once` requests in flight on each URL. -> [text], in the clips' order."""
    import aiohttp
    todo, out = list(order)[::-1], [None] * len(clips)

    async def ask(session, url, i):
        audio, dur = clips[i]
        budget = int(min(24.0 * dur + 128, 131072 - 14 * dur - 512))
        last = None
        for _ in range(3):
            f = aiohttp.FormData()
            f.add_field("file", audio, filename=f"clip{i}.flac", content_type="audio/flac")
            f.add_field("model", "melati-diar")
            f.add_field("prompt", PROMPT)
            f.add_field("temperature", "0")
            f.add_field("max_completion_tokens", str(budget))
            f.add_field("response_format", "json")
            try:
                async with session.post(f"{url}/v1/audio/transcriptions", data=f) as resp:
                    body = await resp.json(content_type=None)
            except Exception as e:                                    # noqa: BLE001 - retried, then reported
                last = repr(e)[:200]
                continue
            if isinstance(body, dict) and body.get("error") is None:
                return (body.get("text") or "").strip()
            last = str(body)[:200]
        raise RuntimeError(f"clip {i}: {last}")

    async def worker(session, url):
        while todo:
            i = todo.pop()
            out[i] = await ask(session, url, i)

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800),
                                     connector=aiohttp.TCPConnector(limit=0)) as session:
        await asyncio.gather(*[worker(session, u) for u in urls for _ in range(at_once)])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", type=Path, required=True, help="a release as downloaded: its clips are the audio")
    ap.add_argument("--urls", nargs="+", required=True, help="melati-diar replicas; the levels use the first alone")
    ap.add_argument("--clips", type=int, default=320)
    ap.add_argument("--levels", type=int, nargs="+", default=[16, 64, 128])
    ap.add_argument("--rounds", type=int, default=4, help="times every clip is asked at each level")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    files = sorted((a.hf / "data").glob("train-*.parquet"))
    with ProcessPoolExecutor(a.workers) as pool:
        meta = [r for part in pool.map(meta_of, list(enumerate(map(str, files)))) for r in part]
    by_rec = defaultdict(list)
    for r in meta:
        by_rec[r["recording"]].append(r)
    rnd = random.Random(1)
    recs = rnd.sample(sorted(k for k, v in by_rec.items() if sum(r["duration"] for r in v) >= 130), a.clips)
    want, rows = [], []
    for i, k in enumerate(recs):
        rs, total, take = sorted(by_rec[k], key=lambda r: r["start"]), 0.0, []
        for r in rs:
            take.append(r)
            total += r["duration"] + PAUSE_S
            if total >= 40 + 10 * (i % 9):
                break
        want.append(take)
        rows += take
    flac = read_clips([str(f) for f in files], rows, a.workers)
    clips = [stretch(take, flac, 40 + 10 * (i % 9)) for i, take in enumerate(want)]
    print(f"[diar probe] {len(clips)} stretches of {min(d for _, d in clips):.0f} to {max(d for _, d in clips):.0f} s",
          flush=True)

    every = range(len(clips))
    t0 = time.time()
    alone = asyncio.run(ask_all(clips, a.urls, 1, every))
    again = asyncio.run(ask_all(clips, a.urls, 1, every))
    sh = [shingles(t) for t in alone]
    ends = lambda t: max((e for _, e, _ in turns_of(t)), default=0.0)  # noqa: E731
    R = {"clips": len(clips), "one_at_a_time_s": round((time.time() - t0) / 2, 1),
         "one_at_a_time_twice_identical": sum(x == y for x, y in zip(alone, again)),
         "one_at_a_time_twice_another_answer": sum(alike(sh[i], shingles(again[i])) < SAME for i in every),
         "one_at_a_time_ends_past_its_audio": sum(ends(t) > clips[i][1] + 5 for i, t in enumerate(alone)),
         "levels": {}}
    print(f"[diar probe] one at a time, twice: {R['one_at_a_time_twice_identical']} of {len(clips)} answers identical,"
          f" {R['one_at_a_time_twice_another_answer']} another answer ({R['one_at_a_time_s']:.0f} s a pass)", flush=True)
    for c in a.levels:
        asked = identical = other = exchanged = past = 0
        eg, t0 = [], time.time()
        for _ in range(a.rounds):
            order = list(every)
            rnd.shuffle(order)
            got = asyncio.run(ask_all(clips, a.urls[:1], c, order))
            for i in every:
                asked += 1
                identical += got[i] == alone[i]
                mine = shingles(got[i])
                own = alike(sh[i], mine)
                past += ends(got[i]) > clips[i][1] + 5
                if own >= SAME:
                    continue
                other += 1
                j = max((j for j in every if j != i), key=lambda j: alike(sh[j], mine))
                hit = alike(sh[j], mine) >= SAME
                exchanged += hit
                if len(eg) < 6:
                    eg.append({"clip": i, "seconds": round(clips[i][1], 1), "its_own": alone[i][:120],
                               "answer": got[i][:120], "is_the_answer_of_clip": j if hit else None})
        R["levels"][str(c)] = {"asked": asked, "identical": identical, "another_answer": other,
                               "of_them_another_clips_answer": exchanged, "ends_past_its_audio": past,
                               "seconds": round(time.time() - t0, 1), "examples": eg}
        print(f"[diar probe] {c} at once: {other} of {asked} answers are another answer, {exchanged} of them another"
              f" clip's; {identical} identical; {past} end past their audio ({time.time() - t0:.0f} s)", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(R, indent=1))
    print(f"-> {a.out}\nDIAR_PROBE_DONE")


if __name__ == "__main__":
    main()
