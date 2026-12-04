#!/usr/bin/env python3
"""Is each released row's text what its clip says, and does the ASR server give each request its own answer?

vLLM's Whisper route can answer a request with the transcript of another request it was decoding at the same time.
A segment transcribed that way carries another segment's text; the aligner then forces the wrong words onto its
audio (a low align_score, squeezed words) and export cuts the clip around them. Two measurements, both with one
request at a time on each server replica, where nothing can be exchanged:

  the release   every row the columns make suspect (align_score under --align, 2 or more squeezed words, or more
                letters a second than speech holds) and a random --control of the rest, read back from the published
                shards and transcribed again. A row whose text and clip disagree is sorted by where its clip's words
                are found: in a neighbouring row's text (the transcripts were exchanged), in part of its own (the
                clip was cut short of its text), or nowhere. --stock has stock whisper-large-v3 hear the disagreeing
                rows too, as an independent ear.
  --probe N     the server alone: N clips one at a time, then the same clips at each of --levels requests at once on
                ONE replica; an answer that differs from the clip's own and matches another clip's is an exchange.

RUNS ON THE BOX, against melati-asr replicas (serve/launch.py); the rows it lists hold transcripts, so --out stays on
the box and out of results/.

    python scripts/release_text_check.py --hf $MELATI_DATA/podcast/hf --urls http://127.0.0.1:18100 ... \\
        --out $MELATI_DATA/results/dataset/release_text_check.json [--stock] [--probe 800]
"""
import argparse
import asyncio
import io
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from release_audio_check import norm, rates  # noqa: E402

META = ["id", "recording", "start", "duration", "language", "text", "asr_text", "align_score", "squeezed_words"]
DIFFER = 0.5            # character error rate over which a text and what its clip says are not one sentence
MIN_CHARS = 15          # ...judged only where either side has this many letters: a short clip's text is too little
PART = 0.34             # word edits, as a share of the shorter side, under which it is found inside the longer


def within(short, long):
    """Word edits from `short` to the stretch of `long` nearest it, as a share of `short`."""
    if not short:
        return 1.0
    prev = [0] * (len(long) + 1)
    for i, x in enumerate(short, 1):
        cur = [i]
        for j, y in enumerate(long, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return min(prev) / len(short)


def part_of(a, b):
    """True where the shorter of two transcripts is found inside the longer."""
    a, b = norm(a), norm(b)
    s, l = (a, b) if len(a) <= len(b) else (b, a)
    return len(s) >= 3 and within(s, l) <= PART


def letters(t):
    return len("".join(norm(t)))


def meta_of(job):
    """One shard's rows without audio, each with where it sits: (shard, row group)."""
    import pyarrow.parquet as pq
    k, path = job
    pf, out = pq.ParquetFile(path), []
    for g in range(pf.num_row_groups):
        for r in pf.read_row_group(g, columns=META).to_pylist():
            r["at"] = (k, g)
            out.append(r)
    return out


def clips_of(job):
    """{row id: its FLAC bytes} for the wanted rows of one shard."""
    import pyarrow.parquet as pq
    path, groups = job
    pf, out = pq.ParquetFile(path), {}
    for g, ids in groups.items():
        for r in pf.read_row_group(g, columns=["id", "audio"]).to_pylist():
            if r["id"] in ids:
                out[r["id"]] = r["audio"]["bytes"]
    return out


def read_clips(files, rows, workers):
    need = defaultdict(lambda: defaultdict(set))
    for r in rows:
        need[r["at"][0]][r["at"][1]].add(r["id"])
    jobs = [(files[k], dict(g)) for k, g in need.items()]
    flac = {}
    with ProcessPoolExecutor(workers) as pool:
        for part in pool.map(clips_of, jobs):
            flac.update(part)
    return flac


def wav16(flac):
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(io.BytesIO(flac), dtype="float32")
    assert sr == 24000, sr
    buf = io.BytesIO()
    sf.write(buf, resample_poly(x, 2, 3).astype(np.float32), 16000, format="WAV", subtype="PCM_16")
    return buf.getvalue(), len(x) / sr


async def hear(rows, flac, urls, at_once=1):
    """Each row's clip through the ASR server, as the pipeline asks (melati.client.Client.transcribe) and in the row's
    language: `at_once` requests in flight on each URL, so 1 is one at a time. -> [text]"""
    import aiohttp
    from melati.client import empty_decode
    from melati.pipeline import TOKENS_MIN, TOKENS_PER_S
    todo, out = list(range(len(rows)))[::-1], [None] * len(rows)

    async def ask(session, url, r):
        audio, dur = wav16(flac[r["id"]])
        last = None
        for _ in range(4):
            f = aiohttp.FormData()
            f.add_field("file", audio, filename="seg.wav", content_type="audio/wav")
            f.add_field("model", "melati-asr")
            f.add_field("response_format", "verbose_json")
            f.add_field("temperature", "0.0")
            f.add_field("language", r["language"])
            f.add_field("max_completion_tokens", str(int(TOKENS_MIN + TOKENS_PER_S * dur)))
            try:
                async with session.post(f"{url}/v1/audio/transcriptions", data=f) as resp:
                    body = await resp.json(content_type=None)
            except Exception as e:                                    # noqa: BLE001 - retried, then reported
                last = repr(e)[:200]
                continue
            err = body.get("error") if isinstance(body, dict) else "not a JSON object"
            if err is None:
                return (body.get("text") or "").strip()
            if empty_decode(err):
                return ""
            last = str(err)[:200]
        raise RuntimeError(f"{r['id']}: {last}")

    async def worker(session, url):
        while todo:
            i = todo.pop()
            out[i] = await ask(session, url, rows[i])

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800),
                                     connector=aiohttp.TCPConnector(limit=0)) as session:
        await asyncio.gather(*[worker(session, u) for u in urls for _ in range(at_once)])
    return out


def differs(ref, heard):
    return max(letters(ref), letters(heard)) >= MIN_CHARS and rates(ref, heard)[1] > DIFFER


def probe(a, files, meta):
    """The server alone: the same clips one at a time and many at once on one replica."""
    rnd = random.Random(1)
    rows = rnd.sample([r for r in meta if r["duration"] >= 2 and letters(r["asr_text"]) >= 25], a.probe)
    flac = read_clips(files, rows, a.workers)
    kept = json.loads(a.alone.read_text()) if a.alone and a.alone.exists() else {}
    if all(r["id"] in kept for r in rows):                       # another server setting, the same clips: heard already
        alone = [kept[r["id"]] for r in rows]
        R = {"clips": len(rows), "one_at_a_time": f"as kept in {a.alone.name}", "levels": {}}
        print(f"[probe] {len(rows)} clips, their one-at-a-time answers from {a.alone}", flush=True)
    else:
        t0 = time.time()
        alone = asyncio.run(hear(rows, flac, a.urls))            # one at a time on every replica
        again = asyncio.run(hear(rows, flac, a.urls))
        R = {"clips": len(rows), "one_at_a_time_s": round((time.time() - t0) / 2, 1),
             "one_at_a_time_twice_differ": sum(differs(x, y) for x, y in zip(alone, again)),
             "one_at_a_time_twice_identical": sum(x == y for x, y in zip(alone, again)), "levels": {}}
        print(f"[probe] {len(rows)} clips one at a time, twice: {R['one_at_a_time_twice_identical']} answers"
              f" identical, {R['one_at_a_time_twice_differ']} another sentence", flush=True)
        if a.alone:
            a.alone.parent.mkdir(parents=True, exist_ok=True)
            a.alone.write_text(json.dumps({r["id"]: t for r, t in zip(rows, alone)}, ensure_ascii=False))
    said = [set(norm(t)) for t in alone]
    for c in a.levels:
        t0 = time.time()
        got = asyncio.run(hear(rows, flac, a.urls[:1], at_once=c))
        other = [i for i in range(len(rows)) if differs(alone[i], got[i])]
        exchanged, eg = 0, []
        for i in other:
            mine = set(norm(got[i]))                             # only clips sharing half its words can be its source
            near = [j for j in range(len(rows)) if j != i and len(mine & said[j]) >= 0.5 * max(1, len(mine))]
            j = min(near, key=lambda j: rates(alone[j], got[i])[1], default=None)
            hit = j is not None and rates(alone[j], got[i])[1] <= 0.3
            exchanged += hit
            if len(eg) < 6:
                eg.append({"clip": rows[i]["id"], "its_own": alone[i][:90], "answer": got[i][:90],
                           "is_the_answer_of": rows[j]["id"] if hit else None})
        R["levels"][str(c)] = {"another_sentence": len(other), "of_them_another_clips_answer": exchanged,
                               "identical": sum(x == y for x, y in zip(alone, got)),
                               "seconds": round(time.time() - t0, 1), "examples": eg}
        print(f"[probe] {c} at once: {len(other)} of {len(rows)} answers are another sentence,"
              f" {exchanged} of them another clip's answer ({time.time() - t0:.0f} s)", flush=True)
    return R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--urls", nargs="+", required=True, help="melati-asr replicas; one request at a time on each")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--align", type=float, default=0.7, help="a row under this align_score is suspect")
    ap.add_argument("--control", type=int, default=3000, help="random rows of the rest")
    ap.add_argument("--probe", type=int, default=0, help="this many clips for the server's own test (0: skip it)")
    ap.add_argument("--levels", type=int, nargs="*", default=[2, 8, 32, 128])
    ap.add_argument("--probe-only", action="store_true", help="the server's test alone, not the release's rows")
    ap.add_argument("--alone", type=Path, help="keep the probe clips' one-at-a-time answers here, and read them back"
                    " when testing another server setting on the same clips")
    ap.add_argument("--stock", action="store_true", help="stock whisper-large-v3 on the disagreeing rows as well")
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    files = sorted((a.hf / "data").glob("train-*.parquet"))
    with ProcessPoolExecutor(a.workers) as pool:
        meta = [r for rs in pool.map(meta_of, enumerate(files)) for r in rs]
    print(f"[text] {len(meta)} rows in {len(files)} shards", flush=True)
    R = {"rows": len(meta), "shards": len(files)}
    if a.probe:
        R["server"] = probe(a, files, meta)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(R, indent=1, ensure_ascii=False))
        if a.probe_only:
            print("PROBE_DONE", flush=True)
            return

    def why(r):
        cps = len((r["text"] or "").replace(" ", "")) / max(r["duration"], 0.01)
        return ("align" if (r["align_score"] or 0) < a.align else "squeezed" if (r["squeezed_words"] or 0) >= 2
                else "fast" if cps > 25 else None)

    suspects = [r for r in meta if why(r)]
    rest = [r for r in meta if not why(r)]
    control = random.Random(0).sample(rest, min(a.control, len(rest)))
    rows = suspects + control
    flac = read_clips(files, rows, a.workers)
    t0 = time.time()
    heard = asyncio.run(hear(rows, flac, a.urls))
    print(f"[text] {len(suspects)} suspect rows and {len(control)} of the other {len(rest)} heard again, one at a time"
          f" on {len(a.urls)} replicas ({time.time() - t0:.0f} s)", flush=True)

    by_rec = defaultdict(list)
    for r in meta:
        by_rec[r["recording"]].append(r)
    for rs in by_rec.values():
        rs.sort(key=lambda r: r["start"])
    place = {r["id"]: k for rs in by_rec.values() for k, r in enumerate(rs)}

    def sort_out(r, h):
        """Where the words a disagreeing clip says are found."""
        rs, k = by_rec[r["recording"]], place[r["id"]]
        for o in rs[max(0, k - 40):k + 41]:
            if o["id"] != r["id"] and letters(o["asr_text"]) >= 8 and part_of(h, o["asr_text"]):
                return "a neighbour's text", o["id"]
        if part_of(h, r["asr_text"]):
            return "part of its own text", None
        return "nowhere near", None

    bad = []
    for r, h in zip(rows, heard):
        if differs(r["asr_text"], h):
            kind, other = sort_out(r, h)
            bad.append({"id": r["id"], "why_suspect": why(r), "align_score": r["align_score"],
                        "squeezed_words": r["squeezed_words"], "duration": r["duration"], "language": r["language"],
                        "cer": rates(r["asr_text"], h)[1], "kind": kind, "found_in": other,
                        "asr_text": r["asr_text"], "clip_says": h})
    if a.stock and bad:
        import soundfile as sf
        from release_audio_check import stock_whisper
        want = [{"x": sf.read(io.BytesIO(flac[b["id"]]), dtype="float32")[0], "language": b["language"]} for b in bad]
        for b, s in zip(bad, stock_whisper(want)):
            b["stock_says"] = s
            b["stock_sides_with"] = "the clip" if rates(b["clip_says"], s)[1] < rates(b["asr_text"], s)[1] else "the text"

    ids_bad = {b["id"] for b in bad}
    n_ctrl = sum(r["id"] in ids_bad for r in control)
    in_rest = n_ctrl / max(1, len(control)) * len(rest)
    hours = lambda rs: round(sum(r["duration"] for r in rs) / 3600, 2)                     # noqa: E731
    sus_bad = [r for r in suspects if r["id"] in ids_bad]
    R["release"] = {
        "suspect_rows": len(suspects), "suspect_hours": hours(suspects),
        "suspect_by_reason": dict(Counter(why(r) for r in suspects)),
        "suspect_rows_whose_text_is_not_their_clip": len(sus_bad), "their_hours": hours(sus_bad),
        "by_reason": dict(Counter(why(r) for r in sus_bad)),
        "by_kind": dict(Counter(b["kind"] for b in bad if b["why_suspect"])),
        "control_rows": len(control), "control_rows_whose_text_is_not_their_clip": n_ctrl,
        "control_by_kind": dict(Counter(b["kind"] for b in bad if not b["why_suspect"])),
        "estimated_in_the_rest": round(in_rest), "rest_rows": len(rest),
        "estimated_in_the_release": round(len(sus_bad) + in_rest),
        "estimated_share_of_rows_pct": round(100 * (len(sus_bad) + in_rest) / len(meta), 3)}
    al = lambda r: r["align_score"] or 0                                                   # noqa: E731
    R["release"]["by_align_score"] = {
        f"{lo}-{hi}": {"suspect_rows": sum(lo <= al(r) < hi for r in suspects),
                       "not_their_clip": sum(lo <= al(r) < hi for r in sus_bad)}
        for lo, hi in ((0, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01))}
    if a.stock and bad:
        R["release"]["stock_whisper_sides_with"] = dict(Counter(b["stock_sides_with"] for b in bad))
    R["rows_whose_text_is_not_their_clip"] = sorted(bad, key=lambda b: b["id"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(R, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in R.items() if k != "rows_whose_text_is_not_their_clip"}, indent=1,
                     ensure_ascii=False))
    for b in random.Random(0).sample(bad, min(12, len(bad))):
        print(f"  {b['id']} al {b['align_score']} sq {b['squeezed_words']} [{b['kind']}"
              f"{' ' + b['found_in'] if b['found_in'] else ''}]\n     text {b['asr_text'][:110]!r}\n     clip {b['clip_says'][:110]!r}")
    print("TEXT_CHECK_DONE", flush=True)


if __name__ == "__main__":
    main()
