#!/usr/bin/env python3
"""The published dataset as clips to judge by ear: a random draw of every kind of tag the release writes (each emotion
scope, whispering, each non-verbal point tag by the model that wrote it, the AudioSet sound tags, fillers) and of
whole segments for their transcript, read back from the published shards. Each clip is the row's own audio as
published, cut around what is judged, as MP3; one HTML file holds them all (scripts/release_check.template.html),
where a listener answers right, wrong or can't tell and exports the answers as JSON: precision by ear, on the
release's own speech, for the tags no labelled Malay speech scores. It holds transcripts, so it stays on the box and
with the listener, never in results/. RUNS ON THE BOX, in .venv-melati.

    python scripts/release_listen.py --hf $MELATI_DATA/podcast/hf --revision <the dataset's commit> \\
        --out $MELATI_DATA/podcast/listen [--per 12]

--labels N adds the `sounds` column itself: up to N segments of every AudioSet label it hears at 0.5 or more beside
the voice and music, each asked "do you hear this in the clip". With --per 0 the page holds only those: what a release
picked for the variety of its sounds (scripts/release_variety.py) really holds, by ear.
"""
import argparse
import base64
import io
import json
import random
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SR = 24000
TAGRE = re.compile(r"(\[[^\]]+\]|</?[a-z ]+>)")
EMO = ("happy", "angry", "sad", "fearful", "surprised")
POINT = {"breathes": "Is there a breath at the mark?", "laughs": "Is there a laugh at the mark?",
         "coughs": "Is there a cough at the mark?", "sniffs": "Is there a sniff at the mark?",
         "clears throat": "Does someone clear their throat at the mark?"}
CLASS_OF = {"laughs": "laugh", "coughs": "cough", "sniffs": "sniff", "clears throat": "throat_clear",
            "breathes": "breath"}
WROTE = {"heads-gap": "gap head", "heads-frames": "frame head", "audioset": "AudioSet taggers"}
LABELS = "sounds column"
ORDER = ["transcript"] + [f"<{e}>" for e in EMO] + ["<whisper>"] + [f"[{k}]" for k in POINT] \
    + ["[music]", "other sounds", "fillers", LABELS]
# on nearly every row or under most of them: nothing a listener needs to be asked about
VOICE_AND_MUSIC = ("Speech", "Male speech, man speaking", "Female speech, woman speaking", "Narration, monologue",
                   "Conversation", "Speech synthesizer", "Music")
COLS = ["audio", "id", "duration", "language", "annotation", "tagged_text", "mos", "audio_version", "sounds"]


def candidates(job):
    """One shard's judgeable things as (group, stratum, shard, row group, row id, index in the annotation); no audio."""
    import pyarrow.parquet as pq
    k, path = job
    pf, out = pq.ParquetFile(path), []
    for g in range(pf.num_row_groups):
        for r in pf.read_row_group(g, columns=["id", "duration", "annotation", "sounds"]).to_pylist():
            ann, at = json.loads(r["annotation"]), (k, g, r["id"])
            out += [(LABELS, x["label"], *at, i) for i, x in enumerate(r["sounds"] or [])
                    if x["p"] >= 0.5 and x["label"] not in VOICE_AND_MUSIC]
            out += [(f"<{s['label']}>", "", *at, i) for i, s in enumerate(ann["emotion"]) if s["label"] in EMO]
            out += [(f"<{s['label']}>", "", *at, i) for i, s in enumerate(ann["delivery"])]
            for i, e in enumerate(ann["events"]):
                if e["source"] == "sounds":
                    out.append(("[music]" if e["kind"] == "music" else "other sounds", "", *at, i))
                elif e["kind"] in POINT:
                    out.append((f"[{e['kind']}]", e["source"], *at, i))     # a draw from each model that writes it
            out += [("fillers", "", *at, i) for i, w in enumerate(ann["words"]) if w["filler"]]
            if 3 <= r["duration"] <= 20:
                out.append(("transcript", "", *at, 0))
    return out


def draw(found, per, labels=0):
    """`per` of each group at random (twice that of whole segments), spread evenly over the models that write it; and
    up to `labels` segments of every label of the sounds column."""
    by = defaultdict(lambda: defaultdict(list))
    for c in found:
        by[c[0]][c[1]].append(c)
    keep = []
    for label, pool in sorted(by.pop(LABELS, {}).items()):
        keep += random.Random(label).sample(sorted(pool), min(labels, len(pool)))
    for group in ORDER[:-1]:
        strata, n = sorted(by[group]), per * (2 if group == "transcript" else 1)
        for j, s in enumerate(strata):
            share = n // len(strata) + (j < n % len(strata))
            pool = sorted(by[group][s])
            keep += random.Random(f"{group}/{s}").sample(pool, min(share, len(pool)))
    return keep


def parts_of(tagged, n_words, tag=None, nth=0, first=None, last=None, scope=None):
    """The tagged text in parts [text, kind]: "m" the judged tag (the `nth` `tag`, or the scope's own tags), "in" the
    words `first`..`last`, "t" any other tag, "" the rest. None where the text's words are not the annotation's."""
    out, wi, seen, at = [], 0, Counter(), {}
    for part in TAGRE.split(tagged):
        if not part:
            continue
        if TAGRE.fullmatch(part):
            out.append([part, "m" if part == tag and seen[part] == nth else "t"])
            seen[part] += 1
            continue
        for piece in re.split(r"(\s+)", part):
            if not piece:
                continue
            if piece.isspace():
                out.append([piece, "in" if first is not None and first < wi <= last else ""])
            else:
                at[wi] = len(out)
                out.append([piece, "in" if first is not None and first <= wi <= last else ""])
                wi += 1
    if wi != n_words:
        return None
    if scope:                                    # the scope's own opening and closing tags, found from its words
        for start, step, want in ((at[first] - 1, -1, f"<{scope}>"), (at[last] + 1, 1, f"</{scope}>")):
            j = start
            while 0 <= j < len(out) and (out[j][1] == "t" or out[j][0].isspace()):
                if out[j][0] == want:
                    out[j][1] = "m"
                    break
                j += step
    return out


def mp3(x):
    return subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                           "-b:a", "64k", "-f", "mp3", "-"], input=np.asarray(x, np.float32).tobytes(), check=True,
                          capture_output=True).stdout


def item(c, r, cfg):
    """One clip's entry for the page (without its audio) and the seconds of the row to cut, or None."""
    group, stratum, _, _, rid, i = c
    ann, dur = json.loads(r["annotation"]), r["duration"]
    words, n = ann["words"], len(ann["words"])
    facts, on, off, mark, ask, tag = [], None, None, {}, "", group
    if group == LABELS:
        x = r["sounds"][i]
        a, b, tag, ask = 0.0, min(dur, 12.0), x["label"], f"Do you hear this in the clip: {x['label']}?"
        facts.append(f"p {x['p']:.2f}")
    elif group == "transcript":
        a, b, ask = 0.0, dur, "Is the text what is said, word for word?"
    elif group == "fillers":
        w = words[i]
        on, off, mark, tag = w["start"], w["end"], {"first": i, "last": i}, w["text"]
        a, b, ask = max(0.0, on - 3), min(dur, off + 3), "Is the highlighted word a hesitation the speaker makes?"
    elif group.startswith("<"):
        s = (ann["delivery"] if group == "<whisper>" else ann["emotion"])[i]
        if not 0 <= s["first"] <= s["last"] < n:
            return None
        on, off = words[s["first"]]["start"], words[s["last"]]["end"]
        a = max(0.0, on - 1)
        b = min(dur, off + 1, a + 20)
        t = (cfg["audioset_delivery"] if group == "<whisper>" else cfg["emotion_thresholds"]).get(s["label"])
        facts.append(f"p {s['conf']:.2f} ≥ {t}")
        mark = {"first": s["first"], "last": s["last"], "scope": s["label"]}
        ask = "Are the highlighted words whispered?" if group == "<whisper>" \
            else f"Does the speaker sound {s['label']} over the highlighted words?"
    else:
        e = ann["events"][i]
        order = sorted(range(len(ann["events"])), key=lambda j: ann["events"][j]["start"])     # as render places them
        nth = [j for j in order if ann["events"][j]["kind"] == e["kind"]].index(i)
        on, off, tag = e["start"], max(e["end"], e["start"] + 0.1), f"[{e['kind']}]"
        a, b = max(0.0, on - 3), min(dur, max(on + 4, min(off + 1, on + 8)))
        mark = {"tag": tag, "nth": nth}
        if e["source"] == "sounds":
            facts.append(f"frames {e['conf']:.2f}")
            ask = "Is there music at the mark?" if e["kind"] == "music" else f"Do you hear this at the mark: {e['kind']}?"
        else:
            t = {"heads-gap": cfg["nv_thresholds"]["heads"], "heads-frames": cfg["nv_frame_thresholds"],
                 "audioset": cfg["audioset_thresholds"]}[e["source"]].get(CLASS_OF[e["kind"]])
            facts += [f"p {e['conf']:.2f} ≥ {t}", WROTE[e["source"]], f"{100 * e.get('overlap', 0):.0f}% over words"]
            ask = POINT[e["kind"]]
    parts = parts_of(r["tagged_text"], n, **mark)
    if parts is None or b - a < 0.3:
        return None
    facts += [r["language"], f"MOS {r['mos']:.2f}" if r["mos"] is not None else "MOS n/a",
              "original mix" if r["audio_version"] == "mix" else "separated"]
    return {"id": f"{rid}/{group}/{i}", "row": rid, "group": group, "tag": tag, "ask": ask,
            "onset": None if on is None else round(on, 3), "end": None if off is None else round(off, 3),
            "clip": [round(a, 3), round(b, 3)], "facts": facts, "parts": parts,
            "sounds": [{"label": s["label"], "p": s["p"]} for s in (r["sounds"] or [])[:4]]}


def main():
    import pyarrow.parquet as pq
    import soundfile as sf
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", type=Path, required=True, help="the dataset repo as downloaded")
    ap.add_argument("--revision", required=True, help="the commit of the dataset the shards are")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per", type=int, default=12, help="clips of each kind of tag (twice as many whole segments)")
    ap.add_argument("--labels", type=int, default=0, help="segments of every label of the sounds column (0: none)")
    ap.add_argument("--page", default="melati-release-check.html", help="the page's file name")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((a.hf / "export_config.json").read_text())
    pub = json.loads((a.hf / "stats.json").read_text())
    files = sorted((a.hf / "data").glob("train-*.parquet"))
    with ProcessPoolExecutor(a.workers) as pool:
        found = [c for cs in pool.map(candidates, enumerate(files)) for c in cs]
    keep = draw(found, a.per, a.labels)
    need = defaultdict(dict)                                     # (shard, row group) -> {row id: [candidate]}
    for c in keep:
        need[c[2], c[3]].setdefault(c[4], []).append(c)
    items, skipped = [], 0
    for (k, g), ids in sorted(need.items()):
        for r in pq.ParquetFile(files[k]).read_row_group(g, columns=COLS).to_pylist():
            for c in ids.get(r["id"], ()):
                it = item(c, r, cfg)
                if it is None:
                    skipped += 1
                    continue
                x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
                assert sr == SR, (r["id"], sr)
                s, t = it["clip"]
                it["audio"] = "data:audio/mpeg;base64," + base64.b64encode(mp3(x[int(s * SR):int(t * SR)])).decode()
                items.append(it)
    items.sort(key=lambda it: (ORDER.index(it["group"]), it["tag"] if it["group"] == LABELS else "", it["id"]))
    total = Counter(c[0] for c in found)
    meta = {"revision": a.revision, "rows": pub["segments"], "hours": pub["hours"], "shards": len(files),
            "in_release": {g: total[g] for g in ORDER}, "shown": dict(Counter(it["group"] for it in items))}
    (a.out / "manifest.json").write_text(json.dumps(
        {"meta": meta, "items": [{k: v for k, v in it.items() if k != "audio"} for it in items]}, ensure_ascii=False))
    data = json.dumps(items, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    tpl = Path(__file__).with_name("release_check.template.html").read_text()
    page = a.out / a.page
    page.write_text(tpl.replace("__META__", json.dumps(meta)).replace("__DATA__", data))
    print(f"[listen] {len(items)} clips of {len({it['row'] for it in items})} rows ({skipped} skipped) -> {page}"
          f" ({page.stat().st_size / 1e6:.1f} MB); {meta}", flush=True)


if __name__ == "__main__":
    main()
