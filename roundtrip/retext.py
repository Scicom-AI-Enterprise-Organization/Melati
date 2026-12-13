#!/usr/bin/env python3
"""The training text of the tag Whisper's third version: round 6's rows with the labels made since, and the YODAS2
rows. Melati's own labels only. CPU.

    python -m roundtrip.retext --rt6 $D/roundtrip6 --agreed $D/roundtrip_release/hf/agreed \\
        --malay $D/malay_c/data --yrt $D/yrt/rt --yodas-random $D/yodas_scale_c/data \\
        --yodas-mined $D/yodas_mine/run/hf_c2/data --mined-pcm $D/yv3/pcm_mined --out $D/yv3/rt

- Podcast rows: round 6's text with its laughs, breaths, coughs, throat clearing and sniffs replaced by the `agreed`
  configuration's (thresholds for the best agreement with NVSpeech and Scribe: more breaths, coughs and laughs), and
  its sighs, gasps, crying and shouting by the published release's (`confirm_sounds.py`), where the release cut the
  row the same (a confirmed tag that widened the cut is not in round 6's audio: the row keeps round 6's text).
- Film and cartoon rows: round 6's text.
- YODAS2 rows: the round trip's random-video rows with the release's four confirmed kinds, less the rows the release
  left out for a stray language; the mined videos' rows as released (audio from roundtrip/pcm.py).

A tag moves from one text to the other by its words (difflib), so it lands before the same word.
"""
import argparse
import json
import random
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from roundtrip.tags import fold

TOK = re.compile(r"\[([a-z][a-z ]*[a-z])\]|<(/?)([a-z]+)>|([^\s<>\[\]]+)")
AGREED = {"laughs", "breathes", "coughs", "clears throat", "sniffs"}
FOUR_POINTS = {"sighs", "gasps", "cries"}
FOUR_SCOPES = {"shout"}


def tokens(text: str) -> list:
    """("w", word) ("p", kind) ("o", kind) ("c", kind) in order."""
    out = []
    for m in TOK.finditer(text):
        if m.group(1):
            out.append(("p", m.group(1)))
        elif m.group(3):
            out.append(("c" if m.group(2) else "o", m.group(3)))
        else:
            out.append(("w", m.group(4)))
    return out


def render(toks) -> str:
    s = " ".join(f"[{v}]" if t == "p" else f"<{v}>" if t == "o" else f"</{v}>" if t == "c" else v for t, v in toks)
    return re.sub(r"<(\w+)> ", r"<\1>", re.sub(r" </(\w+)>", r"</\1>", s)).strip()


def norm(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower())


def word_map(src_words, dst_words):
    """For each index 0..len(src) (a place before a source word, or the end), the matching place in dst."""
    a, b = [norm(w) for w in src_words], [norm(w) for w in dst_words]
    m = {}
    for _, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        for d in range(i2 - i1):
            m[i1 + d] = j1 + min(d, j2 - j1 - 1) if j2 > j1 else j1
    m[len(a)] = len(b)
    return m


def spans(toks):
    """Scopes as (kind, first word, end word) over word indices."""
    open_, out, n = {}, [], 0
    for t, v in toks:
        if t == "w":
            n += 1
        elif t == "o":
            open_[v] = n
        elif t == "c" and v in open_:
            out.append((v, open_.pop(v), n))
    return out


def transfer(base: str, other: str, points=frozenset(), scopes=frozenset()) -> str:
    """`base` with its point tags of `points` and its scopes of `scopes` replaced by `other`'s."""
    bt = [t for t in tokens(base) if not (t[0] == "p" and t[1] in points) and not (t[0] in "oc" and t[1] in scopes)]
    ot = tokens(other)
    bw = [v for t, v in bt if t == "w"]
    ow = [v for t, v in ot if t == "w"]
    m = word_map(ow, bw)
    pts, n = [], 0
    for t, v in ot:
        if t == "w":
            n += 1
        elif t == "p" and v in points:
            pts.append((m[n], v))
    have = spans(bt)
    new_sc = []
    for k, a, b in spans(ot):
        if k in scopes:
            a2, b2 = m[a], m[b]
            # a scope that would cross one already there is left out (scopes nest, never cross)
            if a2 < b2 and all(b2 <= s or a2 >= e or (s <= a2 and b2 <= e) or (a2 <= s and e <= b2)
                               for _, s, e in have):
                new_sc.append((k, a2, b2))
    # rebuild: a point at place j goes right after word j-1 (before any scope closing there), a new scope opens
    # right before its first word and closes right after its last
    pts.sort()
    out = [("p", v) for j, v in pts if j == 0]
    n = 0
    for t, v in bt:
        if t == "w":
            out += [("o", k) for k, s0, e0 in new_sc if s0 == n]
            out.append((t, v))
            n += 1
            out += [("p", k) for j, k in pts if j == n]
            out += [("c", k) for k, s0, e0 in new_sc if e0 == n]
        else:
            out.append((t, v))
    return render(out)


def read_parquets(d: Path, cols):
    import pyarrow.parquet as pq

    for f in sorted(d.glob("*.parquet")):
        yield from pq.read_table(f, columns=cols).to_pylist()


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("rt6", "agreed", "malay", "yrt", "yodas-random", "yodas-mined", "mined-pcm", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "pcm").mkdir(exist_ok=True)
    stats = Counter()
    agreed = {r["id"]: r["agreed_text"] for r in read_parquets(a.agreed, ["id", "agreed_text"])}
    malay = {r["id"]: (r["tagged_text"], r["duration"]) for r in read_parquets(a.malay, ["id", "tagged_text", "duration"])}
    cols = ["id", "recording", "language", "tagged_text", "split", "duration", "source"]
    rows = []
    for r in pq.read_table(a.rt6 / "meta.parquet", columns=cols).to_pylist():
        text = r["tagged_text"]
        if r["source"] == 0:                                   # the podcasts
            if r["id"] in agreed:
                text = transfer(text, agreed[r["id"]], AGREED)
                stats["podcast_agreed"] += 1
            m = malay.get(r["id"])
            if m and abs(m[1] - r["duration"]) < 0.02:
                text = transfer(text, m[0], FOUR_POINTS, FOUR_SCOPES)
                stats["podcast_four"] += 1
            else:
                stats["podcast_cut_changed"] += 1
            kind = "podcast"
        else:
            kind = "film"
        stats[f"{kind}_changed"] += text != r["tagged_text"]
        rows.append({"id": r["id"], "recording": r["recording"], "language": r["language"], "tagged_text": text,
                     "split": r["split"], "duration": r["duration"], "set": kind})
    for p in (a.rt6 / "pcm").glob("*"):
        (a.out / "pcm" / f"rt6-{p.name}").symlink_to(p.resolve())
    rand = {r["id"]: (r["tagged_text"], r["duration"])
            for r in read_parquets(a.yodas_random, ["id", "tagged_text", "duration"])}
    for r in pq.read_table(a.yrt / "meta.parquet", columns=cols[:-1]).to_pylist():
        m = rand.get(r["id"])
        if not m:
            stats["yodas_random_left_out"] += 1
            continue
        text = transfer(r["tagged_text"], m[0], FOUR_POINTS, FOUR_SCOPES) if abs(m[1] - r["duration"]) < 0.02 \
            else r["tagged_text"]
        stats["yodas_random_changed"] += text != r["tagged_text"]
        rows.append({"id": r["id"], "recording": r["recording"], "language": r["language"], "tagged_text": text,
                     "split": r["split"], "duration": r["duration"], "set": "yodas_random"})
    for p in (a.yrt / "pcm").glob("*"):
        (a.out / "pcm" / f"yrt-{p.name}").symlink_to(p.resolve())
    for r in read_parquets(a.yodas_mined, ["id", "recording", "language", "tagged_text", "duration"]):
        rows.append(r | {"split": "test" if fold(r["recording"], 20) == 0 else "train", "set": "yodas_mined"})
        stats["yodas_mined"] += 1
    for p in a.mined_pcm.glob("*"):
        (a.out / "pcm" / f"ym-{p.name}").symlink_to(p.resolve())
    pq.write_table(pa.Table.from_pylist(rows), a.out / "meta.parquet")
    kinds = Counter()
    for r in rows:
        if r["split"] == "train":
            for t, v in tokens(r["tagged_text"]):
                if t in "po":
                    kinds[(r["set"], v)] += 1
    rep = {"rows": len(rows), "by_set": Counter(f"{r['set']}:{r['split']}" for r in rows), "steps": stats,
           "train_tags": {f"{s}|{k}": n for (s, k), n in sorted(kinds.items())}}
    (a.out / "retext.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep)[:3000])


if __name__ == "__main__":
    random.seed(0)
    main()
