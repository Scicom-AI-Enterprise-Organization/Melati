#!/usr/bin/env python3
"""Re-pack published shards from the release itself, with no work folder of the run that made them: the dataset
repo as downloaded goes in, and comes out as new shards holding

  only the recordings a selection names (scripts/release_variety.py), or every one;
  none of the rows a check heard again and found to carry text their clip does not say
      (scripts/release_text_check.py: the ASR server had answered some requests with another request's transcript);
  every filler found in a gap as one word a filler (melati.stage_export.gap_filler_words: "uh, uh" was one word of
      two tokens, "- hmm" one with the ASR model's dash), the text and tagged texts rendered again from the annotation;
  `prev` and `next` naming rows that are in the release (melati.stage_export.relink);
  every event inside the row's audio (the frame head and the AudioSet pass timed some laughs with context past the
      segment, so 887 rows of the first sample end one after the audio does; melati.stage_export now clips them).

Nothing else of a row changes, and its audio is copied byte for byte. stats.json is computed over the new shards
(scripts/build_hf_dataset.py's own `stats`), with what the processed recordings held, what was left out and how the
recordings were chosen beside it for the card (scripts/dataset_card.py). RUNS ON THE BOX.

    python scripts/repack_release.py --hf $D/hf --out $D/sample/hf --selection $D/sample/selection.json \\
        --text-check $D/out/release_text_check.json
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_hf_dataset import shard_path, stats  # noqa: E402

from melati.stage_export import SQUEEZED_S, gap_filler_words, relink  # noqa: E402
from melati.tags import Annotation, is_filler, render  # noqa: E402


def one_word_a_filler(d: dict) -> int:
    """Split, in an annotation as published, every filler written as several tokens; the emotion and delivery spans
    index words, so they move with them. -> how many were split."""
    words, first, last, n = [], [], [], 0
    for w in d["words"]:
        first.append(len(words))
        if w["filler"] and not is_filler(w["text"]):
            words += [dict(w, text=p["w"], start=p["s"], end=p["e"]) for p in gap_filler_words(w["text"], w["start"], w["end"])]
            n += 1
        else:
            words.append(w)
        last.append(len(words) - 1)
    if n:
        d["words"] = words
        for key in ("emotion", "delivery"):
            d[key] = [dict(s, first=first[s["first"]], last=last[s["last"]]) for s in d.get(key) or []]
    return n


def inside(d: dict, dur: float) -> int:
    """Clip every event of an annotation as published to the row's audio, [0, duration]. -> how many moved."""
    n, kept = 0, []
    for e in d.get("events") or []:
        s, t = max(0.0, e["start"]), min(dur, e["end"])
        if t <= s:
            n += 1
            continue
        n += (s, t) != (e["start"], e["end"])
        kept.append(dict(e, start=round(s, 3), end=round(t, 3)))
    d["events"] = kept
    return n


def fix_row(r: dict) -> tuple:
    """-> (fillers split, events clipped)"""
    d = json.loads(r["annotation"])
    n, m = one_word_a_filler(d), inside(d, r["duration"])
    if n or m:
        ann = Annotation.from_json(d)
        r.update(annotation=json.dumps(ann.to_json(), ensure_ascii=False),
                 text=render(ann, emotions=False, delivery=False, events=False), tagged_text=render(ann),
                 tagged_text_hesitates=render(ann, fillers_as="tag"), n_fillers=sum(w.filler for w in ann.words),
                 squeezed_words=int(sum(w.end - w.start < SQUEEZED_S for w in ann.words)))
    return n, m


def in_order(r):
    """A recording's segments are numbered in order: <recording>_<k>."""
    tail = r["id"].rsplit("_", 1)[-1]
    return (int(tail) if tail.isdigit() else 0, r["start"])


def pack(job):
    """One block of recordings -> one shard. Only the row groups that hold them are read from the old shards."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    b, recs, where, drop, out = job
    by_file = defaultdict(list)
    for k in recs:
        by_file[where[k]].append(k)
    of, schema, c = defaultdict(list), None, Counter()
    for f, ks in by_file.items():
        schema = schema or pq.read_schema(f)
        for r in pq.read_table(f, filters=[("recording", "in", ks)]).to_pylist():
            if r["id"] in drop:
                c["dropped"] += 1
                c["dropped_s"] += r["duration"]
            else:
                of[r["recording"]].append(r)
    rows = []
    for k in recs:
        rs = sorted(of[k], key=in_order)
        ids = {r["id"] for r in rs}
        before = [(r["prev"], r["next"]) for r in rs]
        for r in rs:
            n, m = fix_row(r)
            c["fillers_split"] += n; c["events_clipped"] += m
        relink(rs)
        for r, (p, n) in zip(rs, before):       # a neighbour that was in the release and is kept must still be named
            c["neighbours_renamed"] += (p != r["prev"]) + (n != r["next"])
            c["neighbours_lost"] += (p in ids and p != r["prev"]) + (n in ids and n != r["next"])
        rows += rs
    path = shard_path(Path(out), b)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), tmp, compression="zstd", row_group_size=100)
    tmp.replace(path)
    return b, len(rows), path.stat().st_size, dict(c)


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", type=Path, required=True, help="the release as downloaded")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--selection", type=Path, default=None, help="release_variety.py's output: the recordings to keep")
    ap.add_argument("--text-check", type=Path, default=None, help="release_text_check.py's output: the rows to leave out")
    ap.add_argument("--block", type=int, default=64, help="recordings per shard")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    old = json.loads((a.hf / "stats.json").read_text())
    sel = json.loads(a.selection.read_text()) if a.selection else None
    tc = json.loads(a.text_check.read_text()) if a.text_check else None
    wrong = (tc or {}).get("rows_whose_text_is_not_their_clip") or []
    drop = {r["id"] for r in wrong}
    files = sorted((a.hf / "data").glob("train-*.parquet"))
    where = {}
    for f in files:
        for k in set(pq.read_table(f, columns=["recording"]).column("recording").to_pylist()):
            where[k] = str(f)
    copies = set((sel or {}).get("repeated") or {})
    keep = sorted(sel["recordings"]) if sel else sorted(k for k in where if k not in copies)
    missing = [k for k in keep if k not in where]
    assert not missing, f"{len(missing)} recordings of the selection are not in {a.hf}: {missing[:3]}"
    blocks = [keep[i:i + a.block] for i in range(0, len(keep), a.block)]
    print(f"[repack] {len(keep)} of {len(where)} recordings into {len(blocks)} shards; {len(drop)} rows to leave out",
          flush=True)
    c, size = Counter(), 0
    with ProcessPoolExecutor(a.workers) as ex:
        for b, n, sz, cc in ex.map(pack, [(b, ks, where, drop, str(a.out)) for b, ks in enumerate(blocks)]):
            c.update(cc)
            size += sz
            print(f"[repack] shard {b}: {n} rows, {sz / 2 ** 30:.2f} GiB", flush=True)
    (a.out / "export_config.json").write_text((a.hf / "export_config.json").read_text())

    # what the card says: the rows' own numbers, and where they come from
    hours = lambda rs: round(sum(r["duration"] for r in rs) / 3600, 2)  # noqa: E731
    src = {k: old.get(k) for k in ("source", "source_recordings", "empty_source_files")}
    src["complete"] = False
    src["release_recordings"] = len(keep)
    src["processed"] = old.get("processed") or {
        "recordings": old["release_recordings"], "recordings_with_rows": old["recordings_with_rows"],
        "segments": old["segments"], "hours": old["hours"], "source_hours": old["release_source_hours"],
        "left_out": old.get("left_out") or {}}
    if tc:
        rel = tc["release"]
        src["processed"]["text_check"] = {
            "heard_again": rel["suspect_rows"] + rel["control_rows"], "suspect_rows": rel["suspect_rows"],
            "other_rows": rel["control_rows"], "not_their_clip": len(wrong), "hours": hours(wrong),
            "of_them_suspect": rel["suspect_rows_whose_text_is_not_their_clip"],
            "of_them_other": rel["control_rows_whose_text_is_not_their_clip"],
            "a_neighbours_text": sum(r["kind"] == "a neighbour's text" for r in wrong)}
    if sel:
        src["processed"]["repeated"] = sel.get("repeated_holds") or {"recordings": len(copies)}
        src["sample"] = {"recordings": len(keep), "min_p": sel["min_p"], "per_hour": sel["per_hour"],
                         "of": sel["of"], "by_chance": sel["by_chance"]}
    src["left_out"] = ({"text_not_clip": {"segments": c["dropped"], "hours": round(c["dropped_s"] / 3600, 2)}}
                       if drop else {})
    src["repack"] = {"fillers_split": c["fillers_split"], "neighbours_renamed": c["neighbours_renamed"],
                     "events_clipped": c["events_clipped"]}
    new = sorted((a.out / "data").glob("train-*.parquet"))
    cols = [x for x in pq.read_schema(new[0]).names if x != "audio"]
    rows = [r for f in new for r in pq.read_table(f, columns=cols).to_pylist()]
    st = dict(stats(rows, src), shards=len(new), parquet_gib=round(size / 2 ** 30, 1))
    (a.out / "stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False))
    print(f"[repack] {json.dumps({k: st[k] for k in ('segments', 'hours', 'speakers', 'shards', 'parquet_gib')})}")
    print(f"[repack] {json.dumps(dict(c))}")
    assert not c["neighbours_lost"], "a kept row lost a neighbour that is still in the release"
    print("REPACK_RELEASE_DONE")


if __name__ == "__main__":
    main()
