#!/usr/bin/env python3
"""A second labeller for the sounds the AudioSet taggers alone cannot be trusted with: sighs, gasps, crying, shouting.

The export tags those kinds (melati.stage_export DEFAULTS `audioset_confirm`) only in a row whose work dir's
confirm.jsonl says a second labeller wrote the same kind. This writes that file, from the released tag-writing
Whisper (Scicom-intl/Melati-Tags-Whisper-Large-V3), in three steps:

    # CPU, where the work dirs are: rows the AudioSet taggers put one of the kinds in, and --random others
    python scripts/confirm_sounds.py pick --sources <run>/sources.jsonl --work <run>/work --hf <pack> --out <dir>
    # GPUs: the tag Whisper on those rows' audio
    python scripts/confirm_sounds.py label --out <dir> --gpus 0,1,2,3
    # CPU: <work>/<recording>/confirm.jsonl, and what the two labellers agreed on
    python scripts/confirm_sounds.py write --sources ... --work ... --out <dir> --stats results/.../confirm.json

The random rows say how often the Whisper writes a kind where the taggers heard none (not tagged either way).
"""
import argparse
import io
import json
import multiprocessing as mp
import os
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

KINDS = ("sighs", "gasps", "cries", "shout")
CANDIDATE = {"audioset_confirm": [], "min_language_share": 0.1}   # every tagger event of the kinds, nothing confirmed


def candidates(job):
    from melati.pipeline import export_rows
    from roundtrip.tags import tags
    work, rec = job
    if not (Path(work) / rec["id"] / "fill.jsonl").exists():
        return []
    out = []
    for row, _ in export_rows(Path(work), rec, CANDIDATE, audio=False):
        c = tags(row["tagged_text"])
        out.append({"id": row["id"], "recording": rec["id"], "language": row["language"],
                    "kinds": sorted(k for k in KINDS if c.get(k))})
    return out


def pick(a):
    import pyarrow as pa
    import pyarrow.parquet as pq
    recs = [json.loads(x) for x in open(a.sources)]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for got in ex.map(candidates, [(str(a.work), r) for r in recs], chunksize=4):
            rows += got
    cand = [r for r in rows if r["kinds"]]
    rest = [r for r in rows if not r["kinds"]]
    others = random.Random(1).sample(rest, min(a.random, len(rest)))
    want = {r["id"]: r for r in cand + others}
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "items.jsonl", "w") as f:
        for r in cand + others:
            f.write(json.dumps(r) + "\n")
    got, k = 0, 0
    for p in sorted((a.hf / "data").glob("train-*.parquet")):
        t = pq.read_table(p, columns=["id", "language", "audio"])
        keep = [i for i, x in enumerate(t.column("id").to_pylist()) if x in want]
        if keep:
            pq.write_table(t.take(pa.array(keep)), a.out / f"audio-{k:05d}.parquet")
            k += 1
            got += len(keep)
    print(f"{len(rows)} rows, {len(cand)} with a tagger's {'/'.join(KINDS)}, {len(others)} others; "
          f"{got} of {len(want)} found in the shards")
    print("PICK_DONE")


def worker(rank, gpus, files, stt, out, batch):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[rank])
    import pyarrow.parquet as pq
    import soundfile as sf
    import soxr
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    proc = WhisperProcessor.from_pretrained(stt)
    model = WhisperForConditionalGeneration.from_pretrained(stt, torch_dtype=torch.bfloat16).cuda().eval()
    model.generation_config.suppress_tokens = None
    items = []
    for p in files:
        items += pq.read_table(p).to_pylist()
    items = items[rank::len(gpus)]
    by_lang = defaultdict(list)
    for it in items:
        by_lang[it["language"]].append(it)
    with open(out / f"labels.part{rank}", "w") as f:
        for lang, its in by_lang.items():
            for k in range(0, len(its), batch):
                chunk = its[k:k + batch]
                audio = []
                for it in chunk:
                    x, sr = sf.read(io.BytesIO(it["audio"]["bytes"]), dtype="float32")
                    audio.append(soxr.resample(x, sr, 16000)[:480000])
                feats = proc.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features
                with torch.no_grad():
                    ids = model.generate(feats.cuda().to(torch.bfloat16), language=lang, task="transcribe",
                                         max_new_tokens=440, num_beams=1)
                for it, h in zip(chunk, proc.batch_decode(ids, skip_special_tokens=True)):
                    f.write(json.dumps({"id": it["id"], "hyp": h.strip()}, ensure_ascii=False) + "\n")
                f.flush()


def label(a):
    gpus = a.gpus.split(",")
    files = sorted(a.out.glob("audio-*.parquet"))
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=worker, args=(i, gpus, files, a.stt, a.out, a.batch)) for i in range(len(gpus))]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
    with open(a.out / "labels.jsonl", "w") as f:
        for i in range(len(gpus)):
            f.write((a.out / f"labels.part{i}").read_text())
    print(sum(1 for _ in open(a.out / "labels.jsonl")), "rows labelled")
    print("LABEL_DONE")


def write(a):
    from roundtrip.tags import tags
    items = {r["id"]: r for r in map(json.loads, open(a.out / "items.jsonl"))}
    said = {r["id"]: r["hyp"] for r in map(json.loads, open(a.out / "labels.jsonl"))}
    by_rec, n = defaultdict(list), Counter()
    for rid, it in items.items():
        if rid not in said:
            continue
        wrote = tags(said[rid])
        mine = sorted(k for k in KINDS if wrote.get(k))
        grp = "candidates" if it["kinds"] else "others"
        n[grp, "rows"] += 1
        for k in KINDS:
            n[grp, k, "tagger"] += k in it["kinds"]
            n[grp, k, "stt"] += k in mine
            n[grp, k, "both"] += k in it["kinds"] and k in mine
        if mine:
            by_rec[it["recording"]].append({"seg": rid, "kinds": mine})
    recs = [json.loads(x)["id"] for x in open(a.sources)]
    for rec in recs:
        p = a.work / rec / "confirm.jsonl"
        if p.exists():
            p.unlink()
        if by_rec.get(rec):
            with open(p, "w") as f:
                for r in by_rec[rec]:
                    f.write(json.dumps(r) + "\n")
    st = {"labeller": a.stt, "kinds": {}, "candidate_rows": n["candidates", "rows"], "other_rows": n["others", "rows"],
          "recordings_with_confirm": len(by_rec)}
    for k in KINDS:
        t, b = n["candidates", k, "tagger"], n["candidates", k, "both"]
        st["kinds"][k] = {"tagger_rows": t, "confirmed_rows": b, "confirmed_share": round(b / t, 4) if t else None,
                          "stt_in_other_rows": round(n["others", k, "stt"] / max(1, n["others", "rows"]), 5)}
    if a.stats:
        a.stats.parent.mkdir(parents=True, exist_ok=True)
        a.stats.write_text(json.dumps(st, indent=1) + "\n")
    print(json.dumps(st))
    print("WRITE_DONE")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pick")
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--hf", type=Path, required=True, help="a pack of the run, for the rows' audio")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--random", type=int, default=3000)
    p.add_argument("--workers", type=int, default=16)
    p = sp.add_parser("label")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stt", default="Scicom-intl/Melati-Tags-Whisper-Large-V3")
    p.add_argument("--gpus", required=True)
    p.add_argument("--batch", type=int, default=32)
    p = sp.add_parser("write")
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stt", default="Scicom-intl/Melati-Tags-Whisper-Large-V3")
    p.add_argument("--stats", type=Path, default=None)
    a = ap.parse_args()
    {"pick": pick, "label": label, "write": write}[a.cmd](a)


if __name__ == "__main__":
    main()
