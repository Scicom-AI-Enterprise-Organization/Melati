#!/usr/bin/env python3
"""Second labellers for the sounds the AudioSet taggers alone cannot be trusted with: sighs, gasps, crying, shouting.

The export tags those kinds (melati.stage_export DEFAULTS `audioset_confirm`) only in a row whose work dir's
confirm.jsonl says a second labeller wrote the same kind. A labeller is a tag-writing Whisper that never trained on
the row's recording: the released one (Scicom-intl/Melati-Tags-Whisper-Large-V3) on sources it never saw, or a
cross-fold Whisper trained on the other half of the recordings with the taggers' kinds in its targets.

    # CPU, where the work dirs are: rows the taggers put one of the kinds in at --floor of the export's threshold,
    # each kind's peak, and --random others (--no-audio: take no audio out of the pack)
    python scripts/confirm_sounds.py pick --sources <run>/sources.jsonl --work <run>/work --hf <pack> --out <dir>
    # CPU: training rows for a cross-fold Whisper (roundtrip.stt_train's meta.parquet), the kinds unconfirmed
    python scripts/confirm_sounds.py meta --sources ... --work ... --hf <pack> --out <rt>/meta.parquet --others 60000
    # GPUs: a Whisper on the picked rows' audio (--fold i/n/salt: only the recordings of fold i)
    python scripts/confirm_sounds.py label --out <dir> --gpus 0,1,2,3 [--stt <model> --name <name> --fold 0/2/y]
    # CPU: Cohen's kappa between the taggers at each threshold and each labeller over every row (--out repeated: pooled)
    python scripts/confirm_sounds.py sweep --out <dir> --labels a=<dir>/labels_a.jsonl ... --stats <json>
    # CPU: <work>/<recording>/confirm.jsonl from every labeller named, and what they agreed on
    python scripts/confirm_sounds.py write --sources ... --work ... --out <dir> --labels a=... --stats <json>
    # CPU: the rule scored against labellers outside Melati, clip by clip (roundtrip/outside.py's set; the peaks from
    # roundtrip/candidates.py --peaks), at each release's thresholds and over a grid
    python scripts/confirm_sounds.py outside --meta <ext>/meta.parquet --peaks <nva>/meta.parquet --peaks ... \
        --labels a=<ext>/eval/a/split_ext.jsonl --config malay=<json> --stats <json>

The random rows say how often a labeller writes a kind where the taggers heard none; the sweep weights them by how
many rows they stand for.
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
CLS = {"sighs": "sigh", "gasps": "gasp", "cries": "cry", "shout": "shout"}
GRID = (0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)


def configs(floor: float, least=None):
    """(candidates at floor x each export threshold, nothing confirmed; the export's own thresholds, nothing
    confirmed): the first finds rows and peaks, the second is the text a cross-fold Whisper trains on."""
    from melati.stage_export import DEFAULTS
    base = {"audioset_confirm": [], "min_language_share": least}
    low = dict(base, audioset_thresholds={k: (v * floor if k in CLS.values() else v)
                                          for k, v in DEFAULTS["audioset_thresholds"].items()},
               audioset_delivery={k: (v * floor if k == "shout" else v)
                                  for k, v in DEFAULTS["audioset_delivery"].items()})
    return low, base


def peaks(annotation: str) -> dict:
    """The highest AudioSet confidence of each kind in a row (point events and the shout delivery span)."""
    ann = json.loads(annotation)
    out = {}
    for e in ann.get("events", []):
        if e.get("source") == "audioset" and e["kind"] in KINDS:
            out[e["kind"]] = max(out.get(e["kind"], 0.0), e["conf"])
    for s in ann.get("delivery", []):
        if s.get("source") == "audioset" and s["label"] in KINDS:
            out[s["label"]] = max(out.get(s["label"], 0.0), s["conf"])
    return out


def rows_of(job):
    from melati.pipeline import export_rows
    from roundtrip.tags import tags
    work, rec, floor, least, want_text = job
    if not (Path(work) / rec["id"] / "fill.jsonl").exists():
        return []
    low, base = configs(floor, least)
    out = []
    for row, _ in export_rows(Path(work), rec, low, audio=False):
        pk = peaks(row["annotation"])
        out.append({"id": row["id"], "recording": rec["id"], "language": row["language"],
                    "start": row["start"], "end": row["end"], "peaks": {k: round(v, 4) for k, v in pk.items()},
                    "kinds": sorted(pk)})
    if want_text:
        text = {}
        for row, _ in export_rows(Path(work), rec, base, audio=False):
            c = tags(row["tagged_text"])
            text[row["id"]] = (row["tagged_text"], row["start"], row["end"], sorted(k for k in KINDS if c.get(k)))
        for r in out:
            t = text.get(r["id"])
            r["text"], r["train_kinds"] = (t[0], t[3]) if t and (t[1], t[2]) == (r["start"], r["end"]) else (None, None)
    return out


def all_rows(a, want_text=False):
    recs = [json.loads(x) for x in open(a.sources)]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = [(str(a.work), r, a.floor, a.min_language_share, want_text) for r in recs]
        for got in ex.map(rows_of, jobs, chunksize=4):
            rows += got
    return rows


def pack_index(hf: Path) -> dict:
    """{row id: (start, end)} of a pack's segment rows."""
    import pyarrow.parquet as pq
    out = {}
    for p in sorted((hf / "data").glob("train-*.parquet")):
        for r in pq.read_table(p, columns=["id", "start", "end"]).to_pylist():
            out[r["id"]] = (r["start"], r["end"])
    return out


def pick(a):
    import pyarrow as pa
    import pyarrow.parquet as pq
    packed = pack_index(a.hf)
    rows = [r for r in all_rows(a) if r["id"] in packed]
    cand = [r for r in rows if r["kinds"]]
    rest = [r for r in rows if not r["kinds"]]
    others = random.Random(1).sample(rest, min(a.random, len(rest)))
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "items.jsonl", "w") as f:
        for r in cand:
            f.write(json.dumps(dict(r, group="candidates")) + "\n")
        for r in others:
            f.write(json.dumps(dict(r, group="others")) + "\n")
    st = {"rows": len(rows), "candidates": len(cand), "others_total": len(rest), "others_sampled": len(others),
          "floor": a.floor, "kinds_at_floor": Counter(k for r in cand for k in r["kinds"]),
          "cut_moved": sum(packed[r["id"]] != (r["start"], r["end"]) for r in cand)}
    (a.out / "pick.json").write_text(json.dumps(st, indent=1) + "\n")
    got = 0
    if not a.no_audio:
        want = {r["id"] for r in cand + others}
        for k, p in enumerate(sorted((a.hf / "data").glob("train-*.parquet"))):
            t = pq.read_table(p, columns=["id", "language", "audio"])
            keep = [i for i, x in enumerate(t.column("id").to_pylist()) if x in want]
            if keep:
                pq.write_table(t.take(pa.array(keep)), a.out / f"audio-{k:05d}.parquet")
                got += len(keep)
    print(json.dumps(st), f"audio for {got} rows")
    print("PICK_DONE")


def meta(a):
    import pyarrow as pa
    import pyarrow.parquet as pq
    packed = pack_index(a.hf)
    rows = [r for r in all_rows(a, want_text=True)
            if r.get("text") is not None and packed.get(r["id"]) == (r["start"], r["end"])]
    tagged = [r for r in rows if r["train_kinds"]]
    rest = [r for r in rows if not r["train_kinds"]]
    keep = tagged + random.Random(2).sample(rest, min(a.others, len(rest)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist([{"id": r["id"], "recording": r["recording"], "language": r["language"],
                                          "tagged_text": r["text"], "split": "train"} for r in keep]), a.out)
    print(json.dumps({"rows": len(rows), "with_a_kind": len(tagged), "kept": len(keep),
                      "kinds": Counter(k for r in tagged for k in r["train_kinds"])}))
    print("META_DONE")


def worker(rank, gpus, files, stt, out, batch, ids, name):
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
        items += [x for x in pq.read_table(p).to_pylist() if x["id"] in ids]
    items = items[rank::len(gpus)]
    by_lang = defaultdict(list)
    for it in items:
        by_lang[it["language"]].append(it)
    with open(out / f"labels_{name}.part{rank}", "w") as f:
        for lang, its in by_lang.items():
            for k in range(0, len(its), batch):
                chunk = its[k:k + batch]
                audio = []
                for it in chunk:
                    x, sr = sf.read(io.BytesIO(it["audio"]["bytes"]), dtype="float32")
                    audio.append(soxr.resample(x, sr, 16000)[:480000])
                feats = proc.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features
                with torch.no_grad():
                    gen = model.generate(feats.cuda().to(torch.bfloat16), language=lang, task="transcribe",
                                         max_new_tokens=440, num_beams=1)
                for it, h in zip(chunk, proc.batch_decode(gen, skip_special_tokens=True)):
                    f.write(json.dumps({"id": it["id"], "hyp": h.strip()}, ensure_ascii=False) + "\n")
                f.flush()


def label(a):
    from roundtrip.tags import fold, parse_fold
    items = [json.loads(x) for x in open(a.out / "items.jsonl")]
    if a.fold:
        i, n, salt = parse_fold(a.fold)
        items = [r for r in items if fold(r["recording"], n, salt) == i]
    ids = {r["id"] for r in items}
    gpus = a.gpus.split(",")
    files = sorted(a.out.glob("audio-*.parquet"))
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=worker, args=(i, gpus, files, a.stt, a.out, a.batch, ids, a.name))
          for i in range(len(gpus))]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
    with open(a.out / f"labels_{a.name}.jsonl", "w") as f:
        for i in range(len(gpus)):
            part = a.out / f"labels_{a.name}.part{i}"
            f.write(part.read_text())
            part.unlink()
    print(sum(1 for _ in open(a.out / f"labels_{a.name}.jsonl")), "rows labelled of", len(ids))
    print("LABEL_DONE")


def written(specs) -> dict:
    """{labeller: {row id: the kinds it wrote}} from name=path pairs; a name given twice adds the second file's rows."""
    from roundtrip.tags import tags
    out = defaultdict(dict)
    for spec in specs or []:
        name, path = spec.split("=", 1)
        for r in map(json.loads, open(path)):
            c = tags(r["hyp"])
            out[name][r["id"]] = {k for k in KINDS if c.get(k)}
    return out


def kappa(a, b, c, d):
    n = a + b + c + d
    if not n:
        return None
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / n / n
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def sweep(a):
    from melati.stage_export import DEFAULTS
    items, rows, floor = [], 0, None
    for out in a.out:                                   # several picks pool, each other row standing for its own pick's
        st = json.loads((out / "pick.json").read_text())
        w_other = st["others_total"] / max(1, st["others_sampled"])
        items += [dict(r, w=1.0 if r["group"] == "candidates" else w_other)
                  for r in map(json.loads, open(out / "items.jsonl"))]
        rows, floor = rows + st["rows"], st["floor"]
    labs = written(a.labels)
    names = sorted(labs)
    sets = {n: [n] for n in names}
    if len(names) > 1:
        sets["any"] = names
    now = dict(DEFAULTS["audioset_thresholds"], **DEFAULTS["audioset_delivery"])
    res = {"rows": rows, "floor": floor, "picks": [str(o) for o in a.out], "labellers": {}}
    for sname, members in sets.items():
        seen = [r for r in items if all(r["id"] in labs[m] for m in members)]
        res["labellers"][sname] = {"rows_labelled": len(seen), "kinds": {}}
        for k in KINDS:
            thr = now[CLS[k]]
            out = []
            for t in sorted({t for t in GRID if t >= thr * floor - 1e-9} | {thr}):
                tab = Counter()
                for r in seen:
                    tab[r["peaks"].get(k, 0.0) >= t, any(k in labs[m][r["id"]] for m in members)] += r["w"]
                # the rows never labelled stand in proportion to those that were
                s = rows / max(1e-9, sum(tab.values()))
                a_, b_, c_, d_ = (tab[True, True] * s, tab[True, False] * s,
                                  tab[False, True] * s, tab[False, False] * s)
                out.append({"threshold": t, "both": round(a_), "tagger_only": round(b_), "labeller_only": round(c_),
                            "kappa": kappa(a_, b_, c_, d_)})
            best = max((o for o in out if o["kappa"] is not None), key=lambda o: o["kappa"], default=None)
            res["labellers"][sname]["kinds"][k] = {"current": thr, "best": best and best["threshold"], "grid": out}
    if a.stats:
        a.stats.parent.mkdir(parents=True, exist_ok=True)
        a.stats.write_text(json.dumps(res, indent=1) + "\n")
    for sname, v in res["labellers"].items():
        for k, kv in v["kinds"].items():
            g = {o["threshold"]: (o["both"], o["kappa"]) for o in kv["grid"]}
            print(sname, k, "now", kv["current"], g[kv["current"]], "best", kv["best"], g.get(kv["best"]))
    print("SWEEP_DONE")


def write(a):
    items = {r["id"]: r for r in map(json.loads, open(a.out / "items.jsonl"))}
    labs = written(a.labels)
    by_rec, n = defaultdict(list), Counter()
    for rid, it in items.items():
        said = [labs[m][rid] for m in labs if rid in labs[m]]
        if not said:
            continue
        mine = sorted(set().union(*said))
        grp = it["group"]
        n[grp, "rows"] += 1
        for k in KINDS:
            n[grp, k, "tagger"] += k in it["kinds"]
            n[grp, k, "stt"] += k in mine
            n[grp, k, "both"] += k in it["kinds"] and k in mine
        if mine:
            by_rec[it["recording"]].append({"seg": rid, "kinds": mine})
    for rec in [json.loads(x)["id"] for x in open(a.sources)]:
        p = a.work / rec / "confirm.jsonl"
        if p.exists():
            p.unlink()
        if by_rec.get(rec):
            with open(p, "w") as f:
                for r in by_rec[rec]:
                    f.write(json.dumps(r) + "\n")
    st = {"labellers": sorted(labs), "kinds": {}, "candidate_rows": n["candidates", "rows"],
          "other_rows": n["others", "rows"], "recordings_with_confirm": len(by_rec),
          "floor": json.loads((a.out / "pick.json").read_text())["floor"]}
    for k in KINDS:
        t, b = n["candidates", k, "tagger"], n["candidates", k, "both"]
        st["kinds"][k] = {"tagger_rows_at_floor": t, "confirmed_rows_at_floor": b,
                          "confirmed_share": round(b / t, 4) if t else None,
                          "stt_in_other_rows": round(n["others", k, "stt"] / max(1, n["others", "rows"]), 5)}
    if a.stats:
        a.stats.parent.mkdir(parents=True, exist_ok=True)
        a.stats.write_text(json.dumps(st, indent=1) + "\n")
    print(json.dumps(st))
    print("WRITE_DONE")


def outside(a):
    """Clip-level precision, recall and kappa against an outside labeller (NVSpeech, Scribe) of the taggers alone,
    each Whisper alone and the rule (both in the same row), sighs, gasps and crying (no outside labeller has shouts)."""
    import pyarrow.parquet as pq

    kinds = ("sighs", "gasps", "cries")
    pk = {}
    for p in a.peaks:
        for r in pq.read_table(p, columns=["id", "peaks"]).to_pylist():
            v = json.loads(r["peaks"] or "{}")
            pk[r["id"]] = {k: v.get(f"{k}|audioset", 0.0) for k in kinds}
    ext = [r for r in pq.read_table(a.meta, columns=["id", "recording", "labeller", "outside"]).to_pylist()
           if r["id"] in pk]
    lab = written(a.labels)
    lab["any"] = {i: set().union(*(lab[n].get(i, set()) for n in list(lab))) for i in pk}
    missing = {n: sum(1 for r in ext if r["id"] not in d) for n, d in lab.items() if n != "any"}
    clips = defaultdict(lambda: {"rows": [], "labeller": None, "outside": set()})
    for r in ext:
        c = clips[r["recording"]]
        c["rows"].append(r["id"]); c["labeller"] = r["labeller"]; c["outside"] = set(json.loads(r["outside"] or "[]"))

    def table(pred, truth):
        a_ = sum(1 for p, t in zip(pred, truth) if p and t); b = sum(1 for p, t in zip(pred, truth) if p and not t)
        c_ = sum(1 for p, t in zip(pred, truth) if not p and t); d = len(pred) - a_ - b - c_
        return {"written": a_ + b, "precision": round(a_ / (a_ + b), 4) if a_ + b else None,
                "recall": round(a_ / (a_ + c_), 4) if a_ + c_ else None, "kappa": kappa(a_, b, c_, d)}

    def score(thr, names):
        out = {}
        for who in sorted({c["labeller"] for c in clips.values()}):
            cs = [c for c in clips.values() if c["labeller"] == who]
            per = {}
            for k in kinds:
                truth = [k in c["outside"] for c in cs]
                tag = [any(pk[i][k] >= thr[k] for i in c["rows"]) for c in cs]
                per[k] = {"clips": len(cs), "outside_clips": sum(truth), "taggers": table(tag, truth)}
                for n in names:
                    stt = [any(k in lab[n].get(i, ()) for i in c["rows"]) for c in cs]
                    both = [any(pk[i][k] >= thr[k] and k in lab[n].get(i, ()) for i in c["rows"]) for c in cs]
                    per[k][n] = table(stt, truth); per[k][f"rule_{n}"] = table(both, truth)
            out[who] = per
        return out

    names = [n for n in lab if n != "any"] + ["any"]
    res = {"rows": len(ext), "clips": len(clips), "rows_unlabelled": missing, "labellers": names, "configs": {},
           "grid": {}}
    for spec in a.config or []:
        name, path = spec.split("=", 1)
        cfg = json.loads(Path(path).read_text())
        thr = {k: cfg["audioset_thresholds"][CLS[k]] for k in kinds}
        res["configs"][name] = {"thresholds": thr, "score": score(thr, names)}
    for t in GRID:
        res["grid"][str(t)] = score({k: t for k in kinds}, ["any"])
    text = json.dumps(res, indent=1)
    if a.stats:
        a.stats.write_text(text + "\n")
    print(text[:3000])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("pick", "meta"):
        p = sp.add_parser(cmd)
        p.add_argument("--sources", type=Path, required=True)
        p.add_argument("--work", type=Path, required=True)
        p.add_argument("--hf", type=Path, required=True, help="the run's pack: the rows' cuts and audio")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--floor", type=float, default=0.5, help="candidates at this share of each export threshold")
        p.add_argument("--workers", type=int, default=16)
        p.add_argument("--min-language-share", type=float, default=None, help="as the pack was built with")
    sp.choices["pick"].add_argument("--random", type=int, default=3000)
    sp.choices["pick"].add_argument("--no-audio", action="store_true")
    sp.choices["meta"].add_argument("--others", type=int, default=60000, help="rows with none of the kinds, at random")
    p = sp.add_parser("label")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stt", default="Scicom-intl/Melati-Tags-Whisper-Large-V3")
    p.add_argument("--name", default="released")
    p.add_argument("--fold", default="", help="i/n/salt: only rows of recordings in fold i (roundtrip.tags.fold)")
    p.add_argument("--gpus", required=True)
    p.add_argument("--batch", type=int, default=32)
    for cmd in ("sweep", "write"):
        p = sp.add_parser(cmd)
        if cmd == "sweep":
            p.add_argument("--out", type=Path, action="append", required=True, help="a pick's folder; repeat to pool")
        else:
            p.add_argument("--out", type=Path, required=True)
        p.add_argument("--labels", action="append", help="name=labels.jsonl ({id, hyp} a line); repeat")
        p.add_argument("--stats", type=Path, default=None)
    sp.choices["write"].add_argument("--sources", type=Path, required=True)
    sp.choices["write"].add_argument("--work", type=Path, required=True)
    p = sp.add_parser("outside")
    p.add_argument("--meta", type=Path, required=True, help="roundtrip/outside.py build's meta.parquet")
    p.add_argument("--peaks", type=Path, action="append", required=True, help="candidates.py --peaks meta; repeat")
    p.add_argument("--labels", action="append", required=True, help="name=labels.jsonl ({id, hyp} a line); repeat")
    p.add_argument("--config", action="append", help="name=export config JSON (a release's thresholds); repeat")
    p.add_argument("--stats", type=Path, default=None)
    a = ap.parse_args()
    {"pick": pick, "meta": meta, "label": label, "sweep": sweep, "write": write, "outside": outside}[a.cmd](a)


if __name__ == "__main__":
    main()
