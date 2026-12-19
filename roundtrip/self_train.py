#!/usr/bin/env python3
"""Self-training of the TTS on its own best takes, judged by two models and no person.

The round trip found the short sounds (gasps, coughs, crying, pauses, throat clearing) faint in the generated audio:
labels, a weighted loss and more rows did not change that. Yet the TTS does make them now and then: a generated
cough passes the export's threshold in a few percent of rows. So each train row that asks for such a sound is spoken
many times, every take is judged, and the TTS is fine-tuned on the takes where the sound is there:

    rows      the train rows of a round folder that hold one of --kinds (point tags and the emotion scopes the
              round trip finds weak), each spoken in its own speaker's voice and with no speaker named
    gen       N takes of each (row, voice) with vLLM, at the released sampling or hotter (one GPU, a shard)
    decode    roundtrip/decode.py --sr 16000
    whisper   roundtrip/stt_eval.py --source gen:<name> (the round's tag-writing Whisper)
    sounds    PretrainedSED's frame taggers, as roundtrip/sound_check.py (.venv-sed)
    select    a take passes if the Whisper writes back every kind it asks for and no other (breaths and pauses
              aside), its words are within --max-cer of the text, and for each asked kind the frame taggers can
              hear, its peak is at least the median peak of recorded rows asking for that kind
              (--judge: sound_check.py's result file). The best passing take of each (row, voice) is kept, with
              --mix random train rows of the round folder beside them, as a folder roundtrip/pack.py reads.

Neither judge is a person, and the round trip scores with the same two, so a gain must show on the test rows (never
spoken here) and should be read beside a judge that took no part in the choice. Writes aggregate counts to
<out>/select.json; no row text leaves the box.

    python -m roundtrip.self_train rows --rt $RT --out $RT/self/r1
    python -m roundtrip.self_train gen --rt $RT --rows $RT/self/r1/rows.jsonl --model <tts> --name s1_0 --shard 0/8 --n 8
    python -m roundtrip.self_train sounds --rt $RT --name s1_0                 # .venv-sed
    python -m roundtrip.self_train select --rt $RT --names s1_0,s1_1,... --stt-name self6 \\
        --judge results/roundtrip/sounds_round6.json --mix 40000 --out $RT/self/r1/data
    python -m roundtrip.self_train guided_rows --rows $RT/self/r1/rows.jsonl --n 4 --out $RT/self/g1

`guided_rows` writes each row N times a voice for roundtrip/tts_guided.py (`named.jsonl` for the row's own speaker,
`unnamed.jsonl` for --voice melati), with take ids `<row>~g<s|n>~<k>`, so `select` reads guided takes beside vLLM's.
"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from roundtrip.tags import match, tags, words

KINDS = ("gasps", "coughs", "cries", "pause", "clears throat", "sighs", "sniffs", "screams", "groans", "shout",
         "sneezes", "hums", "fearful", "surprised", "sad", "disgusted")
FREE = {"breathes", "pause"}                   # a take may hold these unasked
DELIVERY = {"fast", "slow", "loud", "soft"}    # Whisper cannot hear level; speed is checked on the audio elsewhere


def rows(a):
    import pyarrow.parquet as pq
    want = set(a.kinds.split(","))
    meta = pq.read_table(a.rt / "meta.parquet", columns=["id", "speaker", "tagged_text", "split", "language",
                                                         "duration"]).to_pylist()
    out, by = [], Counter()
    for r in meta:
        if r["split"] != "train" or not (a.min_dur <= (r["duration"] or 0) <= a.max_dur):
            continue
        asked = set(tags(r["tagged_text"])) & want
        if not asked:
            continue
        voices = ([f"melati_{r['speaker']}"] if r["speaker"] else []) + ["melati"]
        out.append({"id": r["id"], "tagged_text": r["tagged_text"], "language": r["language"], "voices": voices,
                    "speaker": r["speaker"] or ""})
        by.update(asked)
    random.Random(0).shuffle(out)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "rows.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"rows": len(out), "prompts": sum(len(r["voices"]) for r in out), "by_kind": dict(by.most_common())}
    (a.out / "rows.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats))


def gen(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    i, n = map(int, a.shard.split("/"))
    rs = [json.loads(x) for k, x in enumerate(open(a.rows)) if k % n == i][:a.limit]
    tok = AutoTokenizer.from_pretrained(a.model)
    jobs, prompts = [], []
    for r in rs:
        for v in r["voices"]:
            jobs.append((r, v))
            prompts.append({"prompt_token_ids": tok(f"<|im_start|>{v}: {r['tagged_text']}<|speech_start|>",
                                                    add_special_tokens=False).input_ids})
    end = tok.convert_tokens_to_ids("<|im_end|>")
    llm = LLM(a.model, max_model_len=4096, gpu_memory_utilization=a.mem, seed=a.seed, dtype="bfloat16",
              enable_prefix_caching=True)
    sp = SamplingParams(n=a.n, temperature=a.temperature, repetition_penalty=1.15, max_tokens=a.max_tokens,
                        stop_token_ids=[end], seed=a.seed, skip_special_tokens=False)
    outs = llm.generate(prompts, sp)
    d = a.rt / "gen" / a.name
    d.mkdir(parents=True, exist_ok=True)
    pat = re.compile(r"<\|s_(\d+)\|>")
    done = 0
    with open(d / "tokens.jsonl", "w") as f:
        for (r, v), o in zip(jobs, outs):
            for k, c in enumerate(o.outputs):
                if c.finish_reason != "stop":
                    continue
                codes = [int(x) for x in pat.findall(c.text)]
                if not codes:
                    continue
                done += 1
                f.write(json.dumps({"id": f"{r['id']}~{'s' if v != 'melati' else 'n'}~{k}", "row": r["id"],
                                    "text": r["tagged_text"], "tagged_text": r["tagged_text"], "voice": v,
                                    "language": r["language"], "codes": codes}, ensure_ascii=False) + "\n")
    print(f"{len(jobs)} prompts, {len(jobs) * a.n} takes, {done} ended by themselves")
    print("SELF_GEN_DONE")


def sounds(a):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nonverbal"))
    from audioset_eval import TAGS, Tagger, class_index

    from roundtrip.sound_check import KINDS as SK
    from roundtrip.sound_check import MODEL, scores
    names = class_index()
    idx = {k: [names[x] for x in TAGS[k] if x in names] for k in SK}
    idx = {k: v for k, v in idx.items() if v}
    made = []

    def tagger():
        if not made:
            made.append(Tagger(MODEL, batch=a.batch))
        return made[0]
    for name in a.name.split(","):
        scores(a.rt, name, tagger, idx)
    print("SELF_SOUNDS_DONE")


def select(a):
    import jiwer
    import pyarrow as pa
    import pyarrow.parquet as pq

    judge = json.loads(Path(a.judge).read_text())
    pair = next(iter(judge["pairs"].values()))
    bar = {k: v["asked"]["real_median"] for k, v in pair["kinds"].items() if v["asked"]["real_median"] is not None}
    takes = defaultdict(list)            # (row, voice) -> [(score, take)]
    st = {"takes": 0, "judged": 0, "passed": 0, "kinds": defaultdict(Counter)}
    for name in a.names.split(","):
        toks = {}
        for line in open(a.rt / "gen" / name / "tokens.jsonl"):
            r = json.loads(line)
            if r.get("finished") is False:       # tts_guided.py keeps a take that hit its token limit
                continue
            r.setdefault("row", r["id"].split("~")[0])
            toks[r["id"]] = r
        st["takes"] += len(toks)
        hyp = {r["id"]: r["hyp"] for r in map(json.loads, open(a.rt / "eval" / a.stt_name / f"gen_{name}.jsonl"))}
        peak = {r["id"]: r["peak"] for r in map(json.loads, open(a.rt / "eval" / "sounds" / f"{name}.jsonl"))}
        for tid, r in toks.items():
            if tid not in hyp or tid not in peak:
                continue
            st["judged"] += 1
            asked = set(tags(r["tagged_text"])) - DELIVERY
            got = match(tags(r["tagged_text"]), tags(hyp[tid]))
            back = all(got[k][0] >= got[k][1] for k in asked if k in got and k != "breathes")
            extra = [k for k, (_, nref, nhyp) in got.items() if nhyp and not nref and k not in FREE | DELIVERY]
            ref_w, hyp_w = words(r["tagged_text"]).lower(), words(hyp[tid]).lower()
            cer = jiwer.cer(ref_w or "-", hyp_w or "-")
            heard = {k: peak[tid].get(k, 0.0) / bar[k] for k in asked if k in bar and k in peak[tid]}
            loud = all(x >= 1.0 for x in heard.values())
            ok = back and not extra and cer <= a.max_cer and loud
            for k in asked & set(KINDS):
                c = st["kinds"][k]
                c["takes"] += 1
                c["whisper_back"] += back
                c["loud_enough"] += loud
                c["passed"] += ok
            if ok:
                st["passed"] += 1
                margin = min(heard.values()) if heard else 1.0
                takes[(r["row"], r["voice"])].append((min(margin, 3.0) - cer, tid, r))
    kept, by_kind, rows_kept = [], Counter(), set()
    for (row, voice), xs in takes.items():
        _, tid, r = max(xs, key=lambda x: x[0])
        kept.append(r)
        rows_kept.add(row)
        by_kind.update(set(tags(r["tagged_text"])) & set(KINDS))
    asked_rows = defaultdict(set)
    for name in a.names.split(","):
        for line in open(a.rt / "gen" / name / "tokens.jsonl"):
            r = json.loads(line)
            for k in set(tags(r["tagged_text"])) & set(KINDS):
                asked_rows[k].add(r.get("row") or r["id"].split("~")[0])
    out = a.out
    (out / "codes").mkdir(parents=True, exist_ok=True)
    ids = [f"self-{r['id']}" for r in kept]
    spk = [r["voice"][len("melati_"):] if r["voice"].startswith("melati_") else "" for r in kept]
    meta = {"id": ids, "speaker": spk, "tagged_text": [r["tagged_text"] for r in kept], "split": ["train"] * len(kept),
            "language": [r["language"] for r in kept]}
    pq.write_table(pa.table({"id": ids, "codes": [r["codes"] for r in kept]}), out / "codes" / "self-00000.parquet")
    mixed = 0
    if a.mix:
        src = pq.read_table(a.rt / "meta.parquet", columns=["id", "speaker", "tagged_text", "split", "language"]).to_pylist()
        pool = [r for r in src if r["split"] == "train"]
        for r in random.Random(1).sample(pool, min(a.mix, len(pool))):
            for c in meta:
                meta[c].append((r[c] or "") if c == "speaker" else r[c])
            mixed += 1
        for p in sorted((a.rt / "codes").glob("*.parquet")):
            dst = out / "codes" / p.name
            if not dst.exists():
                dst.symlink_to(p.resolve())
    pq.write_table(pa.table(meta), out / "meta.parquet")
    res = {"judge": {"whisper": a.stt_name, "sounds": judge.get("model"), "bar": "median peak of recorded rows",
                     "bars": {k: round(v, 4) for k, v in bar.items()}, "max_cer": a.max_cer},
           "takes": st["takes"], "judged": st["judged"], "passed": st["passed"],
           "kept": len(kept), "rows_kept": len(rows_kept), "mixed_rows": mixed,
           "by_kind": {k: {"rows_asked": len(asked_rows[k]), "takes": c["takes"],
                           "whisper_back": round(c["whisper_back"] / max(c["takes"], 1), 4),
                           "loud_enough": round(c["loud_enough"] / max(c["takes"], 1), 4),
                           "passed": round(c["passed"] / max(c["takes"], 1), 4),
                           "kept": by_kind[k]} for k, c in sorted(st["kinds"].items())}}
    (out / "select.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("takes", "judged", "passed", "kept", "rows_kept", "mixed_rows")}))
    for k, v in res["by_kind"].items():
        print(f"{k:14s} {json.dumps(v)}")
    print("SELF_SELECT_DONE")


def guided_rows(a):
    a.out.mkdir(parents=True, exist_ok=True)
    n = {"named": 0, "unnamed": 0}
    with open(a.out / "named.jsonl", "w") as fs, open(a.out / "unnamed.jsonl", "w") as fn:
        for line in open(a.rows):
            r = json.loads(line)
            for k in range(a.n):
                base = {"tagged_text": r["tagged_text"], "language": r["language"]}
                if r["speaker"]:
                    fs.write(json.dumps({**base, "id": f"{r['id']}~gs~{k}", "voice": r["speaker"]},
                                        ensure_ascii=False) + "\n")
                    n["named"] += 1
                fn.write(json.dumps({**base, "id": f"{r['id']}~gn~{k}", "voice": ""}, ensure_ascii=False) + "\n")
                n["unnamed"] += 1
    print(json.dumps(n))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("--rt", type=Path, required=True); r.add_argument("--out", type=Path, required=True)
    r.add_argument("--kinds", default=",".join(KINDS))
    r.add_argument("--min-dur", type=float, default=1.0); r.add_argument("--max-dur", type=float, default=20.0)
    g = sub.add_parser("gen")
    g.add_argument("--rt", type=Path, required=True); g.add_argument("--rows", type=Path, required=True)
    g.add_argument("--model", required=True); g.add_argument("--name", required=True)
    g.add_argument("--shard", default="0/1"); g.add_argument("--n", type=int, default=8)
    g.add_argument("--temperature", type=float, default=0.9); g.add_argument("--seed", type=int, default=0)
    g.add_argument("--mem", type=float, default=0.85); g.add_argument("--max-tokens", type=int, default=1200)
    g.add_argument("--limit", type=int, default=None)
    s = sub.add_parser("sounds")
    s.add_argument("--rt", type=Path, required=True); s.add_argument("--name", required=True)
    s.add_argument("--batch", type=int, default=48)
    q = sub.add_parser("guided_rows")
    q.add_argument("--rows", type=Path, required=True); q.add_argument("--n", type=int, default=4)
    q.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("select")
    c.add_argument("--rt", type=Path, required=True); c.add_argument("--names", required=True)
    c.add_argument("--stt-name", required=True); c.add_argument("--judge", required=True)
    c.add_argument("--max-cer", type=float, default=0.15); c.add_argument("--mix", type=int, default=0)
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"rows": rows, "gen": gen, "sounds": sounds, "guided_rows": guided_rows, "select": select}[a.cmd](a)


if __name__ == "__main__":
    main()
