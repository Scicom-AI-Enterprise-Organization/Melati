#!/usr/bin/env python3
"""The tag-writing Whisper beside other end-to-end models that write a transcript with tags.

The models, each as published:

    melati       Scicom-intl/Melati-Tags-Whisper-Large-V3 (roundtrip/stt_eval.py, the language given)
    whisper      openai/whisper-large-v3, the base model: words only, for the word error rate
    sensevoice   FunAudioLLM/SenseVoiceSmall: emotion (HAPPY, SAD, ANGRY, FEARFUL, DISGUSTED, SURPRISED) and audio
                 events (Laughter, Cough, Sneeze, Breath, Cry) as tokens before the text, read here as Melati's tags
    nvasr        CharlesNi/Multilingual-NVASR: SenseVoice-Small fine-tuned on NonverbalTTS, Emilia-NV and other
                 tagged sets to write [Laughter], [Cough], [Sigh], [Breathing] and interjections in the text (gated)
    laughwhisper truongkp/asr-laughter-whisper: whisper-large-v2 fine-tuned on Switchboard and Buckeye to write
                 laughter as <laugh> (Ho et al., Interspeech 2025), run by roundtrip/stt_eval.py
    qwen3-omni   Qwen/Qwen3-Omni-30B-A3B-Instruct asked for a tagged transcript (scripts/eval_nonverbal_llm.py; its
                 per-class counts in results/nonverbal/nonverbaltts_omni.json, no transcript kept)

The test sets, which none of them trained on:

    nvtts   NonverbalTTS's test split (deepvk/NonverbalTTS, VoxCeleb clips in English): three annotators marked the
            non-verbal sounds, and `Result` holds their merged text; its `Emotion` column gives a clip's emotion
    ext     roundtrip/outside.py's set: Emilia-NV clips (Mandarin) with NVSpeech's tags and English Emilia clips
            with ElevenLabs Scribe's (both automatic labellers outside Melati)

    python -m roundtrip.compare_e2e build --parquet <nvtts test parquet> --out $MELATI_DATA/e2e/nvtts      # CPU
    python -m roundtrip.stt_eval --rt <nvtts> --stt <model> --stt-name melati --source split:nvtts --gpus 0  # .venv-rt
    python -m roundtrip.compare_e2e sensevoice --rt <nvtts> --source split:nvtts --gpus 0,1              # .venv-nvasr
    python -m roundtrip.compare_e2e nvasr --rt <nvtts> --source split:nvtts --gpus 0,1                   # .venv-nvasr
    python -m roundtrip.compare_e2e score --nvtts <nvtts> --ext <ext> --omni results/nonverbal/nonverbaltts_omni.json \
        --out results/roundtrip/compare_e2e.json                                                          # CPU

A model writes a kind in a clip when its text holds the tag anywhere (clip level: NonverbalTTS's marks and the
outside labellers' are not timed alike). The word error rate is over the text with tags and punctuation removed.
The result holds counts and rates only.
"""
import argparse
import json
import multiprocessing as mp
import os
import re
from pathlib import Path

NVTTS = {"🌬️": "breathes", "🌬": "breathes", "😂": "laughs", "🤣": "laughs", "😮‍💨": "sighs", "🤧": "sneezes",
         "😷": "coughs", "🗣️": "clears throat", "🗣": "clears throat", "😖": "groans", "😤": "groans", "👃": "sniffs"}
NV_RE = re.compile("|".join(sorted(map(re.escape, NVTTS), key=len, reverse=True)))
EMOTIONS = ("happy", "sad", "angry", "fearful", "disgusted", "surprised")
SV_EVENTS = {"Laughter": "laughs", "Cough": "coughs", "Sneeze": "sneezes", "Breath": "breathes", "Cry": "cries"}
SV_TOKEN = re.compile(r"<\|([^|]+)\|>")
NVASR_TAGS = {"Laughter": "laughs", "Cough": "coughs", "Sigh": "sighs", "Breathing": "breathes", "Crying": "cries"}
NVASR_TAG = re.compile(r"\[([A-Za-z]+(?:-[a-z]+)?)\]")
KINDS = ("laughs", "breathes", "coughs", "sighs", "sniffs", "clears throat", "sneezes", "cries", "groans") + EMOTIONS


def nvtts_text(result: str, emotion: str) -> str:
    """NonverbalTTS's merged text with Melati's tags in place of its symbols, inside its emotion's scope."""
    text = NV_RE.sub(lambda m: f" [{NVTTS[m.group(0)]}] ", result or "").replace("️", "")
    text = re.sub(r"\s+", " ", text).strip()
    return f"<{emotion}>{text}</{emotion}>" if emotion in EMOTIONS else text


def sensevoice_text(raw: str) -> str:
    """SenseVoice's tokens read as Melati's tags: events as point tags before the words, emotion as a scope."""
    toks = SV_TOKEN.findall(raw)
    words = SV_TOKEN.sub("", raw).strip()
    events = " ".join(f"[{SV_EVENTS[t]}]" for t in toks if t in SV_EVENTS)
    emo = next((t.lower() for t in toks if t.lower() in EMOTIONS), None)
    text = f"{events} {words}".strip()
    return f"<{emo}>{text}</{emo}>" if emo else text


def nvasr_text(raw: str) -> str:
    """NVASR's text with its sound tags as Melati's; its interjection tags ([Uhm], [Surprise-oh]) are dropped, as
    Melati writes interjections as words. Any SenseVoice event or emotion token it still writes is read as above."""
    text = NVASR_TAG.sub(lambda m: f" [{NVASR_TAGS[m.group(1)]}] " if m.group(1) in NVASR_TAGS else " ", raw)
    return re.sub(r"\s+", " ", sensevoice_text(text)).strip()


def laughwhisper_text(raw: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"</?laugh>", " [laughs] ", raw)).strip()


# a model's own text read as Melati's tags, before scoring (models run by stt_eval.py write their raw text)
NORMALIZE = {"laughwhisper": laughwhisper_text}


def build(a):
    import io

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    import soxr

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "pcm").mkdir(exist_ok=True)
    t = pq.read_table(a.parquet).to_pylist()
    meta, ids, offs, lens, off = [], [], [], [], 0
    with open(a.out / "pcm" / "nvtts.bin", "wb") as f:
        for r in t:
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
            x = soxr.resample(x.mean(1), sr, 16000) if sr != 16000 else x.mean(1)
            pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
            f.write(pcm.tobytes())
            ids.append(r["index"]); offs.append(off); lens.append(len(pcm)); off += len(pcm)
            meta.append({"id": r["index"], "recording": r["index"], "speaker": r["speaker_id"],
                         "duration": float(r["duration"]), "language": "en",
                         "tagged_text": nvtts_text(r["Result"], r["Emotion"]), "split": "nvtts"})
    json.dump({"ids": ids, "offsets": offs, "lengths": lens}, open(a.out / "pcm" / "nvtts.json", "w"))
    pq.write_table(pa.Table.from_pylist(meta), a.out / "meta.parquet")
    print(f"{len(meta)} clips -> {a.out}")


def sv_worker(rank, gpus, items, out, batch, which="sensevoice"):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[rank])
    import numpy as np
    from funasr import AutoModel

    if which == "nvasr":
        from huggingface_hub import snapshot_download
        model = AutoModel(model=snapshot_download("CharlesNi/Multilingual-NVASR"), device="cuda:0", disable_update=True)
        read = nvasr_text
    else:
        model = AutoModel(model="FunAudioLLM/SenseVoiceSmall", hub="hf", device="cuda:0", disable_update=True)
        read = sensevoice_text
    mine = items[rank::len(gpus)]
    by_lang = {}
    for it in mine:
        by_lang.setdefault(it["language"], []).append(it)
    with open(out.with_suffix(f".part{rank}"), "w") as f:
        for lang, group in by_lang.items():
            for i in range(0, len(group), batch):
                chunk = group[i:i + batch]
                wavs = [np.memmap(p, dtype=np.int16, mode="r")[o:o + n].astype(np.float32) / 32768
                        for p, o, n in (it["pcm"] for it in chunk)]
                res = model.generate(input=wavs, cache={}, language=lang if lang in ("zh", "en", "yue", "ja", "ko")
                                     else "auto", use_itn=True, batch_size=len(wavs))
                for it, r in zip(chunk, res):
                    f.write(json.dumps({"id": it["id"], "ref": it["ref"], "raw": r["text"],
                                        "hyp": read(r["text"])}, ensure_ascii=False) + "\n")


def sensevoice(a):
    from roundtrip.stt_eval import load_items

    items = load_items(a.rt, a.source, 0)
    out = a.rt / "eval" / a.cmd / f"{a.source.replace(':', '_')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    gpus = a.gpus.split(",")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=sv_worker, args=(k, gpus, items, out, a.batch, a.cmd)) for k in range(len(gpus))]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    with open(out, "w") as f:
        for k in range(len(gpus)):
            part = out.with_suffix(f".part{k}")
            f.write(part.read_text()); part.unlink()
    print(f"{len(items)} rows -> {out}")


def norm(text: str) -> list:
    from roundtrip.tags import words
    return re.sub(r"[^\w\s']", " ", words(text).lower()).split()


def edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def clip_scores(pairs):
    """pairs: [(reference kinds, hypothesis kinds)] -> per kind precision, recall, F1 and counts."""
    out = {}
    for k in KINDS:
        tp = sum(1 for r, h in pairs if k in r and k in h)
        fp = sum(1 for r, h in pairs if k not in r and k in h)
        fn = sum(1 for r, h in pairs if k in r and k not in h)
        if not (tp + fp + fn):
            continue
        p = tp / (tp + fp) if tp + fp else None
        r = tp / (tp + fn) if tp + fn else None
        out[k] = {"reference": tp + fn, "written": tp + fp, "both": tp, "precision": round(p, 4) if p is not None else None,
                  "recall": round(r, 4) if r is not None else None,
                  "f1": round(2 * p * r / (p + r), 4) if p and r else 0.0}
    return out


def score(a):
    import pyarrow.parquet as pq

    from roundtrip.tags import tags

    kinds_of = lambda text: {k for k, n in tags(text).items() if n and k in KINDS}  # noqa: E731
    res = {"nvtts": {}, "ext": {}}
    for name in sorted(p.name for p in (a.nvtts / "eval").iterdir() if (p / "split_nvtts.jsonl").exists()):
        rows = [json.loads(x) for x in open(a.nvtts / "eval" / name / "split_nvtts.jsonl")]
        for r in rows:
            r["hyp"] = NORMALIZE.get(name, str)(r["hyp"])
        e = sum(edits(norm(r["ref"]), norm(r["hyp"])) for r in rows)
        n = sum(len(norm(r["ref"])) for r in rows)
        res["nvtts"][name] = {"clips": len(rows), "wer": round(e / n, 4),
                              "per_kind": clip_scores([(kinds_of(r["ref"]), kinds_of(r["hyp"])) for r in rows])}
    if a.omni:
        om = json.loads(a.omni.read_text())
        cls = {"breath": "breathes", "laugh": "laughs", "cough": "coughs", "sigh": "sighs", "throat_clear": "clears throat",
               "groan": "groans", "sniff": "sniffs", "sneeze": "sneezes"}
        per = {}
        for c, v in om["per_class"].items():
            tp, fp, fn = v["tp"], v["fp"], v["fn"]
            p = tp / (tp + fp) if tp + fp else None
            r = tp / (tp + fn) if tp + fn else None
            per[cls[c]] = {"reference": tp + fn, "written": tp + fp, "both": tp, "precision": round(p, 4) if p is not None else None,
                           "recall": round(r, 4) if r is not None else None, "f1": round(2 * p * r / (p + r), 4) if p and r else 0.0}
        res["nvtts"]["qwen3-omni"] = {"clips": om["n_clips"], "wer": None, "per_kind": per, "prompt": om.get("prompt_name")}
    if a.ext:
        meta = pq.read_table(a.ext / "meta.parquet", columns=["id", "recording", "labeller", "outside"]).to_pylist()
        for name, f in (x.split("=", 1) for x in a.ext_labels or []):
            hyp = {}
            for r in map(json.loads, open(f)):
                hyp[r["id"]] = kinds_of(NORMALIZE.get(name, str)(r["hyp"]))
            clips = {}
            for r in meta:
                if r["id"] not in hyp:
                    continue
                c = clips.setdefault(r["recording"], [r["labeller"], set(json.loads(r["outside"] or "[]")), set()])
                c[2] |= hyp[r["id"]]
            res["ext"][name] = {}
            for who in sorted({c[0] for c in clips.values()}):
                cs = [c for c in clips.values() if c[0] == who]
                res["ext"][name][who] = {"clips": len(cs), "per_kind": clip_scores([(c[1], c[2]) for c in cs])}
    text = json.dumps(res, indent=1)
    a.out.write_text(text + "\n")
    print(text[:4000])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("build")
    p.add_argument("--parquet", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    for name in ("sensevoice", "nvasr"):
        p = sp.add_parser(name)
        p.add_argument("--rt", type=Path, required=True)
        p.add_argument("--source", required=True)
        p.add_argument("--gpus", required=True)
        p.add_argument("--batch", type=int, default=32)
    p = sp.add_parser("score")
    p.add_argument("--nvtts", type=Path, required=True)
    p.add_argument("--omni", type=Path, default=None)
    p.add_argument("--ext", type=Path, default=None)
    p.add_argument("--ext-labels", action="append", help="name=<ext>/eval/<name>/split_ext.jsonl; repeat")
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"build": build, "sensevoice": sensevoice, "nvasr": sensevoice, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
