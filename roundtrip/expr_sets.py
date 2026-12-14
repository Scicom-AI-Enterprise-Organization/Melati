#!/usr/bin/env python3
"""Expressive tagged speech from other sources, written in Melati's tags, to train and test the tag Whisper.

Every source names its sounds, emotions and delivery in its own words: `[laughing]`, `[scared]`, "A low, breathy,
exasperated sigh", `Exasperated Sigh`. Each is read as one of Melati's kinds (roundtrip.tags.KINDS) by the word lists
below, or dropped: a source tag Melati has no kind for (`[sarcastic]`, `[warm]`, an accent) is never written.

A source tag is either what a TTS was asked to perform (`prompted`) or what another model heard in the audio
(`annotated`). A TTS often skips what it was asked for, so a prompted sound or delivery, and any emotion, stays only
where a labeller that never saw the prompt hears it (confirm): the released tag Whisper (`rel`), NVASR for the four
sounds it knows, emotion2vec+ for emotions (its top label), and the clip's level for whisper and shout. A confirmed
sound goes where the labeller placed it. The released Whisper's breaths and pauses are added (no source scripts them;
without them a model trained on these clips would learn to drop its own); with --adopt every tag the labeller
wrote is added, sound, delivery and emotion alike, since a laugh it hears that no script asked for teaches the same
thing when left out; --leave names the kinds that stay the sources' alone (the ones the labeller writes too freely). A kept clip's words are the released
Whisper's (numbers, names and e-mail addresses written as the release writes them, where a script spells them out),
and a clip whose letters, numbers left out, are more than --max-cer from the script's is left out: the script is not
what was said.

The sets (raw = a local copy of the Hub repo):

    manglish   a set that is not public, in two configurations (general and call centre): ElevenLabs v3,
               Malay and English in two Malaysian voices, one direction tag a line (prompted)
    eleven     laion/elevenlabs-v4-five-language-voice-acting: ElevenLabs v4 voice acting in de, en, es, fr, nl; bursts
               kept where LAION's detector and its captioner name the same kind (annotated), a cue a sentence, the set's split
    gemini     laion/gemini-2.5-pro-tts-voice-profiles: Gemini 2.5 Pro TTS monologues in de, en, es, fr, each written
               with two bracketed burst cues and two target emotions (prompted), and the same text without the cues;
               a tenth of the voices held out
    vbasr      TTS-AGI/vocal-burst-annotation-asr-tuning-dataset: real Emilia speech (en, de, fr, ja, zh) with real
               vocal bursts cut in between, a minute a sample, some under telephone, noise or music; a burst is
               written where its category names a kind (true by construction: annotated); cut at segment edges
    gbursts    laion/gemini_pro_25_tts_voice_acting_vocal_burst_tags (no card, no licence): Gemini 2.5 Pro TTS
               monologues with two asked bursts, each with another model's word times and burst marks; a burst is
               annotated where that model marks the kind the script asked for; voices split as for `gemini`
    vabursts   laion/voice-acting-burst-audio: one-voice scenes asking for one burst class between calm lines; the
               burst is annotated where Gemini 3.8 Flash, which labelled every clip, heard the same kind, else prompted

    python -m roundtrip.expr_sets build --set manglish --raw <raw> --out <X>/rt/manglish            # CPU
    python -m roundtrip.stt_eval --rt <rt> --stt Scicom-intl/Melati-Tags-Whisper-Large-V3 --stt-name rel \\
        --source split:train --source split:test --gpus 0,1                                         # .venv-rt
    python -m roundtrip.compare_e2e nvasr --rt <rt> --source split:train --gpus 0,1                   # .venv-nvasr
    python -m roundtrip.expr_sets emotion --rt <rt> --gpus 0,1                                       # .venv-nvasr
    python -m roundtrip.expr_sets confirm --rt <rt>                                                  # CPU
    python -m roundtrip.expr_sets join --out <X>/rt/all --set <rt> ... --melati <roundtrip6> --melati-rows 100000

`build` writes <rt>/meta.parquet (tagged_text holds the source's tags until `confirm`, which keeps the source text as
`script`) and pcm/<set>.bin (16 kHz int16, clips over 30 s cut at a word gap). `join` makes one folder for
roundtrip/stt_train.py with links to every set's audio and a sample of Melati's own train rows.
"""
import argparse
import json
import multiprocessing as mp
import os
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from roundtrip.tags import EMOTIONS, fold

MAX_S = 30.0
# a source word -> Melati's kind; the first pattern that matches wins, so the specific comes first
SOUND = [
    (r"clear\w*\s+(?:\w+\s+)?throat|throat[- ]clear", "clears throat"),
    (r"sneez", "sneezes"),
    (r"cough", "coughs"),
    (r"laugh|chuckl|giggl|cackl|snicker|chortl|guffaw|titter", "laughs"),
    (r"sigh", "sighs"),
    (r"gasp|sharp inhal", "gasps"),
    (r"sniff|snif", "sniffs"),
    (r"\bcr(?:y|ies|ying)\b|\bsob|weep|whimper|wail", "cries"),
    (r"scream|shriek", "screams"),
    (r"groan|moan", "groans"),
    (r"\bhum(?:s|ming|med)?\b", "hums"),
    (r"breath|inhal|exhal|\bpant", "breathes"),
]
EMOTION = [
    (r"disgust|revuls|repuls", "disgusted"),
    (r"surpris|astonish|amaze|shock|startl", "surprised"),
    (r"scared|fear|afraid|terrif|frighten|panic|horrif", "fearful"),
    (r"angry|anger|furious|fury|rage|frustrat|annoy|irritab|irritat|short-temper|indignat", "angry"),
    (r"\bsad|sorrow|disappoint|grief|griev|melanchol|despair|heartbr|mourn", "sad"),
    (r"happy|happiness|joy|cheerful|excite|delight|amuse|elat|glee|playful", "happy"),
    (r"miser|unhapp|gloom|lonel", "sad"),
]
DELIVERY = [(r"whisper", "whisper"), (r"shout|yell", "shout")]
LANG = {"malay": "ms", "english": "en"}


def kind_of(text: str, table) -> str | None:
    t = text.lower()
    for pat, kind in table:
        if re.search(pat, t):
            return kind
    return None


class Script:
    """Words, point tags before a word index (len(words) = at the end) and scopes over word ranges [i0, i1)."""

    def __init__(self, words, points=(), scopes=()):
        self.words, self.points, self.scopes = list(words), list(points), list(scopes)

    def render(self) -> str:
        """Melati's text: emotion scopes outermost and never nested in each other, delivery inside them."""
        emo = sorted((s for s in self.scopes if s[2] in EMOTIONS and s[0] < s[1]), key=lambda s: s[0])
        keep, end = [], -1
        for s in emo:                                       # emotion scopes never overlap
            if s[0] >= end:
                keep.append(s); end = s[1]
        inner = [s for s in self.scopes if s[2] not in EMOTIONS and s[0] < s[1]
                 and all(s[0] >= e[1] or s[1] <= e[0] or (e[0] <= s[0] and s[1] <= e[1]) for e in keep)]
        scopes = keep + inner
        out = []
        for i in range(len(self.words) + 1):
            out += [f"[{k}]" for j, k in self.points if j == i]
            out += [f"</{s[2]}>" for s in sorted((s for s in scopes if s[1] == i), key=lambda s: s[2] in EMOTIONS)]
            out += [f"<{s[2]}>" for s in sorted((s for s in scopes if s[0] == i), key=lambda s: s[2] not in EMOTIONS)]
            if i < len(self.words):
                out.append(self.words[i])
        text = " ".join(out)
        return re.sub(r"<(\w+)> ", r"<\1>", re.sub(r" </(\w+)>", r"</\1>", text)).strip()

    def to_json(self):
        return json.dumps({"words": self.words, "points": self.points, "scopes": self.scopes}, ensure_ascii=False)

    @classmethod
    def from_json(cls, s):
        d = json.loads(s)
        return cls(d["words"], [tuple(p) for p in d["points"]], [tuple(x) for x in d["scopes"]])


def timed_script(words, events, cues, start=0.0, end=None):
    """Words [(w, t0, t1)], point events [(t, kind)], scopes [(t0, t1, kind)] inside [start, end) -> a Script."""
    end = end if end is not None else float("inf")
    ws = [w for w in words if w[1] >= start and w[1] < end]
    mids = [(w[1] + w[2]) / 2 for w in ws]
    idx = lambda t: sum(1 for m in mids if m < t)  # noqa: E731
    pts = [(idx(t), k) for t, k in events if start <= t < end]
    scs = [(idx(a), idx(b), k) for a, b, k in cues if b > start and a < end]
    return Script([w[0] for w in ws], pts, scs)


def cut_points(words, total, limit=MAX_S):
    """Window starts and ends over a timed clip, each under `limit`, cut in the widest gap before it."""
    out, start = [], 0.0
    while total - start > limit:
        gaps = [(words[k + 1][1] - words[k][2], (words[k][2] + words[k + 1][1]) / 2)
                for k in range(len(words) - 1) if start + 5 < words[k][2] and words[k + 1][1] < start + limit - 0.2]
        if not gaps:
            break
        cut = max(gaps)[1]
        out.append((start, cut)); start = cut
    out.append((start, min(total, start + limit)))
    return out


# ---------------------------------------------------------------- readers: (id, recording, language, split, origin,
#                                                                              Script, float32 16 kHz audio)
def decode(data: bytes):
    import io

    import numpy as np
    import soundfile as sf
    import soxr
    try:
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception:
        import subprocess
        pcm = subprocess.run(["ffmpeg", "-v", "quiet", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", "16000",
                              "pipe:1"], input=data, capture_output=True, check=True).stdout
        return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
    x = x.mean(1)
    return soxr.resample(x, sr, 16000) if sr != 16000 else x


def read_manglish(raw: Path):
    import pyarrow.parquet as pq

    for cfg, sub in (("default", "data"), ("call_centre", "call_centre")):
        k = 0
        for f in sorted((raw / sub).glob("*.parquet")):
            for r in pq.read_table(f).to_pylist():
                k += 1
                rid = f"mg_{cfg}_{k:05d}"
                text = r["expressive_transcription"] or ""
                tags = re.findall(r"\[([^\]]+)\]", text)
                words = re.sub(r"\[[^\]]+\]", " ", text).split()
                if not words:
                    continue
                pts, scs = [], []
                for t in tags:
                    if "accent" in t.lower() or "manglish" in t.lower():
                        continue
                    if (d := kind_of(t, DELIVERY)):
                        scs.append((0, len(words), d))
                    elif (s := kind_of(t, SOUND)):
                        pts.append((0, s))
                    elif (e := kind_of(t, EMOTION)):
                        scs.append((0, len(words), e))
                yield (rid, r["speaker_name"], LANG.get(r["language"], r["language"]),
                       "test" if fold(rid, 20) == 0 else "train", "prompted", Script(words, pts, scs),
                       decode(r["audio"]["bytes"]))


def read_eleven(raw: Path):
    import gzip
    import tarfile

    for split in ("train", "test"):
        for tar in sorted((raw / "data" / split).glob("*.tar")):
            with tarfile.open(tar) as t:
                members = {m.name: m for m in t.getmembers()}
                for name in sorted(n for n in members if n.endswith(".annotation.json.gz")):
                    key = name[: -len(".annotation.json.gz")]
                    a = json.loads(gzip.decompress(t.extractfile(members[name]).read()))
                    x = decode(t.extractfile(members[key + ".mp3"]).read())
                    words = [(w["w"], w["start"], w["end"]) for w in a.get("words", [])]
                    events = []
                    for b in a.get("burst_events", []):
                        top = (b.get("top3_classes") or [{}])[0].get("label", "")
                        # the detector's class and the captioner's prose are two models: kept where they agree
                        k = kind_of(top, SOUND)
                        if k and k == kind_of(b.get("caption", ""), SOUND):
                            events.append(((b["start_s"] + b["end_s"]) / 2, k))
                    cues = []
                    for s in a.get("segments", []):
                        cue = s.get("cue") or ""
                        if (d := kind_of(cue, DELIVERY)):
                            cues.append((s["start_s"], s["end_s"], d))
                        for e in s.get("selected_emotions") or []:
                            if e.get("direction") == "above" and (k := kind_of(e.get("emotion", ""), EMOTION)):
                                cues.append((s["start_s"], s["end_s"], k)); break
                    total = len(x) / 16000
                    for j, (a0, a1) in enumerate(cut_points(words, total)):
                        sc = timed_script(words, events, cues, a0, a1)
                        if sc.words:
                            yield (f"el_{key}_{j}", a["audio"]["source_metadata"].get("voice", key.split("-")[-1]),
                                   a["audio"]["language"], split, "annotated", sc, x[int(a0 * 16000):int(a1 * 16000)])


def read_gemini(raw: Path):
    import tarfile

    for tar in sorted(raw.glob("*.tar")):
        voice = tar.stem
        split = "test" if fold(voice, 10) == 0 else "train"
        with tarfile.open(tar) as t:
            members = {m.name: m for m in t.getmembers()}
            for name in sorted(n for n in members if n.endswith(".json")):
                wav = name[:-5] + ".wav"
                if wav not in members:
                    continue
                j = json.load(t.extractfile(members[name]))
                with_b = j.get("variant") == "with_bursts"
                text = (j.get("text_with_bursts") if with_b else j.get("text_without_bursts")) or ""
                text = text.replace("*", "")
                cue = {}
                for k in ("primary", "secondary"):
                    desc = (j.get(f"vocal_burst_{k}_desc") or "").strip().rstrip(".").lower()
                    cue[desc] = kind_of(j.get(f"vocal_burst_{k}") or "", SOUND) or kind_of(desc, SOUND)
                words, pts = [], []
                for piece in re.split(r"(\[[^\]]+\])", text):
                    if piece.startswith("["):
                        k = cue.get(piece[1:-1].strip().rstrip(".").lower()) or kind_of(piece, SOUND)
                        if k and with_b:
                            pts.append((len(words), k))
                    else:
                        words += piece.split()
                if not words:
                    continue
                scs = [(0, len(words), e) for e in {kind_of(j.get(f"emotion_{i}") or "", EMOTION) for i in (1, 2)} if e]
                rid = "gm_" + re.sub(r"[^\w-]", "_", f"{voice}_{Path(name).stem}")
                yield (rid, voice, j.get("language", "en"), split, "prompted", Script(words, pts, scs),
                       decode(t.extractfile(members[wav]).read()))


def read_vabursts(raw: Path):
    import tarfile

    for tar in sorted(raw.glob("shard-*.tar")):
        with tarfile.open(tar) as t:
            members = {m.name: m for m in t.getmembers()}
            for name in sorted(n for n in members if n.endswith(".json") and not n.endswith(".gemini.json")):
                key = name[:-5]
                if key + ".mp3" not in members or key + ".gemini.json" not in members:
                    continue
                j = json.load(t.extractfile(members[name]))
                g = json.load(t.extractfile(members[key + ".gemini.json"]))
                kind = kind_of(j.get("cls", "").replace("_", " "), SOUND)
                phon = (j.get("spec") or {}).get("phon", "").strip().lower()
                heard = {kind_of(" ".join(e.get("labels", [])) + " " + e.get("description", ""), SOUND)
                         for e in g.get("events", [])}
                words, pts = [], []
                for q in re.findall(r'"([^"]+)"', j.get("prompt", "")):
                    if phon and q.strip().lower().startswith(phon[:8]):
                        if kind:
                            pts.append((len(words), kind))
                    else:
                        words += q.split()
                if not words:
                    continue
                rid = f"vb_{key}"
                yield (rid, j.get("cls", "x"), "en", "test" if fold(rid, 20) == 0 else "train",
                       "annotated" if kind and kind in heard else "prompted", Script(words, pts, []),
                       decode(t.extractfile(members[key + ".mp3"]).read()))


def read_vbasr(raw: Path):
    import tarfile

    for tar in sorted((raw / "data").glob("shard_*.tar")):
        with tarfile.open(tar) as t:
            members = {m.name: m for m in t.getmembers()}
            for name in sorted(n for n in members if n.endswith(".json")):
                key = name[:-5]
                if key + ".mp3" not in members:
                    continue
                j = json.load(t.extractfile(members[name]))
                segs = sorted(j.get("segments", []), key=lambda g: g["start"])
                x = None
                win, k = [], 0

                def flush(win):
                    sp = [g for g in win if g["type"] == "speech"]
                    if not sp:
                        return None
                    words, pts = [], []
                    for g in win:
                        if g["type"] == "speech":
                            words += g["text"].split()
                        else:
                            kind = kind_of(g.get("category", "").replace("_", " "), SOUND) \
                                or kind_of(g.get("prompt", ""), SOUND)
                            if kind and g.get("gemini_match_score", 0) >= 1:
                                pts.append((len(words), kind))
                    return Script(words, pts, []), sp[0].get("language", "en"), win[0]["start"], win[-1]["end"]

                out = []
                for g in segs + [None]:
                    if g is not None and (not win or g["end"] - win[0]["start"] <= MAX_S):
                        win.append(g)
                        continue
                    if win:
                        out.append(flush(win))
                    win = [g] if g is not None and g["end"] - g["start"] <= MAX_S else []
                for w in out:
                    if w is None:
                        continue
                    if x is None:
                        x = decode(t.extractfile(members[key + ".mp3"]).read())
                    sc, lang, a0, a1 = w
                    rid = f"va_{tar.stem}_{key}_{k}"
                    k += 1
                    yield (rid, f"{tar.stem}_{key}", lang, "test" if fold(f"{tar.stem}_{key}", 20) == 0 else "train",
                           "annotated", sc, x[int(a0 * 16000):int(a1 * 16000)])


def read_gbursts(raw: Path):
    import tarfile

    for tar in sorted(raw.glob("*.tar")):
        with tarfile.open(tar) as t:
            members = {m.name: m for m in t.getmembers()}
            for name in sorted(n for n in members if n.endswith(".timestamps.json")):
                key = name[: -len(".timestamps.json")]
                if key + ".wav" not in members or key + ".json" not in members:
                    continue
                j = json.load(t.extractfile(members[key + ".json"]))
                ann = json.load(t.extractfile(members[name]))
                with_b = "no-bursts" not in key
                asked = {kind_of(j.get(f"vocal_burst_{k}") or "", SOUND) for k in ("primary", "secondary")} - {None}
                items = sorted(ann.get("items", []), key=lambda i: i.get("start_time", 0))
                words = [(i["transcription"], i["start_time"], i["end_time"]) for i in items if i.get("transcription")]
                events = []
                for i in items:
                    if not i.get("transcription") and with_b:
                        k = kind_of((i.get("caption") or "").replace("_", " "), SOUND)
                        if k and k in asked:
                            events.append(((i["start_time"] + i["end_time"]) / 2, k))
                cues, run = [], None
                for i in items:
                    if not i.get("transcription"):
                        continue
                    k = kind_of(re.sub(r"sighs?", "", i.get("caption") or ""), EMOTION)
                    if run and run[2] == k:
                        run[1] = i["end_time"]
                    else:
                        if run and run[2]:
                            cues.append(tuple(run))
                        run = [i["start_time"], i["end_time"], k]
                if run and run[2]:
                    cues.append(tuple(run))
                if not words:
                    continue
                x = decode(t.extractfile(members[key + ".wav"]).read())
                voice = j.get("voice", "x")
                for w, (a0, a1) in enumerate(cut_points(words, len(x) / 16000)):
                    sc = timed_script(words, events, cues, a0, a1)
                    if sc.words:
                        yield (f"gb_{tar.stem}_{Path(key).name}_{w}", voice, j.get("language", "en"),
                               "test" if fold(voice, 10) == 0 else "train", "annotated", sc,
                               x[int(a0 * 16000):int(a1 * 16000)])


READERS = {"gbursts": read_gbursts, "vbasr": read_vbasr, "manglish": read_manglish, "eleven": read_eleven, "gemini": read_gemini, "vabursts": read_vabursts}


def build(a):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "pcm").mkdir(exist_ok=True)
    meta, ids, offs, lens, off, skipped = [], [], [], [], 0, Counter()
    with open(a.out / "pcm" / f"{a.set}.bin", "wb") as f:
        for rid, rec, lang, split, origin, sc, x in READERS[a.set](a.raw):
            if len(x) > MAX_S * 16000 + 1600:
                skipped["over_30s"] += 1
                continue
            if len(x) < 0.5 * 16000:
                skipped["under_half_s"] += 1
                continue
            pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
            f.write(pcm.tobytes())
            ids.append(rid); offs.append(off); lens.append(len(pcm)); off += len(pcm)
            active = x[np.abs(x) > 1e-3]
            level = float(10 * np.log10(np.mean(active ** 2) + 1e-12)) if len(active) else -120.0
            meta.append({"id": rid, "recording": f"{a.set}:{rec}", "speaker": f"{a.set}:{rec}",
                         "duration": len(pcm) / 16000, "language": lang, "split": split, "origin": origin,
                         "level_db": round(level, 2), "source": sc.to_json(), "tagged_text": sc.render(),
                         "set": a.set})
            if len(meta) % 2000 == 0:
                print(len(meta), flush=True)
    json.dump({"ids": ids, "offsets": offs, "lengths": lens}, open(a.out / "pcm" / f"{a.set}.json", "w"))
    pq.write_table(pa.Table.from_pylist(meta), a.out / "meta.parquet")
    print(json.dumps({"rows": len(meta), "hours": round(sum(r["duration"] for r in meta) / 3600, 2),
                      "split": Counter(r["split"] for r in meta), "skipped": skipped,
                      "kinds": kind_counts(r["tagged_text"] for r in meta)}))


def kind_counts(texts) -> dict:
    c = Counter()
    for t in texts:
        for m in re.finditer(r"\[([a-z][a-z ]*[a-z])\]|<([a-z]+)>", t):
            c[m.group(1) or m.group(2)] += 1
    return dict(c.most_common())


# ---------------------------------------------------------------- emotion2vec+ over every row
E2V = {"生气/angry": "angry", "厌恶/disgusted": "disgusted", "恐惧/fearful": "fearful", "开心/happy": "happy",
       "中立/neutral": "neutral", "其他/other": "other", "难过/sad": "sad", "吃惊/surprised": "surprised",
       "<unk>": "unknown"}


def e2v_worker(rank, gpus, items, out):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[rank])
    import numpy as np
    from funasr import AutoModel

    model = AutoModel(model="emotion2vec/emotion2vec_plus_large", hub="hf", device="cuda:0", disable_update=True)
    with open(out.with_suffix(f".part{rank}"), "w") as f:
        for it in items[rank::len(gpus)]:
            p, o, n = it["pcm"]
            x = np.memmap(p, dtype=np.int16, mode="r")[o:o + n].astype(np.float32) / 32768
            r = model.generate(x, granularity="utterance", extract_embedding=False, disable_pbar=True)[0]
            scores = {E2V.get(lab, lab): round(float(s), 4) for lab, s in zip(r["labels"], r["scores"])}
            f.write(json.dumps({"id": it["id"], "scores": scores}) + "\n")


def emotion(a):
    from roundtrip.stt_eval import load_items

    items = load_items(a.rt, "split:train", 0) + load_items(a.rt, "split:test", 0)
    out = a.rt / "eval" / "e2v" / "all.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    gpus = a.gpus.split(",")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=e2v_worker, args=(k, gpus, items, out)) for k in range(len(gpus))]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    with open(out, "w") as f:
        for k in range(len(gpus)):
            part = out.with_suffix(f".part{k}")
            f.write(part.read_text()); part.unlink()
    print(f"{len(items)} rows -> {out}")


# ---------------------------------------------------------------- confirm
def tokens(text: str) -> list:
    """Words and point tags in order: ("w", normalised word) or ("t", kind)."""
    out = []
    for m in re.finditer(r"\[([a-z][a-z ]*[a-z])\]|</?[a-z]+>|([^\s\[\]<>]+)", text):
        if m.group(1):
            out.append(("t", m.group(1)))
        elif m.group(2):
            w = re.sub(r"[^\w']", "", m.group(2).lower())
            if w:
                out.append(("w", w))
    return out


def norm_words(words):
    return [x for x in (re.sub(r"[^\w']", "", w.lower()) for w in words) if x]


def placed(script_words, hyp: str, kinds):
    """Point tags of `kinds` in a labeller's text, moved to the script's word indices (difflib over the words)."""
    sw = norm_words(script_words)
    keep = [j for j, w in enumerate(script_words) if re.sub(r"[^\w']", "", w.lower())]
    toks = tokens(hyp)
    hw = [t[1] for t in toks if t[0] == "w"]
    mapping, sm = {}, SequenceMatcher(None, hw, sw, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        for d in range(i2 - i1):
            mapping[i1 + d] = j1 + min(d, max(j2 - j1 - 1, 0)) if j2 > j1 else j1
    mapping[len(hw)] = len(sw)
    out, n = [], 0
    for t in toks:
        if t[0] == "w":
            n += 1
        elif t[1] in kinds:
            j = mapping.get(n, len(sw))
            out.append((keep[j] if j < len(keep) else len(script_words), t[1]))
    return out


def scopes_of(text: str, n_words: int) -> list:
    """The scopes a labeller wrote, over the indices of its own words; none if its tags do not close in order."""
    out, open_, n = [], [], 0
    for m in re.finditer(r"\[[a-z][a-z ]*[a-z]\]|<(/?)([a-z]+)>|[^\s\[\]<>]+", text):
        if m.group(2) is None:
            n += not m.group(0).startswith("[")
        elif not m.group(1):
            open_.append((m.group(2), n))
        elif open_ and open_[-1][0] == m.group(2):
            out.append((open_.pop()[1], n, m.group(2)))
        else:
            return []
    return out if not open_ and n == n_words else []


def edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


NUMBER_WORDS = set("""zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen
sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million first
second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth
seventeenth eighteenth nineteenth twentieth thirtieth kosong satu dua tiga empat lima enam tujuh lapan sembilan sepuluh
sebelas belas puluh ratus ribu juta seratus seribu sejuta ringgit rm dot at""".split())


def letters(words) -> str:
    """The words' letters, numbers left out (a script spells "sembilan ratus", a transcript writes "900")."""
    return "".join(w for w in norm_words(words) if not re.search(r"\d", w) and w not in NUMBER_WORDS)


def confirm_row(row, rel, nv, e2v, level_ref, max_cer, adopt=False, leave=()):
    """One row's confirmed Script, on the released Whisper's words (the release's way of writing numbers and
    names), and why each source tag stayed or went (Counter of (kind, outcome)). None where the words are more than
    `max_cer` (letters, numbers left out) from the script's."""
    from roundtrip.retext import word_map
    from roundtrip.tags import tags as tag_count
    from roundtrip.tags import words as plain_words

    sc = Script.from_json(row["source"])
    why = Counter()
    if rel is None:
        return None, 1.0, why
    rw = plain_words(rel).split()
    a, b = letters(sc.words), letters(rw)
    cer = edits(list(a), list(b)) / max(len(a), 1)
    if cer > max_cer or not rw:
        return None, cer, why
    m = word_map(sc.words, rw)
    rel_k, nv_k = tag_count(rel), tag_count(nv or "")
    pts = []
    for j, k in sc.points:
        if row["origin"] == "annotated":
            pts.append((m[j], k)); why[(k, "annotated")] += 1
        elif rel_k[k]:
            pts += placed(rw, rel, {k}); why[(k, "rel")] += 1
        elif nv_k[k]:
            pts += placed(rw, nv, {k}); why[(k, "nvasr")] += 1
        else:
            why[(k, "dropped")] += 1
    pts = sorted(set(pts))
    have = {k for _, k in pts}
    from roundtrip.tags import SOUNDS
    pts += [p for p in placed(rw, rel, set(SOUNDS) - set(leave) if adopt else {"breathes", "pause"}) if p[1] not in have]
    top = max(e2v, key=e2v.get) if e2v else None
    scs = []
    for i0, i1, k in sc.scopes:
        if k in EMOTIONS:
            ok = rel_k[k] > 0 or top == k
            src = "rel" if rel_k[k] else "e2v"
        else:                                   # whisper or shout: the released Whisper, or the level
            gap = row["level_db"] - level_ref
            ok = rel_k[k] > 0 or (gap <= -6 if k == "whisper" else gap >= 6)
            src = "rel" if rel_k[k] else "level"
        if ok:
            scs.append((m[i0], m[i1], k))
        why[(k, src if ok else "dropped")] += 1
    if adopt:                                   # the labeller's own scopes first: render keeps the earlier of two
        mine = [x for x in scopes_of(rel, len(rw)) if x[2] not in leave]
        why[("scopes", "adopted")] += len(mine)
        scs = mine + [s for s in scs if s not in mine]
    return Script(rw, sorted(pts), scs), cer, why


def confirm(a):
    import statistics

    import pyarrow as pa
    import pyarrow.parquet as pq

    src = a.rt / "meta_source.parquet"
    if not src.exists():                        # the first confirm keeps build's rows; a second reads them again
        (a.rt / "meta.parquet").rename(src)
    meta = pq.read_table(src).to_pylist()
    load = lambda d: {r["id"]: r for p in sorted((a.rt / "eval" / d).glob("split_*.jsonl"))  # noqa: E731
                      for r in map(json.loads, open(p))} if (a.rt / "eval" / d).exists() else {}
    rel, nv = load(a.rel), load("nvasr")
    tail = "" if a.rel == "rel" else f"_{a.rel}"   # another labeller's rows go beside the first, not over them
    tail = f"_{a.name}" if a.name else tail
    e2v = {r["id"]: r["scores"] for r in map(json.loads, open(a.rt / "eval" / "e2v" / "all.jsonl"))} \
        if (a.rt / "eval" / "e2v" / "all.jsonl").exists() else {}
    by_spk = {}
    for r in meta:
        by_spk.setdefault(r["speaker"], []).append(r["level_db"])
    med = {s: statistics.median(v) for s, v in by_spk.items()}
    why, kept, out = Counter(), Counter(), []
    for r in meta:
        sc, wer, w = confirm_row(r, rel.get(r["id"], {}).get("hyp"), nv.get(r["id"], {}).get("hyp"),
                                 e2v.get(r["id"]), med[r["speaker"]], a.max_cer, a.adopt, tuple(a.leave))
        why.update(w)
        kept["rows"] += 1
        if sc is None:
            kept["words_too_far"] += 1
            continue
        r = dict(r, script=r["tagged_text"], tagged_text=sc.render(), cer_rel=round(wer, 4))
        out.append(r)
    pq.write_table(pa.Table.from_pylist(out), a.rt / f"meta{tail}.parquet")
    rep = {"labeller": a.rel, "adopt": a.adopt, "leave": a.leave, "rows": kept["rows"], "kept": len(out), "words_too_far": kept["words_too_far"], "max_cer": a.max_cer,
           "split": Counter(r["split"] for r in out), "hours": round(sum(r["duration"] for r in out) / 3600, 2),
           "tags": kind_counts(r["tagged_text"] for r in out),
           "source_tags": {f"{k}|{o}": n for (k, o), n in sorted(why.items())}}
    (a.rt / f"confirm{tail}.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


# ---------------------------------------------------------------- join
def join(a):
    import random

    import pyarrow as pa
    import pyarrow.parquet as pq

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "pcm").mkdir(exist_ok=True)
    cols = ["id", "recording", "language", "tagged_text", "split", "duration"]
    rows, stats = [], {}
    for rt in a.set:
        m = pq.read_table(rt / a.meta).to_pylist()
        rows += [{c: r[c] for c in cols} | {"set": r["set"]} for r in m]
        for p in (rt / "pcm").iterdir():
            dst = a.out / "pcm" / f"{rt.name}-{p.name}"      # two folders may both hold train-00000.*
            if not dst.exists():
                dst.symlink_to(p.resolve())
        stats[rt.name] = Counter(r["split"] for r in m)
    if a.melati:
        timed = ["timed_text"] if "timed_text" in pq.read_schema(a.melati / "meta.parquet").names else []
        m = pq.read_table(a.melati / "meta.parquet", columns=cols + timed).to_pylist()   # roundtrip/timed.py's text
        train = [r for r in m if r["split"] == "train" and r["duration"] <= MAX_S]
        pick = random.Random(0).sample(train, min(a.melati_rows, len(train)))
        rows += [r | {"set": "melati"} for r in pick]
        for p in (a.melati / "pcm").glob("*"):
            dst = a.out / "pcm" / f"melati-{p.name}"
            if not dst.exists():
                dst.symlink_to(p.resolve())
        stats["melati"] = {"train": len(pick)}
        for r in rows if timed else []:                  # the first row's keys are the table's columns
            r.setdefault("timed_text", None)
    pq.write_table(pa.Table.from_pylist(rows), a.out / "meta.parquet")
    print(json.dumps(stats, default=dict))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("build")
    p.add_argument("--set", choices=sorted(READERS), required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sp.add_parser("emotion")
    p.add_argument("--rt", type=Path, required=True)
    p.add_argument("--gpus", required=True)
    p = sp.add_parser("confirm")
    p.add_argument("--rt", type=Path, required=True)
    p.add_argument("--max-cer", type=float, default=0.15)
    p.add_argument("--rel", default="rel", help="the eval folder of the tag Whisper whose words and tags are used")
    p.add_argument("--adopt", action="store_true", help="add every tag the labeller wrote, not its breaths and pauses alone")
    p.add_argument("--leave", action="append", default=[], help="a kind --adopt does not add; repeat")
    p.add_argument("--name", default="", help="the rows go to meta_<name>.parquet and confirm_<name>.json")
    p = sp.add_parser("join")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--set", type=Path, action="append", required=True)
    p.add_argument("--melati", type=Path, default=None)
    p.add_argument("--melati-rows", type=int, default=100000)
    p.add_argument("--meta", default="meta.parquet", help="each set's rows, e.g. meta_v3.parquet")
    a = ap.parse_args()
    {"build": build, "emotion": emotion, "confirm": confirm, "join": join}[a.cmd](a)


if __name__ == "__main__":
    main()
