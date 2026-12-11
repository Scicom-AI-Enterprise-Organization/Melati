#!/usr/bin/env python3
"""YODAS2 (espnet/yodas2) recordings as Melati sources: whole videos, uncut, so the pipeline sees what Emilia-Pipe
saw before it cut. CPU.

    python scripts/yodas_sources.py --tar <data/de100/audio/00000134.tar.gz> --lang de \
        --emilia $MELATI_DATA/emilia_ml/rest/emilia.jsonl --emilia $MELATI_DATA/emilia_ml/pilot/emilia.jsonl \
        --out $MELATI_DATA/yodas_ml/run [--all]

The tar's text/<n>.json (the uploader's subtitles, timed) and duration/<n>.txt sit beside audio/ as on the Hub. With
--emilia, only videos some Emilia-YODAS clip in those files came from are taken (unless --all), so each video has
Emilia's released clips beside Melati's rows. Appends to <out>/sources.jsonl (id, path, bytes) and
<out>/yodas.jsonl (id, video, language, duration, subtitle lines with start and end, the Emilia clip ids of the video).
"""
import argparse
import json
import tarfile
from collections import defaultdict
from pathlib import Path


def emilia_videos(paths: list[Path]) -> dict:
    """video id -> the Emilia clip ids (as the Emilia runs name them) that came from it."""
    out = defaultdict(list)
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            key = r["id"][3:] if r["id"].startswith("y") else r["id"]   # emilia_sources.py's prefix: y<lang>
            out[key.split("_", 1)[1].rsplit("_W", 1)[0]].append(r["id"])
    return out


def subtitles(text: dict) -> list:
    """[(start s, end s, text)] from YODAS2's <video>-<n>-<start cs>-<end cs> keys."""
    lines = []
    for k, t in text.items():
        parts = k.rsplit("-", 2)
        lines.append((int(parts[1]) / 100, int(parts[2]) / 100, t))
    return sorted(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tar", type=Path, required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--emilia", type=Path, action="append", default=[])
    ap.add_argument("--all", action="store_true", help="every video of the tar, not only those Emilia cut")
    ap.add_argument("--videos", type=Path, default=None,
                    help="a file of video ids, one a line (scripts/yodas_select.py's picks): only those")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    root = a.tar.parent.parent                      # data/<subset>
    n = a.tar.name.split(".")[0]
    text = {d["audio_id"]: d["text"] for d in json.loads((root / "text" / f"{n}.json").read_text())}
    dur = {}
    for line in open(root / "duration" / f"{n}.txt"):
        parts = line.split()
        if len(parts) >= 2:
            dur[parts[0]] = float(parts[-1])
    em = emilia_videos(a.emilia) if a.emilia else {}
    only = set(a.videos.read_text().split()) if a.videos else None
    clips = a.out / "audio" / a.lang
    clips.mkdir(parents=True, exist_ok=True)
    taken = secs = 0
    with tarfile.open(a.tar) as tf, open(a.out / "sources.jsonl", "a") as src, open(a.out / "yodas.jsonl", "a") as yo:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".wav"):
                continue
            vid = Path(m.name).stem
            if em and not a.all and vid not in em:
                continue
            if only is not None and vid not in only:
                continue
            p = clips / f"{vid}.wav"
            p.write_bytes(tf.extractfile(m).read())
            rid = f"yt{a.lang}_{vid}"
            # `stem` in the form the pack reads a YouTube id from (build_hf_dataset.py: a title ending " [<id>]")
            src.write(json.dumps({"id": rid, "path": str(p), "bytes": p.stat().st_size, "stem": f"[{vid}]"}) + "\n")
            yo.write(json.dumps({"id": rid, "video": vid, "language": a.lang, "duration": dur.get(vid),
                                 "subtitles": subtitles(text.get(vid, {})), "emilia_clips": em.get(vid, [])},
                                ensure_ascii=False) + "\n")
            taken += 1
            secs += dur.get(vid) or 0.0
    print(f"{a.lang}: {taken} videos, {secs / 3600:.1f} h -> {a.out}")
    print("YODAS_SOURCES_DONE")


if __name__ == "__main__":
    main()
