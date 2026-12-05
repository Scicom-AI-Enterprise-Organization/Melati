#!/usr/bin/env python3
"""Amphion/Emilia-NV (NVSpeech's automatically annotated Mandarin set, CC BY-NC-SA 4.0) as Melati source recordings:
every clip a recording of its own, so the whole pipeline tags it as it tags a podcast. CPU.

    python scripts/emilia_nv_sources.py --tars $MELATI_DATA/emilia_nv/hf --out $MELATI_DATA/emilia_nv [--shards 0:9]

Writes <out>/clips/<shard>/<key>.mp3 (the clips are MP3 at 64 kbit/s, stored under a .wav name), <out>/sources.jsonl
(id, path, bytes: what deploy/box_conv_sample.sh reads) and <out>/nv_text.jsonl (id, NVSpeech's own tagged text and
category: a second labeller, never trained with Melati, to set Melati's tags beside).
"""
import argparse
import json
import tarfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--tars", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--shards", default="0:1000")
a = ap.parse_args()
lo, hi = (int(x) for x in a.shards.split(":"))
tars = sorted(a.tars.glob("webdataset-*.tar"))[lo:hi]
a.out.mkdir(parents=True, exist_ok=True)
n = 0
with open(a.out / "sources.jsonl", "w") as src, open(a.out / "nv_text.jsonl", "w") as nv:
    for t in tars:
        d = a.out / "clips" / t.stem.split("-")[-1]
        d.mkdir(parents=True, exist_ok=True)
        items = {}
        with tarfile.open(t) as tf:
            for m in tf:
                key, ext = m.name.rsplit(".", 1)
                data = tf.extractfile(m).read()
                if ext == "wav":
                    p = d / f"{key}.mp3"
                    p.write_bytes(data)
                    items.setdefault(key, {})["path"] = str(p)
                    items[key]["bytes"] = len(data)
                elif ext == "txt":
                    items.setdefault(key, {})["text"] = data.decode("utf-8").strip()
                elif ext == "json":
                    items.setdefault(key, {})["category"] = json.loads(data).get("category")
        for key, it in sorted(items.items()):
            if "path" not in it:
                continue
            rid = f"nv{key}"
            src.write(json.dumps({"id": rid, "path": it["path"], "bytes": it["bytes"]}) + "\n")
            nv.write(json.dumps({"id": rid, "nv_text": it.get("text"), "category": it.get("category")},
                                ensure_ascii=False) + "\n")
            n += 1
        print(f"{t.name}: {len(items)} clips", flush=True)
print(f"{n} clips from {len(tars)} tars -> {a.out}")
print("NV_SOURCES_DONE")
