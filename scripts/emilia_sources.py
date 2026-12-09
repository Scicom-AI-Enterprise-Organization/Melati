#!/usr/bin/env python3
"""Amphion/Emilia-Dataset tars (Emilia-Pipe's own output, one language a folder) as Melati source recordings: every
clip a recording of its own, so the pipeline tags it as it tags a podcast, and Emilia's transcript stays beside it
for comparison. CPU.

    python scripts/emilia_sources.py --tars <folder of *.tar> --out $MELATI_DATA/emilia_ml/de [--limit-hours 20]

Writes <out>/clips/<tar>/<key>.<ext>, <out>/sources.jsonl (id, path, bytes: what deploy/box_conv_sample.sh reads)
and <out>/emilia.jsonl (id, Emilia's text, language, duration, DNSMOS, speaker), and prints the hours taken.
"""
import argparse
import json
import tarfile
from pathlib import Path

AUDIO = ("mp3", "wav", "flac", "opus", "m4a")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tars", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefix", default="em", help="clip ids are <prefix><key>")
    ap.add_argument("--limit-hours", type=float, default=0.0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    n, secs = 0, 0.0
    with open(a.out / "sources.jsonl", "w") as src, open(a.out / "emilia.jsonl", "w") as em:
        for t in sorted(a.tars.glob("*.tar")):
            d = a.out / "clips" / t.stem
            d.mkdir(parents=True, exist_ok=True)
            items = {}
            with tarfile.open(t) as tf:
                for m in tf:
                    if not m.isfile() or "." not in Path(m.name).name:
                        continue
                    key, ext = Path(m.name).name.rsplit(".", 1)
                    data = tf.extractfile(m).read()
                    if ext in AUDIO:
                        p = d / f"{key}.{ext}"
                        p.write_bytes(data)
                        items.setdefault(key, {}).update(path=str(p), bytes=len(data))
                    elif ext == "json":
                        items.setdefault(key, {})["meta"] = json.loads(data)
            for key, it in sorted(items.items()):
                if "path" not in it:
                    continue
                m = it.get("meta") or {}
                rid = f"{a.prefix}{key}"
                src.write(json.dumps({"id": rid, "path": it["path"], "bytes": it["bytes"]}) + "\n")
                em.write(json.dumps({"id": rid, "text": m.get("text"), "language": m.get("language"),
                                     "duration": m.get("duration"), "dnsmos": m.get("dnsmos"),
                                     "speaker": m.get("speaker")}, ensure_ascii=False) + "\n")
                n += 1
                secs += float(m.get("duration") or 0.0)
            print(f"{t.name}: {len(items)} clips, {secs / 3600:.1f} h so far", flush=True)
            if a.limit_hours and secs >= a.limit_hours * 3600:
                break
    print(f"{n} clips, {secs / 3600:.1f} h -> {a.out}")
    print("EMILIA_SOURCES_DONE")


if __name__ == "__main__":
    main()
