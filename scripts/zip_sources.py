#!/usr/bin/env python3
"""Zipped audio files (malaysia-ai's YouTube crawls: one video a file, its id in brackets in the name) as Melati source
recordings, optionally a random sample of them by hours. CPU.

    python scripts/zip_sources.py --zips <dir>/*.zip --out $MELATI_DATA/classic --prefix cl
    python scripts/zip_sources.py --zips <dir>/*.zip --out $MELATI_DATA/cartoons --prefix ct --hours 200

Extracts into <out>/raw/, measures each file with ffprobe, leaves out files under --min-s, draws files at random
(seeded) until --hours is reached when it is given, and writes <out>/sources.jsonl (id, path, bytes: what
deploy/box_conv_sample.sh reads) and <out>/titles.jsonl (id, the file's title, seconds) for reference.
"""
import argparse
import hashlib
import json
import random
import re
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

YT = re.compile(r"\[([\w-]{11})\]")


def seconds(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefix", required=True, help="put before each id, so sources never collide")
    ap.add_argument("--hours", type=float, default=0, help="a random sample of this many hours; 0 keeps all")
    ap.add_argument("--min-s", type=float, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    raw = a.out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    files = []
    for z in a.zips:
        with zipfile.ZipFile(z) as zf:
            for m in zf.infolist():
                if m.is_dir() or not m.filename.lower().endswith((".mp3", ".wav", ".m4a", ".flac", ".opus", ".webm")):
                    continue
                name = Path(m.filename).name
                yt = YT.search(name)
                rid = f"{a.prefix}_{yt.group(1) if yt else hashlib.md5(name.encode()).hexdigest()[:11]}"
                dst = raw / f"{rid}{Path(name).suffix.lower()}"
                if not dst.exists():
                    with zf.open(m) as src, open(dst, "wb") as f:
                        while chunk := src.read(1 << 20):
                            f.write(chunk)
                files.append({"id": rid, "path": str(dst), "title": Path(name).stem})
        print(f"{z.name}: {len(files)} files so far", flush=True)
    seen, uniq = set(), []
    for f in files:
        if f["id"] not in seen:
            seen.add(f["id"]); uniq.append(f)
    with ThreadPoolExecutor(32) as ex:
        for f, s in zip(uniq, ex.map(lambda f: seconds(f["path"]), uniq)):
            f["seconds"] = s
    ok = [f for f in uniq if f["seconds"] >= a.min_s]
    random.Random(a.seed).shuffle(ok)
    chosen, total = [], 0.0
    for f in ok:
        if a.hours and total >= a.hours * 3600:
            break
        chosen.append(f); total += f["seconds"]
    chosen.sort(key=lambda f: -f["seconds"])           # largest first, as the podcast slices were
    with open(a.out / "sources.jsonl", "w") as src, open(a.out / "titles.jsonl", "w") as tl:
        for f in chosen:
            src.write(json.dumps({"id": f["id"], "path": f["path"], "bytes": Path(f["path"]).stat().st_size}) + "\n")
            tl.write(json.dumps({"id": f["id"], "title": f["title"], "seconds": round(f["seconds"], 1)},
                                ensure_ascii=False) + "\n")
    print(f"{len(uniq)} files, {sum(f['seconds'] for f in uniq) / 3600:.1f} h; {len(ok)} of {a.min_s:.0f} s or more; "
          f"chosen {len(chosen)}, {total / 3600:.1f} h -> {a.out}")
    print("ZIP_SOURCES_DONE")


if __name__ == "__main__":
    main()
