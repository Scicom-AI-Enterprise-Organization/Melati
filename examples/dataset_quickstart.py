#!/usr/bin/env python3
"""Read Melati from the Hugging Face Hub: a few segment rows, their tags and audio, then a conversation row.

    pip install datasets soundfile
    python examples/dataset_quickstart.py --out clips/

Streams, so nothing is downloaded beyond the rows read. The audio column is read as its FLAC bytes and decoded with
soundfile, which works with every version of `datasets` and needs no torch.
"""
import argparse
import io
import json
from pathlib import Path

import soundfile as sf
from datasets import Audio, load_dataset

REPO = "Scicom-intl/Melati"

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=Path("clips"))
ap.add_argument("--rows", type=int, default=5)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)



def audio(row):
    """-> (samples, rate) from the row's FLAC bytes."""
    return sf.read(io.BytesIO(row["audio"]["bytes"]))


# 1. segment rows: one speaker between two pauses, 24 kHz audio, the transcript with its tags
segments = load_dataset(REPO, split="train", streaming=True).cast_column("audio", Audio(decode=False))
for i, row in enumerate(segments.take(a.rows)):
    print(f"{row['id']}  {row['language']}  {row['duration']:.1f} s  MOS {row['mos']:.2f}")
    print("   text:       ", row["text"])
    print("   tagged_text:", row["tagged_text"])
    sf.write(a.out / f"{row['id']}.wav", *audio(row))

# 2. the tags are rendered from timed events, which every row keeps
ann = json.loads(row["annotation"])
print("events of the last row:", ann.get("events", [])[:3])

# 3. rows with a laugh, at Emilia's own filter (3 to 30 s, DNSMOS 3 or more)
laughs = segments.filter(lambda r: r["n_laughs"] > 0 and 3 <= r["duration"] <= 30 and (r["dnsmos"] or 0) >= 3)
row = next(iter(laughs))
print("a laugh:", row["tagged_text"])

# 4. conversation rows: 20 to 120 s as the recording ran, every speaker, pauses and overlaps kept
talks = load_dataset(REPO, "conversations", split="train", streaming=True).cast_column("audio", Audio(decode=False))
row = next(iter(talks.filter(lambda r: r["n_speakers"] >= 2)))
print(f"conversation {row['id']}: {row['n_speakers']} speakers, {row['duration']:.0f} s")
print(row["tagged_text"][:400])
sf.write(a.out / f"{row['id']}.wav", *audio(row))
print(f"wrote {a.rows + 1} clips to {a.out}/")
