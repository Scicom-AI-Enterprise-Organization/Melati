#!/usr/bin/env python3
"""TTS-AGI/EN_Emilia_Yodas_ScribeEvents (English Emilia clips with the audio events of ElevenLabs Scribe v1, CC BY 4.0)
as Melati source recordings, with Scribe's events kept as a third labeller's tags. CPU.

    python scripts/scribe_sources.py --repo-dir <snapshot> --out $MELATI_DATA/scribe

Writes <out>/clips/<file_id>.<ext>, <out>/sources.jsonl (id, path, bytes) and <out>/nv_text.jsonl (id, the events
mapped to the tag names scripts/emilia_nv_compare.py reads, the raw events), so the comparison with NVSpeech runs
unchanged. The set holds only clips in which Scribe wrote some event, so a kind's rate here is not its rate in speech.
"""
import argparse
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

TO_TAG = {"laughs": "Laughter", "laughing": "Laughter", "laughter": "Laughter", "chuckles": "Laughter",
          "laugh": "Laughter", "giggles": "Laughter", "coughs": "Cough", "cough": "Cough", "coughing": "Cough",
          "sighs": "Sigh", "sigh": "Sigh", "inhales": "Breathing", "inhales sharply": "Breathing",
          "exhales": "Breathing", "breathes": "Breathing", "breathing": "Breathing", "breath": "Breathing",
          "crying": "Crying", "cries": "Crying", "sobbing": "Crying", "sobs": "Crying",
          "clears throat": "ClearsThroat", "sniffs": "Sniff", "sniffles": "Sniff", "gasps": "Gasp", "gasp": "Gasp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    clips = a.out / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(a.out / "sources.jsonl", "w") as src, open(a.out / "nv_text.jsonl", "w") as nv:
        for p in sorted((a.repo_dir / "data").glob("*.parquet")):
            for r in pq.read_table(p, columns=["file_id", "audio", "events_scribe"]).to_pylist():
                data = r["audio"]["bytes"]
                ext = Path(r["audio"].get("path") or "x.wav").suffix or ".wav"
                f = clips / f"{r['file_id']}{ext}"
                f.write_bytes(data)
                rid = f"sc_{r['file_id']}"
                events = [e.strip().lower() for e in re.findall(r"<([^<>]+)>", r["events_scribe"] or "")]
                tags = sorted({TO_TAG[e] for e in events if e in TO_TAG})
                src.write(json.dumps({"id": rid, "path": str(f), "bytes": len(data)}) + "\n")
                nv.write(json.dumps({"id": rid, "nv_text": " ".join(f"[{t}]" for t in tags), "category": None,
                                     "events": events}, ensure_ascii=False) + "\n")
                n += 1
            print(f"{p.name}: {n}", flush=True)
    print(f"{n} clips -> {a.out}")
    print("SCRIBE_SOURCES_DONE")


if __name__ == "__main__":
    main()
