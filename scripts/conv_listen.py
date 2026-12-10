#!/usr/bin/env python3
"""Conversation rows to check by ear: one HTML file holding, for rows drawn at random from a packed release, the
row's audio (MP3), its text a turn a line with the speakers coloured, the words of turns no segment holds and of
overlaps marked, and for each row a verdict to tick (the words are right, the speakers are right, the tags are
right) that the page exports as JSON. Half the rows drawn hold an added turn or an overlap, the parts of a row no
segment row has been checked for. It holds transcripts, so it stays on the box and with the listener, never in
results/. RUNS ON THE BOX, in .venv-melati (ffmpeg on the PATH).

    python scripts/conv_listen.py --hf $MELATI_DATA/conv/hf --out $MELATI_DATA/conv/listen.html [--rows 40]
"""
import argparse
import base64
import html
import io
import json
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

COLOURS = ("#1f4e79", "#b4441f", "#2e7d4f", "#7a3e9d", "#8a6d00", "#00707a")
PAGE = """<!doctype html><meta charset="utf-8"><title>Melati conversation rows</title>
<style>body{font:15px/1.5 Inter,system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#222}
.row{border-top:1px solid #ddd;padding:1rem 0}.meta{color:#666;font-size:13px}audio{width:100%;margin:.4rem 0}
.turn{margin:.15rem 0}.spk{font-weight:600}.added{background:#fff3c4}.overlap{background:#ffd9d0}
.tag{color:#666}label{margin-right:1.2rem}button{font:inherit;padding:.4rem 1rem}</style>
<h1>Melati conversation rows</h1>
<p>__N__ rows. Yellow: a turn no segment holds, transcribed alone. Red: words two speakers share. Tick what is right
for each row, then export.</p>
__ROWS__
<p><button onclick="save()">Export the answers</button></p>
<script>function save(){const out={};document.querySelectorAll('.row').forEach(r=>{out[r.id]={};
r.querySelectorAll('input').forEach(i=>out[r.id][i.name]=i.checked)});
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)]));
a.download='conversation_answers.json';a.click()}</script>"""


def mp3(flac: bytes) -> bytes:
    return subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "-", "-b:a", "48k", "-f", "mp3", "-"], input=flac,
                          check=True, capture_output=True).stdout


def turn_html(ann, k):
    from melati.conversation import is_piece, turn_annotation
    from melati.tags import render
    t = ann["turns"][k]
    text = html.escape(render(turn_annotation(ann, k)))
    for a, b in (("&lt;overlap&gt;", '<span class="overlap">'), ("&lt;/overlap&gt;", "</span>")):
        text = text.replace(a, b)
    added = all(is_piece(i) for i in t["ids"]) and not any(s["turn"] == k for s in ann["overlap"])
    colour = COLOURS[t["speaker"] % len(COLOURS)]
    return (f'<div class="turn"><span class="spk" style="color:{colour}">speaker {t["speaker"]}</span> '
            f'<span class="{"added" if added else ""}">{text}</span> '
            f'<span class="meta">{t["start"]:.1f} s</span></div>')


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    files = sorted((a.hf / "conversations").glob("*.parquet"))
    cols = ["id", "duration", "n_speakers", "n_turns", "n_added_turns", "n_overlaps", "n_between_events"]
    index = [(f, r) for f in files for r in pq.read_table(f, columns=cols).to_pylist()]
    rng = random.Random(a.seed)
    rich = [x for x in index if x[1]["n_added_turns"] + x[1]["n_overlaps"] > 0]
    pick = rng.sample(rich, min(len(rich), a.rows // 2))
    rest = [x for x in index if x not in pick]
    pick += rng.sample(rest, min(len(rest), a.rows - len(pick)))
    want = {}
    for f, r in pick:
        want.setdefault(f, set()).add(r["id"])
    blocks = []
    for f, ids in want.items():
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            for r in pf.read_row_group(g, columns=["id", "audio", "annotation", "duration", "n_speakers", "language",
                                                   "source_title"]).to_pylist():
                if r["id"] not in ids:
                    continue
                ann = json.loads(r["annotation"])
                audio = base64.b64encode(mp3(io.BytesIO(r["audio"]["bytes"]).getvalue())).decode()
                ticks = "".join(f'<label><input type="checkbox" name="{n}"> {t}</label>' for n, t in (
                    ("words", "the words are right"), ("speakers", "the speakers are right"),
                    ("tags", "the tags are right")))
                blocks.append(
                    f'<div class="row" id="{r["id"]}"><div class="meta">{r["id"]} · {r["duration"]:.0f} s · '
                    f'{r["n_speakers"]} speakers · {r["language"]} · {html.escape(r["source_title"] or "")}</div>'
                    f'<audio controls preload="none" src="data:audio/mpeg;base64,{audio}"></audio>'
                    + "".join(turn_html(ann, k) for k in range(len(ann["turns"]))) + f"<div>{ticks}</div></div>")
    a.out.write_text(PAGE.replace("__N__", str(len(blocks))).replace("__ROWS__", "\n".join(blocks)))
    print(f"{len(blocks)} rows -> {a.out} ({a.out.stat().st_size / 2 ** 20:.1f} MiB)")


if __name__ == "__main__":
    main()
