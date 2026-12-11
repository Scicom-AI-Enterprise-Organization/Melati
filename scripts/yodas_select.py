#!/usr/bin/env python3
"""Pick the YODAS2 videos the full pipeline runs on, from scripts/yodas_mine.py's counts. CPU.

    python scripts/yodas_select.py --mine $MELATI_DATA/yodas_mine --hours 30 --out $MELATI_DATA/yodas_mine/selection.json

A video is a candidate when it runs 2 minutes or more, the tagger hears speech in half its windows or more, music in
under 30% and singing in under 10% (sung or musical audio makes shouts and wails out of melody). The AudioSet labels
are gathered into Melati's vocal kinds (GROUPS), a kind's windows in a video being its most frequent label's (at
--level; the speech, music and singing shares at 0.5).
Then, language by language, videos are taken one at a time by what each adds: the sum over kinds of
log(1 + kind windows held after) - log(1 + before), per square root of the video's hours, as
scripts/release_variety.py picks recordings, until --hours. So a kind nobody has yet counts most, and a long video
must bring more to be taken. Writes the selection (language -> [tar, video, seconds]) and <out stem>_stats.json:
per language the hours scanned, taken, and each kind's windows an hour among the candidates and among those taken.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

GROUPS = {
    "laughs": ["Laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle"],
    "cries": ["Crying, sobbing", "Whimper", "Wail, moan"],
    "sighs": ["Sigh"],
    "groans": ["Groan"],
    "gasps": ["Gasp", "Pant"],
    "shouts": ["Screaming", "Shout", "Yell", "Bellow"],
    "whisper": ["Whispering"],
    "coughs": ["Cough"],
    "clears throat": ["Throat clearing"],
    "sneezes": ["Sneeze"],
    "sniffs": ["Sniff"],
}
LEVELS = (0.05, 0.1, 0.2, 0.5)                               # yodas_mine.py's, then the summed probability


def kinds(r, at):
    return {g: max(r["counts"][lab][at] for lab in labs) for g, labs in GROUPS.items()}


def candidate(r):
    w = max(r["windows"], 1)
    c = r["counts"]
    at = LEVELS.index(0.5)
    return (r["seconds"] >= 120 and c["Speech"][at] >= 0.5 * w and c["Music"][at] < 0.3 * w
            and c["Singing"][at] < 0.1 * w)


def per_hour(rows):
    h = sum(r["seconds"] for r in rows) / 3600
    return {g: round(sum(r["kinds"][g] for r in rows) / h, 2) if h else None for g in GROUPS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mine", type=Path, required=True)
    ap.add_argument("--hours", type=float, default=30.0, help="taken a language")
    ap.add_argument("--level", type=float, default=0.1, help="a kind's windows are those at this or more")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows, seen = [], set()
    for p in sorted(a.mine.glob("mine.*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            if r["video"] not in seen:
                seen.add(r["video"]); rows.append(r)
    by = defaultdict(list)
    for r in rows:
        r["kinds"] = kinds(r, LEVELS.index(a.level))
        by[r["language"]].append(r)
    sel, stats = {}, {}
    for lang, all_ in sorted(by.items()):
        cand = [r for r in all_ if candidate(r)]
        have = dict.fromkeys(GROUPS, 0)
        taken, hours = [], 0.0
        left = list(cand)
        while left and hours < a.hours:
            def gain(r):
                return sum(math.log1p(have[g] + r["kinds"][g]) - math.log1p(have[g]) for g in GROUPS) \
                    / math.sqrt(r["seconds"] / 3600)
            best = max(left, key=gain)
            if gain(best) <= 0:
                break
            left.remove(best); taken.append(best); hours += best["seconds"] / 3600
            for g in GROUPS:
                have[g] += best["kinds"][g]
        sel[lang] = [{"tar": r["tar"], "video": r["video"], "seconds": r["seconds"]} for r in taken]
        stats[lang] = {"videos_scanned": len(all_), "hours_scanned": round(sum(r["seconds"] for r in all_) / 3600, 1),
                       "candidates": len(cand), "hours_candidates": round(sum(r["seconds"] for r in cand) / 3600, 1),
                       "videos_taken": len(taken), "hours_taken": round(hours, 1),
                       "per_hour_scanned": per_hour(all_), "per_hour_candidates": per_hour(cand),
                       "per_hour_taken": per_hour(taken)}
        print(lang, stats[lang]["hours_scanned"], "h scanned,", stats[lang]["hours_taken"], "h taken;",
              {g: (stats[lang]["per_hour_scanned"][g], stats[lang]["per_hour_taken"][g]) for g in GROUPS})
    a.out.write_text(json.dumps(sel, indent=1) + "\n")
    a.out.with_name(a.out.stem + "_stats.json").write_text(
        json.dumps({"settings": {"hours": a.hours, "level": a.level}, "languages": stats}, indent=1) + "\n")
    print("SELECT_DONE")


if __name__ == "__main__":
    main()
