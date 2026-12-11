#!/usr/bin/env python3
"""The round trip's scores language by language, from what roundtrip/stt_eval.py wrote. CPU.

    python -m roundtrip.by_language --rt $MELATI_DATA/yrt --stt-name tags --out results/roundtrip/yodas_by_language.json

For each <rt>/eval/<stt-name>/<source>.jsonl (id, ref, hyp) and each language of its rows (meta.parquet): tag recall
and precision per kind and over every kind, the untagged rows the STT gave a tag, and the transcript's error with every
tag removed, by character for languages written without spaces (Japanese, Mandarin, Cantonese, Thai) and by word
otherwise. Korean is written with spaces but is scored by character too, as FLEURS reports it. Punctuation is removed
from both sides (the pipeline's transcripts and the judge's punctuate differently), and Chinese is put into simplified
characters on both sides with OpenCC (the transcripts of one video can mix the two scripts).
"""
import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

BY_CHARACTER = {"ja", "zh", "yue", "th", "ko"}
_T2S = None


def norm(text, lang):
    """Lower case, punctuation removed; Chinese in simplified characters."""
    global _T2S
    t = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text.lower())
    if lang in ("zh", "yue"):
        if _T2S is None:
            import opencc                       # opencc-python-reimplemented
            _T2S = opencc.OpenCC("t2s")
        t = _T2S.convert(t)
    return " ".join(t.split())


def score(rows, lang):
    import jiwer

    from roundtrip.tags import KINDS, has_tags, match, tags, words

    tp, nref, nhyp = Counter(), Counter(), Counter()
    for r in rows:
        for k, (a, b, c) in match(tags(r["ref"]), tags(r["hyp"])).items():
            tp[k] += a; nref[k] += b; nhyp[k] += c
    per = {k: {"ref": nref[k], "hyp": nhyp[k], "both": tp[k],
               "recall": round(tp[k] / nref[k], 4) if nref[k] else None,
               "precision": round(tp[k] / nhyp[k], 4) if nhyp[k] else None}
           for k in sorted(set(KINDS) | set(nref) | set(nhyp)) if nref[k] or nhyp[k]}
    refs = [norm(words(r["ref"]), lang) or "-" for r in rows]
    hyps = [norm(words(r["hyp"]), lang) or "-" for r in rows]
    if lang in BY_CHARACTER:
        refs = ["".join(x.split()) for x in refs]
        hyps = ["".join(x.split()) for x in hyps]
        err, unit = jiwer.cer(refs, hyps), "character"
    else:
        err, unit = jiwer.wer(refs, hyps), "word"
    plain = [r for r in rows if not has_tags(r["ref"])]
    b, rf, h = sum(tp.values()), sum(nref.values()), sum(nhyp.values())
    return {"rows": len(rows), "error_rate": round(err, 4), "unit": unit,
            "all_tags": {"ref": rf, "hyp": h, "both": b, "recall": round(b / rf, 4) if rf else None,
                         "precision": round(b / h, 4) if h else None},
            "untagged_rows": len(plain), "untagged_rows_given_a_tag": sum(1 for r in plain if has_tags(r["hyp"])),
            "per_kind": per}


def main():
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--stt-name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    lang = {r["id"]: r["language"] for r in pq.read_table(a.rt / "meta.parquet", columns=["id", "language"]).to_pylist()}
    out = {}
    for f in sorted((a.rt / "eval" / a.stt_name).glob("*.jsonl")):
        by = defaultdict(list)
        for line in open(f):
            r = json.loads(line)
            by[lang.get(r["id"], "?")].append(r)
        out[f.stem] = {k: score(v, k) for k, v in sorted(by.items())}
        print(f.stem, {k: (v["all_tags"]["recall"], v["all_tags"]["precision"], v["error_rate"])
                       for k, v in out[f.stem].items()})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print("BY_LANGUAGE_DONE")


if __name__ == "__main__":
    main()
