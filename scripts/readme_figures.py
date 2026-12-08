#!/usr/bin/env python3
"""The README's comparison charts, drawn from results/ through melati/plotstyle.py. CPU.

    python scripts/readme_figures.py --out docs/figures

    same_recordings_kept.png   Emilia-Pipe, Emilia2-Pipe and Melati on the same recordings: what is kept (results/compare)
    same_recordings_cut.png    the same runs: segments cut at a word, at full scale, holding a second speaker
    emilia_nv.png              Melati's tags on Emilia-NV's Mandarin clips against NVSpeech's (results/emilia_nv)
    scribe.png                 Melati's tags on English Emilia clips against ElevenLabs Scribe's (results/scribe)
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import melati.plotstyle as st  # noqa: E402

KINDS = ("laughs", "breathes", "coughs", "clears throat", "sniffs")


def J(rel):
    p = ROOT / "results" / rel
    return json.loads(p.read_text()) if p.exists() else None


def save(fig, path):
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=st.CARD_DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print("->", path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def hbars(rows, series, xlabel, path, width=6.4, pct=True):
    """rows: labels top to bottom; series: [(legend, colour, [value a row])]."""
    import matplotlib.pyplot as plt
    n, k = len(rows), len(series)
    fig, ax = plt.subplots(figsize=(width, 0.42 * n * k + 0.9))
    st.frame(ax, xlabel, None, axis="x")
    h = 0.8 / k
    top = max(v for _, _, vs in series for v in vs if v is not None)
    for j, (lab, c, vs) in enumerate(series):
        ys = [i + (j - (k - 1) / 2) * h for i in range(n)]
        ax.barh(ys, [v or 0 for v in vs], h * 0.92, color=c, label=lab, zorder=3)
        for y, v in zip(ys, vs):
            if v is None:
                ax.text(top * 0.01, y, "not measured", va="center", fontsize=6.5, color=st.MUTED)
                continue
            ax.text(v + top * 0.01, y, f"{100 * v:.0f}%" if pct else f"{v:.2f}", va="center", fontsize=7, color=st.TEXT)
    ax.set_yticks(range(n)); ax.set_yticklabels(rows)
    ax.invert_yaxis()
    ax.set_xlim(0, top * 1.15)
    if pct:
        from matplotlib.ticker import PercentFormatter
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    st.legend_below(ax, ncol=k, pad=0.12 + 0.6 / (n * k))
    save(fig, path)


def same_recordings(out):
    """Emilia-Pipe, Emilia2-Pipe and Melati on the same 200 podcasts and 12 VoxConverse recordings. Emilia2-Pipe drops
    Malay by default, so its podcast bars are its run with Malay kept (the run as configured is in the README text)."""
    sys.path.insert(0, str(ROOT / "preprint"))
    from compare_files import compare_file
    d, v = compare_file("pil"), compare_file("vox")
    if not d:
        return
    P, V = d["pipelines"], (v or {}).get("pipelines", {})
    nv, eg = d["nonverbal"], d["edges_by_alignment"]
    e2p, e2v = "emilia2_ms", "emilia2"

    def col(fn_p, fn_v, key_p, key_v):
        out = []
        for fn, key in ((fn_p, key_p), (fn_v, key_v)):
            for f in fn:
                try:
                    out.append(f(key))
                except (KeyError, TypeError):
                    out.append(None)
        return out
    rows = ["podcast audio kept as segments", "podcast laughs that stay audible", "VoxConverse single-speaker speech kept"]
    fp = [lambda k: P[k]["yield"]["share_of_input"], lambda k: nv[k]["laugh"]["still_audible"]]
    fv = [lambda k: V[k]["purity"]["single_speaker_speech_kept"]]
    series = [("Emilia-Pipe", st.S4, col(fp, fv, "emilia", "emilia"))]
    if e2v in V or e2p in P:
        series.append(("Emilia2-Pipe (Malay kept)", st.S3, col(fp, fv, e2p, e2v)))
    series.append(("Melati", st.S1, col(fp, fv, "melati_all", "melati_all")))
    hbars(rows, series, st.better("share", lower=False), out / "same_recordings_kept.png")
    rows = ["podcast segments with a word at the cut", "podcast segments peaking at full scale",
            "VoxConverse segments holding a second speaker for 0.5 s"]
    fp = [lambda k: eg[k]["share_either"], lambda k: P[k]["audio"]["share_peak_at_full_scale"]]
    fv = [lambda k: V[k]["purity"]["share_second_speaker_ge_0_5s"]]
    series = [("Emilia-Pipe", st.S4, col(fp, fv, "emilia", "emilia"))]
    if e2v in V or e2p in P:
        series.append(("Emilia2-Pipe (Malay kept)", st.S3, col(fp, fv, e2p, e2v)))
    series.append(("Melati", st.S1, col(fp, fv, "melati_all", "melati_all")))
    hbars(rows, series, st.better("share of segments"), out / "same_recordings_cut.png")


def labeller(rel, other, path):
    d = J(rel)
    if not d:
        return
    sh = d["shared"]
    kinds = [k for k in KINDS if k in sh and sh[k]["both"] + sh[k]["melati_only"] >= 20]
    hbars(kinds, [(f"precision: Melati's tags that {other} also wrote", st.S1, [sh[k]["melati_precision"] for k in kinds]),
                  (f"recall: {other}'s tags that Melati also wrote", st.S4, [sh[k]["melati_recall"] for k in kinds])],
          st.better("share of clips", lower=False), path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    a = ap.parse_args()
    same_recordings(a.out)
    labeller("emilia_nv/compare_release.json", "NVSpeech", a.out / "emilia_nv.png")
    labeller("scribe/compare_release.json", "Scribe", a.out / "scribe.png")


if __name__ == "__main__":
    main()
