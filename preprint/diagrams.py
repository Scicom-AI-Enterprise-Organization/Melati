#!/usr/bin/env python3
"""The paper's diagrams: the pipeline and the models, drawn as what they do to one example.

    ../.venv/bin/python diagrams.py            (plot_figs.py calls main() too)

A diagram here shows the thing itself, not boxes joined by arrows. The pipeline figures follow ONE made-up recording
(`demo()`): its audio is synthesised here, and every step that is code runs on it as the pipeline runs it: the
segmentation (melati.stage_seg.segment), the gap finder (melati.nv_gaps.candidates), the voiced gaps the fill stage
reads (melati.gaps.voiced_gaps), the filler words (melati.stage_export.gap_filler_words) and the tagged text
(melati.tags.render). Only what a model answers is a stand-in, written in `demo()` and said in each caption: the
diarizer's turns, the voice activity, the transcript, the word times, the scores and the probabilities. No model runs
here. The model figures draw each network from its own definition: layer counts and widths from the modules and the
result files, the learned layer weights from results/, thresholds from the export config.
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from melati.plotstyle import (BORDER, FG, MUTED, RULE, S1, S2, S3, S4, S5, S6, S8, TEXT)  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

RES = ROOT / "results"
IMG = HERE / "img"
DPI = 400          # diagrams carry small text: twice the charts' resolution, stored in 256 colours
SR = 16000


def J(rel):
    p = RES / rel
    return json.loads(p.read_text()) if p.exists() else None


def _shrink(path):
    """The same pixels in a third of the bytes: flattened on white, the 256 colours that fit the figure best, no
    dithering, so flat areas and white stay exact."""
    from PIL import Image
    im = Image.open(path).convert("RGBA")
    flat = Image.new("RGBA", im.size, "white")
    flat.alpha_composite(im)
    flat.convert("RGB").quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(
        path, "PNG", optimize=True)


def save(fig, name):
    out = IMG / name
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    _shrink(out)
    print(f"-> preprint/img/{name}")


def tint(hexcol, a=0.14):
    h = hexcol.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02x%02x%02x" % tuple(int(255 - a * (255 - c)) for c in (r, g, b))


def canvas(w, h, xmax, ymax):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.set_dpi(DPI)             # words are measured with the renderer: at the resolution the figure is saved at
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def arrow(ax, a, b, col=MUTED, lw=0.9, scale=8, z=1):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=scale, lw=lw, color=col, zorder=z,
                                 shrinkA=0, shrinkB=0))


def chip(ax, x, y, w, h, text, col, fs=5.5, rot=0, weight="normal", fc=None, z=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.05", lw=0.8, ec=col,
                                fc=fc or tint(col, 0.16), zorder=z))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=FG, rotation=rot, zorder=z + 1,
            weight=weight, linespacing=1.15)


def panel(ax, x, y, w, h):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.08", lw=0.9, ec=BORDER,
                                fc="#fafafa", zorder=0))


MEL = LinearSegmentedColormap.from_list("mel", ["#ffffff", tint(S2, 0.45), S2, "#0b4f57"])


def text_card(fig, ax, x, y, w, h, words, col, fs=5.1, pad=0.11, upi=2.0):
    """Words wrapped inside a box, measured with the renderer. A word's style: "new" is bold on a tint (what the step
    added), "tag" is a tag in the colour of its kind, "mute" is grey. `upi`: data units an inch."""
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    lh = fs * 1.42 / 72 * upi
    cx, cy = x + pad, y + h - pad - lh * 0.5
    space = fs * 0.3 / 72 * upi
    for word, style, *glue in words:
        if glue and glue[0] and cx > x + pad:
            cx -= space
        colour = {"mute": MUTED}.get(style, FG)
        t = ax.text(cx, cy, word, ha="left", va="center", fontsize=fs, zorder=4, color=colour,
                    weight="bold" if style in ("new", "tag") else "normal")
        bb = t.get_window_extent(rend)
        ww = inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0]
        if cx + ww > x + w - pad and cx > x + pad:
            cx, cy = x + pad, cy - lh
            t.set_position((cx, cy))
        if style in ("new", "tag"):
            ax.add_patch(Rectangle((cx - 0.02, cy - lh * 0.43), ww + 0.04, lh * 0.86, fc=tint(col, 0.22), ec="none",
                                   zorder=3))
        cx += ww + space


# ---- the made-up recording ------------------------------------------------------------------------------------------
def _env(n, attack=0.025, release=0.035):
    a, r = min(int(attack * SR), n // 2), min(int(release * SR), n // 2)
    e = np.ones(n)
    e[:a] = 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    e[-r:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(r) / r)
    return e


def _voice(n, f0, formants, rng, fall=0.08, breath=0.015):
    """A voiced sound: harmonics of f0 weighted by two or three formant peaks, a falling pitch, a little breath."""
    t = np.arange(n) / SR
    f = f0 * (1 + 0.03 * np.sin(2 * np.pi * 2.1 * t + rng.uniform(0, 6))) * np.linspace(1 + fall / 2, 1 - fall / 2, n)
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.zeros(n)
    for k in range(1, int(4200 // f0)):
        fk = k * f0
        a = sum(g * np.exp(-0.5 * ((fk - c) / bw) ** 2) for c, bw, g in formants) + 0.02
        y += a * np.sin(k * ph)
    return (y / (np.abs(y).max() + 1e-9) + breath * rng.standard_normal(n)) * _env(n)


def _noise(n, lo, hi, rng):
    """Noise between lo and hi Hz (a breath, the hiss of a laugh)."""
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    X *= np.exp(-0.5 * ((f - (lo + hi) / 2) / ((hi - lo) / 2.2)) ** 2)
    y = np.fft.irfft(X, n)
    return y / (np.abs(y).max() + 1e-9) * _env(n, 0.06, 0.08)


def _music(n, rng):
    """A jingle: four held chords of a few partials each, with a slow tremolo."""
    t = np.arange(n) / SR
    y = np.zeros(n)
    chords = [(220, 277.2, 329.6), (196, 246.9, 293.7), (174.6, 220, 261.6), (196, 246.9, 293.7)]
    step = n // len(chords) + 1
    for i, ch in enumerate(chords):
        a, b = i * step, min(n, (i + 1) * step)
        e = _env(b - a, 0.05, 0.12)
        for f in ch:
            for k, g in ((1, 1.0), (2, 0.5), (3, 0.35), (4, 0.2), (6, 0.12), (8, 0.08)):
                y[a:b] += g * e * np.sin(2 * np.pi * f * k * t[a:b] + rng.uniform(0, 6))
    return y / np.abs(y).max() * (0.85 + 0.15 * np.sin(2 * np.pi * 5 * t))


def _word_times(words, t0, pause=0.045):
    """Words said one after another from t0: a word lasts with its letters; a comma or a full stop ends a phrase."""
    out, t = [], t0
    for w in words:
        if isinstance(w, (int, float)):          # a pause, in seconds
            t += w
            continue
        d = 0.10 + 0.052 * len(w.strip(".,?!"))
        out.append({"w": w, "s": round(t, 3), "e": round(t + d, 3)})
        t += d + pause
    return out


@lru_cache(maxsize=1)
def demo():
    """One made-up recording, 20 s, two speakers: a jingle under the first words, a breath in a pause, a filler the
    transcript leaves out, a laugh, and a stretch where both talk. -> everything the figures draw."""
    from melati import gaps, nv_gaps, stage_export, stage_seg, tags
    rng = np.random.default_rng(7)
    dur = 20.0
    n = int(dur * SR)
    speech, sfx, music = np.zeros(n), np.zeros(n), np.zeros(n)
    vow = [[(700, 130, 1.0), (1200, 180, 0.7), (2600, 300, 0.25)], [(300, 90, 1.0), (2300, 220, 0.6), (3000, 300, 0.3)],
           [(500, 110, 1.0), (1500, 200, 0.6), (2500, 300, 0.25)], [(400, 100, 1.0), (800, 150, 0.7), (2400, 300, 0.2)],
           [(600, 120, 1.0), (1000, 160, 0.8), (2700, 300, 0.2)]]

    def say(track, words, f0, level=1.0):
        for k, w in enumerate(words):
            a, b = int(w["s"] * SR), int(w["e"] * SR)
            track[a:b] += level * 0.5 * _voice(b - a, f0 * rng.uniform(0.94, 1.08), vow[(k * 3 + len(w["w"])) % 5], rng)

    # speaker A, three turns; speaker B, two. A's second turn is the one the figures follow.
    a1 = _word_times(["Okay", "welcome", "back", "to", "the", "show."], 1.0)
    a2 = _word_times(["Wah", "serious", "lah,", 0.62, "harga", "dia", "naik", "lagi,", 0.66, "I", "just", "got", "the",
                      "bill."], 5.5)
    b1 = _word_times(["Tu", "lah", "pasal,", 0.3, "semua", "benda", "naik", "sekarang", "ni", "kan."], 12.2)
    a3 = _word_times(["Betul", "betul,", 0.2, "minyak", "pun", "sama."], b1[-3]["s"] + 0.05)
    b2 = _word_times(["So", "kita", "tengok", "next", "month."], 17.75)
    for words, f0 in ((a1, 118), (a2, 122), (a3, 120)):
        say(speech, words, f0)
    for words in (b1, b2):
        say(speech, words, 205)
    # between A's words: a breath (noise, far under the speech), "erm" (voiced, steady), and a laugh after the last
    breath = (a2[2]["e"] + 0.12, a2[2]["e"] + 0.50)
    erm = (a2[6]["e"] + 0.13, a2[6]["e"] + 0.55)
    laugh = (a2[-1]["e"] + 0.16, a2[-1]["e"] + 0.95)
    i0, i1 = int(breath[0] * SR), int(breath[1] * SR)
    sfx[i0:i1] += 0.014 * _noise(i1 - i0, 900, 5200, rng)
    i0, i1 = int(erm[0] * SR), int(erm[1] * SR)
    speech[i0:i1] += 0.36 * _voice(i1 - i0, 112, [(520, 110, 1.0), (1350, 180, 0.5)], rng, fall=0.02)
    t = laugh[0]
    for k in range(5):                               # ha ha ha ha ha, falling
        i0, i1 = int(t * SR), int((t + 0.085) * SR)
        sfx[i0:i1] += (0.33 - 0.045 * k) * _voice(i1 - i0, 230 - 14 * k, [(800, 200, 1.0), (1500, 300, 0.6)], rng,
                                                  breath=0.25)
        j1 = int((t + 0.15) * SR)
        sfx[i1:j1] += 0.03 * _noise(j1 - i1, 1500, 5000, rng)
        t += 0.165
    m1 = int(4.9 * SR)
    music[:m1] = 0.09 * _music(m1, rng) * np.minimum(1, np.linspace(6, 0, m1))
    room = 0.0006 * rng.standard_normal(n)
    mix = speech + sfx + music + room
    # ---- stand-ins for what models answer -------------------------------------------------------------------------
    said = sorted([(w["s"], w["e"]) for ws in (a1, a2, a3, b1, b2) for w in ws] + [erm]
                  + [(laugh[0] + 0.165 * k, laugh[0] + 0.165 * k + 0.1) for k in range(5)])
    islands = []                                     # voice activity: sound a pause of 100 ms or more separates
    for s, e in said:
        if islands and s - islands[-1][1] < stage_seg.MIN_PAUSE_MS / 1000 + 0.07:
            islands[-1][1] = max(islands[-1][1], e)
        else:
            islands.append([s - 0.03, e + 0.03])
    islands = [(round(s, 3), round(e, 3)) for s, e in islands]
    hop = 512 / SR
    probs = np.full(int(dur / hop) + 1, 0.03)
    for s, e in said:
        probs[int(s / hop):int(e / hop) + 1] = 0.96
    probs = np.convolve(probs, [0.2, 0.6, 0.2], "same") + 0.015 * rng.standard_normal(len(probs))
    probs = np.clip(probs, 0.01, 0.99)
    turn = lambda ws, extra=0.0: (round(ws[0]["s"] - 0.08, 2), round(ws[-1]["e"] + 0.1 + extra, 2))
    turns = [(*turn(a1), "A"), (*turn(a2, laugh[1] - a2[-1]["e"]), "A"), (*turn(b1), "B"), (*turn(a3), "A"),
             (*turn(b2), "B")]
    # ---- code, as the pipeline runs it ----------------------------------------------------------------------------
    segs, seg_stats = stage_seg.segment("demo", (speech + sfx).astype(np.float32), turns, islands=islands, probs=probs)
    overlap = stage_seg.overlaps(stage_seg.merge_same_speaker(turns))
    seg = next(r for r in segs if r["start"] <= a2[0]["s"] and r["end"] >= a2[-1]["e"])
    s0, s1 = seg["start"], seg["end"]
    x = (speech + sfx + room)[int(s0 * SR):int(s1 * SR)].astype(np.float32)       # no music here: the mix is kept
    words = [{"w": w["w"], "s": round(w["s"] - s0, 3), "e": round(w["e"] - s0, 3)} for w in a2]   # aligner: stand-in
    cands = nv_gaps.candidates(x, words)
    voiced = gaps.voiced_gaps(words, x, SR)
    rel = lambda iv: (round(iv[0] - s0, 3), round(iv[1] - s0, 3))
    hit = lambda c, iv: c["s"] < rel(iv)[1] and c["e"] > rel(iv)[0]
    c_breath = next(c for c in cands if hit(c, breath))
    g_erm = next(g for g in voiced if hit(g, erm))
    fillers = stage_export.gap_filler_words("Erm,", g_erm["s"], g_erm["e"])      # the gap, transcribed alone: stand-in
    full = sorted(words + [dict(f, filler=True) for f in fillers], key=lambda w: w["s"])
    ann = tags.Annotation(
        words=[tags.Word(w["w"], w["s"], w["e"], filler=bool(w.get("filler"))) for w in full],
        events=[tags.Event("breathes", c_breath["s"], c_breath["e"], 0.93, "heads-gap"),
                tags.Event("laughs", *rel(laugh), 0.99, "heads-frames")],
        emotion=[tags.Span("surprised", 0, 2, 0.62, "ensemble")])
    tagged = tags.render(ann)
    assert tags.well_formed(tagged), tagged
    spoken = sorted([dict(w, who=who) for who, ws in (("A", a1), ("A", a2), ("A", a3), ("B", b1), ("B", b2)) for w in ws]
                    + [{"w": "erm", "s": erm[0], "e": erm[1], "who": "A"}], key=lambda w: w["s"])
    return dict(dur=dur, mix=mix, speech=speech + sfx + room, music_until=4.9, turns=turns, islands=islands,
                spoken=spoken, laugh_at=laugh, breath_at=breath,
                probs=probs, hop=hop, segs=segs, seg_stats=seg_stats, overlap=overlap, seg=seg, x=x, words=words,
                cands=cands, voiced=voiced, breath=rel(breath), erm=rel(erm), laugh=rel(laugh), full=full,
                fillers=fillers, ann=ann, tagged=tagged, plain=" ".join(w["w"] for w in words),
                # stand-ins for scores and probabilities
                mos={"mix": 3.42, "speech + effects": 3.31}, dnsmos={"mix": 3.18, "speech + effects": 3.05},
                sounds=[("Speech", 0.97), ("Male speech", 0.74), ("Laughter", 0.41), ("Breathing", 0.12),
                        ("Music", 0.03)])


def spectrogram(y, win=400, hop=160, nfft=512, fmax=5000):
    """Magnitudes in dB under the loudest value, [bins up to fmax, frames]."""
    w = np.hanning(win)
    m = 1 + (len(y) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(m)[:, None]
    mag = np.abs(np.fft.rfft(y[idx] * w, nfft, axis=1)).T
    mag = mag[: int(fmax / (SR / 2) * mag.shape[0])]
    return 20 * np.log10(mag + 1e-7)


def draw_spec(ax, y, x, y0, w, h, ref=None, z=2, floor=-78):
    db = spectrogram(y)
    ref = db.max() if ref is None else ref
    ax.imshow(db - ref, extent=(x, x + w, y0, y0 + h), origin="lower", aspect="auto", interpolation="bilinear",
              cmap=MEL, zorder=z, vmin=floor, vmax=-8)
    return ref


def level_db(x, frame=0.01):
    n = int(frame * SR)
    m = len(x) // n
    return 10 * np.log10(np.mean(x[: m * n].reshape(m, n).astype(np.float64) ** 2, axis=1) + 1e-12)


def _dataset():
    """The published dataset's totals and tags an hour (results/release/full_stats.json, else the sample's)."""
    return J("release/full_stats.json") or J("release/sample_stats.json") or J("dataset/stats.json")


# ---- Figure 1: the pipeline ------------------------------------------------------------------------------------------
def _tagged_words(tagged):
    """The tagged text as tokens for a text card: each tag in bold on a tint, joined to the word it touches."""
    import re
    out = []
    for w in tagged.split(" "):
        parts = [p for p in re.split(r"(</?[a-z ]+>|\[[a-z ]+\])", w) if p]
        out += [[p, "tag" if p[0] in "[<" else "", k > 0] for k, p in enumerate(parts)]
    return out


def fig_pipeline():
    """Melati-Pipe as one recording after each stage: 2 rows of 6 tiles, each a picture of the example at that point."""
    d = demo()
    st = _dataset()
    A, WHO, WORDS, Q, TAG, OUT = S2, S1, S8, S3, S5, S4
    spk = {"A": S1, "B": S2}
    per, tw, gap, x0 = 6, 2.1, 0.24, 0.1
    hh = 1.3
    H, pitch = 6.55, 3.2
    fig, ax = canvas(7.0, H / 2, 14.0, H)
    seg, words, full = d["seg"], d["words"], d["full"]
    sdur = seg["end"] - seg["start"]
    tiles = [("Recording", "a podcast episode,\nminutes to hours long", f"{st['source_recordings']:,} in the source" if st else "", A),
             ("Front", "one gain a recording; music\nremoved only where detected", "PANNs, DBS-TIGER", A),
             ("Diarize", "who spoke when,\nthe recording in one request", "Who-Spoke-When, vLLM", WHO),
             ("Segment", "cut only in pauses, overlap\nremoved from both speakers", "by rule", WHO),
             ("Transcribe", "one segment; nothing\nwritten over non-speech", "our Whisper merge, vLLM", WORDS),
             ("Align", "a start and an end\nfor every word", "Where-Words-Begin-and-End", WORDS),
             ("Quality", "scored on the mix and on\nspeech plus effects", "SOTA-MOS, DNSMOS", Q),
             ("Tag", "emotion per phrase, breaths\nin gaps, laughs frame by frame", "seven models; two heads", TAG),
             ("Sounds", "AudioSet labels a segment;\n[music] only at 0.8 or more", "our AudioSet tagger", TAG),
             ("Fill", "a voiced gap transcribed\nalone: a filler is a word", "the same Whisper", TAG),
             ("Export", "tags rendered from\nthe timed events", "24 kHz FLAC, a row a segment", OUT),
             ("Melati v1", "", "", OUT)]
    if st:
        tiles[-1] = ("Melati v1", f"{st['hours']:,.0f} h, {st['segments']:,} segments,\n{st.get('recordings_with_rows', st['release_recordings']):,} recordings",
                     "tags an hour of speech", OUT)
    groups = [(0, 1, A, "the recording"), (2, 3, WHO, "speakers and segments"), (4, 5, WORDS, "words and their times"),
              (6, 6, Q, "scores"), (7, 9, TAG, "tags, each kept only at a measured precision"), (10, 11, OUT, "the output")]
    ref = None
    for i, (title, detail, share, col) in enumerate(tiles):
        r, c_ = divmod(i, per)
        x, top = x0 + c_ * (tw + gap), H - 0.1 - r * pitch
        ax.text(x + tw / 2, top - 0.62, title, ha="center", va="center", fontsize=6.4, color=FG, weight="bold")
        y = top - 0.8 - hh
        text_tile = title in ("Transcribe", "Fill", "Export")
        ax.add_patch(Rectangle((x, y), tw, hh, fc=tint(col, 0.05) if text_tile else "white", ec=col, lw=0.9, zorder=2))
        tx = lambda t, x=x: x + 0.3 + (tw - 0.4) * t / d["dur"]            # the recording's time on a tile
        sx = lambda t, x=x: x + 0.1 + (tw - 0.2) * t / sdur                # the segment's time on a tile
        if title == "Recording":
            ref = draw_spec(ax, d["mix"], x, y, tw, hh)
        elif title == "Front":
            draw_spec(ax, d["speech"], x, y, tw, hh, ref=ref)
            xa, xb = x, x + tw * d["music_until"] / d["dur"]
            ax.add_patch(Rectangle((xa, y + hh - 0.2), xb - xa, 0.2, fc=tint(S4, 0.3), ec="none", zorder=3))
            ax.text((xa + xb) / 2, y + hh - 0.1, "music", ha="center", va="center", fontsize=4.4, color=FG, zorder=4)
            ax.plot([xb, xb], [y, y + hh], color=S4, lw=0.6, ls=(0, (2, 2)), zorder=4)
        elif title in ("Diarize", "Segment"):
            for k, name in enumerate("AB"):
                yy = y + hh - 0.5 - k * 0.4
                ax.text(x + 0.1, yy + 0.1, name, ha="left", va="center", fontsize=4.8, color=TEXT, zorder=4)
                ax.plot([tx(0), tx(d["dur"])], [yy + 0.1, yy + 0.1], color=BORDER, lw=0.5, zorder=3)
                if title == "Diarize":
                    for s, e, who in d["turns"]:
                        if who == name:
                            ax.add_patch(Rectangle((tx(s), yy), tx(e) - tx(s), 0.2, fc=spk[name], ec="none", zorder=4))
                else:
                    for sg in d["segs"]:
                        if sg["speaker"] == name:
                            on = sg is seg
                            ax.add_patch(Rectangle((tx(sg["start"]), yy), tx(sg["end"]) - tx(sg["start"]), 0.2,
                                                   fc=spk[name], ec=FG if on else "none", lw=0.9, zorder=5 if on else 4))
            for a, b in d["overlap"]:
                if title == "Diarize":
                    ax.add_patch(Rectangle((tx(a), y + hh - 1.0), tx(b) - tx(a), 0.8, fc=tint(S6, 0.25), ec="none", zorder=3))
                else:
                    ax.add_patch(Rectangle((tx(a - 0.1), y + hh - 1.0), tx(b + 0.1) - tx(a - 0.1), 0.8, fc="none",
                                           ec=S6, lw=0.5, hatch="////", zorder=3))
            a, b = d["overlap"][0]
            ax.text(tx((a + b) / 2), y + 0.16, "both talk" if title == "Diarize" else "removed", ha="center",
                    va="center", fontsize=4.4, color=S6, zorder=4)
            if title == "Segment":
                ax.text(tx((seg["start"] + seg["end"]) / 2), y + hh - 0.11, "followed from here", ha="center",
                        va="center", fontsize=4.4, color=FG, zorder=4)
        elif title == "Transcribe":
            text_card(fig, ax, x, y, tw, hh, [[w, ""] for w in d["plain"].split()], col)
        elif title == "Align":
            db = level_db(d["x"])
            t = np.arange(len(db)) * 0.01
            lo, hi = -72, db.max() + 2
            yy = y + 0.5 + (hh - 0.62) * (np.clip(db, lo, hi) - lo) / (hi - lo)
            ax.fill_between(sx(t), y + 0.5, yy, color=tint(MUTED, 0.35), lw=0, zorder=3)
            for k, w in enumerate(words):
                ax.add_patch(Rectangle((sx(w["s"]), y + 0.22), sx(w["e"]) - sx(w["s"]), 0.2, fc=tint(col, 0.55), ec="white",
                                       lw=0.3, zorder=4))
            for w, lab in ((words[0], "Wah"), (words[3], "harga"), (words[-1], "bill.")):
                ax.text((sx(w["s"]) + sx(w["e"])) / 2, y + 0.11, lab, ha="center", va="center", fontsize=4.0, color=TEXT, zorder=4)
        elif title == "Quality":
            for k, (name, vals) in enumerate((("SOTA-MOS", d["mos"]), ("DNSMOS", d["dnsmos"]))):
                yy = y + hh - 0.2 - k * 0.6
                ax.text(x + 0.1, yy, name, ha="left", va="center", fontsize=4.6, color=FG, weight="bold", zorder=4)
                for j, (ver, v) in enumerate(vals.items()):
                    y2 = yy - 0.17 - j * 0.17
                    ax.text(x + 0.1, y2, ver, ha="left", va="center", fontsize=4.2, color=TEXT, zorder=4)
                    bw = 0.62 * (v - 1) / 4
                    ax.add_patch(Rectangle((x + 1.08, y2 - 0.05), 0.62, 0.1, fc=BORDER, ec="none", zorder=3))
                    ax.add_patch(Rectangle((x + 1.08, y2 - 0.05), bw, 0.1, fc=col if j == 0 else tint(col, 0.5), ec="none", zorder=4))
                    ax.text(x + 1.75, y2, f"{v:.2f}", ha="left", va="center", fontsize=4.2, color=FG, zorder=4)
        elif title == "Tag":
            # the emotion span over its phrase, the words, the gap candidate and the frame-level laugh
            yw = y + 0.56
            for w in words:
                ax.add_patch(Rectangle((sx(w["s"]), yw), sx(w["e"]) - sx(w["s"]), 0.16, fc=tint(WORDS, 0.4), ec="white",
                                       lw=0.3, zorder=4))
            a, b = words[0]["s"], words[2]["e"]
            ax.add_patch(Rectangle((sx(a), yw + 0.24), sx(b) - sx(a), 0.09, fc=S4, ec="none", zorder=4))
            ax.text(sx(a), yw + 0.5, "surprised 0.62", ha="left", va="center", fontsize=4.4, color=FG, zorder=5)
            for (a, b), lab in ((d["breath"], "breath 0.93"), (d["laugh"], "laugh 0.99")):
                ax.add_patch(Rectangle((sx(a), yw - 0.03), sx(b) - sx(a), 0.22, fc=tint(col, 0.3), ec=col, lw=0.5, zorder=4))
                ax.text(min((sx(a) + sx(b)) / 2, x + tw - 0.42), yw - 0.24, lab, ha="center", va="center", fontsize=4.4,
                        color=FG, zorder=5)
        elif title == "Sounds":
            for k, (name, p) in enumerate(d["sounds"]):
                yy = y + hh - 0.17 - k * 0.235
                keep = p >= 0.1
                ax.text(x + 0.1, yy, name, ha="left", va="center", fontsize=4.4, color=FG if keep else MUTED, zorder=4)
                ax.add_patch(Rectangle((x + 0.95, yy - 0.06), 0.75, 0.12, fc=BORDER, ec="none", zorder=3))
                ax.add_patch(Rectangle((x + 0.95, yy - 0.06), 0.75 * p, 0.12, fc=col if keep else RULE, ec="none", zorder=4))
                ax.text(x + 1.75, yy, f"{p:.2f}", ha="left", va="center", fontsize=4.2, color=FG if keep else MUTED, zorder=4)
            xg = x + 0.95 + 0.75 * 0.1
            ax.plot([xg, xg], [y + 0.04, y + hh - 0.04], color=FG, lw=0.5, ls=(0, (2, 2)), zorder=5)
        elif title == "Fill":
            fill = {round(f["s"], 3) for f in d["fillers"]}
            text_card(fig, ax, x, y, tw, hh, [[w["w"], "new" if round(w["s"], 3) in fill else ""] for w in full], col)
        elif title == "Export":
            text_card(fig, ax, x, y, tw, hh, _tagged_words(d["tagged"]), TAG, fs=4.9)
        elif title == "Melati v1" and st:
            emo = sum(st["emotion_spans"].values()) / st["hours"]
            rows = [("fillers", st["fillers_per_hour"]), ("emotion spans", emo),
                    ("breaths", st["events_per_hour"]["breathes"]), ("laughs", st["events_per_hour"]["laughs"])]
            top_v = max(v for _, v in rows)
            for k, (name, v) in enumerate(rows):
                yy = y + hh - 0.2 - k * 0.3
                ax.text(x + 0.1, yy, name, ha="left", va="center", fontsize=4.5, color=TEXT, zorder=4)
                bw = 0.62 * v / top_v
                ax.add_patch(Rectangle((x + 1.0, yy - 0.07), bw, 0.14, fc=TAG, ec="none", zorder=3))
                ax.text(x + 1.0 + bw + 0.05, yy, f"{v:,.0f}", ha="left", va="center", fontsize=4.5, color=FG, zorder=4)
        ax.text(x + tw / 2, y - 0.3, detail, ha="center", va="center", fontsize=5.3, color=TEXT, linespacing=1.2)
        ax.text(x + tw / 2, y - 0.68, share, ha="center", va="center", fontsize=5.3, color=MUTED)
        if c_:
            ym = y + hh / 2
            arrow(ax, (x - gap + 0.03, ym), (x - 0.03, ym), lw=0.8)
    for a, b, col, name in groups:
        r = a // per
        top = H - 0.1 - r * pitch
        xa, xb = x0 + (a % per) * (tw + gap), x0 + (b % per) * (tw + gap) + tw
        ax.plot([xa, xb], [top - 0.3, top - 0.3], color=col, lw=1.0, solid_capstyle="butt")
        ax.text((xa + xb) / 2, top - 0.14, name, ha="center", va="center", fontsize=5.6, color=TEXT)
    save(fig, "fig_pipeline.png")


# ---- segmentation, on the example ------------------------------------------------------------------------------------
def fig_segment():
    """The made-up recording through melati.stage_seg.segment: the turns it is given, the voice activity, what it returns."""
    from melati import stage_seg as SG
    d = demo()
    spk = {"A": S1, "B": S2}
    W, H = 14.0, 4.5
    fig, ax = canvas(7.0, H / 2, W, H)
    xa, xb = 2.55, 13.8
    tx = lambda t: xa + (xb - xa) * t / d["dur"]
    lab = lambda y, title, sub: (ax.text(xa - 0.2, y + 0.08, title, ha="right", va="center", fontsize=5.8, color=FG, weight="bold"),
                                 ax.text(xa - 0.2, y - 0.16, sub, ha="right", va="center", fontsize=5.0, color=MUTED))
    # the diarizer's turns
    yt = 3.6
    lab(yt + 0.05, "Turns", "from the diarizer")
    for k, name in enumerate("AB"):
        yy = yt + 0.2 - k * 0.36
        ax.plot([xa, xb], [yy + 0.12, yy + 0.12], color=BORDER, lw=0.5, zorder=1)
        ax.text(xa - 0.02, yy + 0.12, name, ha="right", va="center", fontsize=5.0, color=TEXT)
        for s0, e0, who in d["turns"]:
            if who == name:
                ax.add_patch(Rectangle((tx(s0), yy), tx(e0) - tx(s0), 0.24, fc=spk[name], ec="none", zorder=3))
    # voice activity
    yv, hv = 2.25, 0.62
    lab(yv + 0.3, "Voice activity", "probability, and its islands")
    t = np.arange(len(d["probs"])) * d["hop"]
    ax.fill_between(tx(t), yv, yv + hv * d["probs"], color=tint(MUTED, 0.32), lw=0, zorder=2)
    ax.plot(tx(t), yv + hv * d["probs"], color=MUTED, lw=0.4, zorder=3)
    for s0, e0 in d["islands"]:
        ax.add_patch(Rectangle((tx(s0), yv - 0.13), tx(e0) - tx(s0), 0.07, fc=TEXT, ec="none", zorder=3))
    # segments
    ys = 1.05
    lab(ys + 0.05, "Segments", "what the stage returns")
    for k, name in enumerate("AB"):
        yy = ys + 0.2 - k * 0.36
        ax.plot([xa, xb], [yy + 0.12, yy + 0.12], color=BORDER, lw=0.5, zorder=1)
        ax.text(xa - 0.02, yy + 0.12, name, ha="right", va="center", fontsize=5.0, color=TEXT)
        for sg in d["segs"]:
            if sg["speaker"] != name:
                continue
            ax.add_patch(Rectangle((tx(sg["start"]), yy), tx(sg["end"]) - tx(sg["start"]), 0.24, fc=tint(spk[name], 0.35),
                                   ec="none", zorder=3))
            ax.add_patch(Rectangle((tx(sg["speech_start"]), yy), tx(sg["speech_end"]) - tx(sg["speech_start"]), 0.24,
                                   fc=spk[name], ec="none", zorder=4))
    # the overlap, removed with its margin from both speakers
    for a0, b0 in d["overlap"]:
        ax.add_patch(Rectangle((tx(a0), ys - 0.3), tx(b0) - tx(a0), yt + 0.55 - (ys - 0.3), fc=tint(S6, 0.13), ec="none", zorder=0))
        ax.add_patch(Rectangle((tx(a0 - SG.OVERLAP_MARGIN), ys - 0.22), tx(b0 + SG.OVERLAP_MARGIN) - tx(a0 - SG.OVERLAP_MARGIN), 0.74,
                               fc="none", ec=S6, lw=0.5, hatch="/////", zorder=5))
        ax.text(tx((a0 + b0) / 2), yt + 0.72, "both talk", ha="center", va="center", fontsize=5.0, color=S6)
        ax.text(tx((a0 + b0) / 2), ys - 0.42, f"removed from both,\nwith {SG.OVERLAP_MARGIN:g} s each side", ha="center", va="top",
                fontsize=5.0, color=S6, linespacing=1.15)
    # notes: a cut in a pause, padding, an edge moved back
    seg = d["seg"]
    k = d["segs"].index(seg)
    prev = d["segs"][k - 1]
    xm = tx((prev["end"] + seg["start"]) / 2)
    ax.plot([xm, xm], [ys - 0.22, yv + hv + 0.08], color=FG, lw=0.6, ls=(0, (2, 2)), zorder=6)
    ax.text(xm, ys - 0.42, "a cut falls\nin a pause", ha="center", va="top", fontsize=5.0, color=FG, linespacing=1.15)
    ax.text(tx((seg["start"] + seg["end"]) / 2), ys - 0.42,
            f"padding: {SG.PAD_LEAD_S:g} s before the first sound,\n{SG.PAD_TAIL_S:g} s after the last", ha="center", va="top",
            fontsize=5.0, color=TEXT, linespacing=1.15)
    moved = [sg for sg in d["segs"] if sg["end_backed_off"] or sg["start_backed_off"]]
    for sg in moved:
        e = sg["speech_end"] if sg["end_backed_off"] else sg["speech_start"]
        yy = ys + 0.2 - "AB".index(sg["speaker"]) * 0.36
        ax.plot([tx(e)], [yy + 0.34], marker="v", ms=3.2, color=FG, zorder=7)
    if moved:
        xn = tx(17.2)
        ax.plot([xn - 0.12], [ys - 0.5], marker="v", ms=3.2, color=FG, zorder=7)
        ax.text(xn, ys - 0.42, "an edge the removal cut moves\nto the least speech-like frame", ha="left", va="top",
                fontsize=5.0, color=FG, linespacing=1.15)
    # what is left of a turn beside the overlap, when it is under the stage's shortest segment: dropped
    for a0, b0 in d["overlap"]:
        for ts, te, name in d["turns"]:
            for ps, pe in ((ts, a0 - SG.OVERLAP_MARGIN), (b0 + SG.OVERLAP_MARGIN, te)):
                if not (ts < b0 and te > a0) or pe - ps <= 0.2 or pe - ps >= SG.MIN_S:
                    continue
                if any(sg["speaker"] == name and sg["start"] < pe and sg["end"] > ps for sg in d["segs"]):
                    continue
                yy = ys + 0.2 - "AB".index(name) * 0.36
                ax.add_patch(Rectangle((tx(ps), yy), tx(pe) - tx(ps), 0.24, fc="none", ec=MUTED, lw=0.6, ls=(0, (2, 1.5)), zorder=6))
                ax.text(tx(pe) + 0.1, yy + 0.12, f"under {SG.MIN_S:g} s is left: dropped", ha="left", va="center", fontsize=4.8,
                        color=TEXT)
    # time axis
    for sec in range(0, int(d["dur"]) + 1, 2):
        ax.text(tx(sec), 3.6 + 1.0 - 0.02, f"{sec} s", ha="center", va="top", fontsize=4.8, color=MUTED)
    save(fig, "fig_segment.png")


# ---- a conversation row -----------------------------------------------------------------------------------------------
def demo_conversation():
    """The made-up recording through melati.conversation: its segments as released rows, the speech no segment holds,
    and the conversation row. The transcripts and word times of the rows and of the piece are the recording's own
    script, standing in for the ASR model and the aligner. -> (rows, pieces, the row, its span)."""
    from melati import conversation as C
    from melati import stage_export as SE
    from melati import tags
    d = demo()
    pad = SE.DEFAULTS["edge_pad_s"]
    rows = []
    for sg in d["segs"]:
        if sg is d["seg"]:                           # the segment the other figures follow, with its tags
            ann, first, last = d["ann"], min(w.start for w in d["ann"].words), max(
                max(w.end for w in d["ann"].words), max(e.end for e in d["ann"].events))
            a = max(0.0, first - pad)
            ann = tags.Annotation(
                words=[tags.Word(w.text, w.start - a, w.end - a, w.conf, w.filler) for w in ann.words],
                events=[tags.Event(e.kind, e.start - a, e.end - a, e.conf, e.source) for e in ann.events],
                emotion=list(ann.emotion))
            start, end = sg["start"] + a, sg["start"] + last + pad
        else:
            ws = [w for w in d["spoken"] if w["who"] == sg["speaker"]
                  and sg["speech_start"] - 0.05 <= (w["s"] + w["e"]) / 2 <= sg["speech_end"] + 0.05]
            start, end = ws[0]["s"] - pad, ws[-1]["e"] + pad
            ann = tags.Annotation(words=[tags.Word(w["w"], w["s"] - start, w["e"] - start) for w in ws])
        rows.append({"id": sg["seg"], "recording": "demo", "speaker": f"demo_{sg['speaker']}", "start": round(start, 3),
                     "end": round(end, 3), "duration": round(end - start, 3), "language": "ms", "mos": 3.4,
                     "annotation": json.dumps(ann.to_json()), "audio_version": "mix", "align_score": 0.9})
    pcs = C.pieces("demo", d["islands"], d["segs"], d["turns"], d["dur"])
    for p in pcs:                                    # each piece transcribed and aligned alone: stand-in
        ws = [w for w in d["spoken"] if p["s"] <= (w["s"] + w["e"]) / 2 <= p["e"]]
        p.update(text=" ".join(w["w"] for w in ws), language="ms", detected_language="ms", score=0.9,
                 words=[{"w": w["w"], "s": w["s"] - p["clip"][0], "e": w["e"] - p["clip"][0], "c": 0.9} for w in ws])
    cfg = dict(SE.DEFAULTS, conv_min_s=0.0)          # the recording is 20 s: a real row is at least that long
    built = C.rows("demo", rows, d["segs"], {"pieces": pcs, "between": []}, d["turns"], cfg)
    assert len(built) == 1, len(built)
    return rows, pcs, built[0][0], built[0][1]


def fig_conversation():
    """A conversation row of the made-up recording: the segment rows, the speech between them, and the row's text."""
    import re
    from melati import conversation as C
    from melati import stage_export as SE
    d = demo()
    rows, pcs, row, (t0, t1) = demo_conversation()
    ann = json.loads(row["annotation"])
    spk, tok = {"A": S1, "B": S2}, [S1, S2]
    W, H = 14.0, 5.95
    fig, ax = canvas(7.0, H / 2, W, H)
    xa, xb = 2.55, 13.8
    tx = lambda t: xa + (xb - xa) * t / d["dur"]
    lab = lambda y, title, sub: (ax.text(xa - 0.2, y + 0.08, title, ha="right", va="center", fontsize=5.8, color=FG, weight="bold"),
                                 ax.text(xa - 0.2, y - 0.16, sub, ha="right", va="center", fontsize=5.0, color=MUTED))
    for sec in range(0, int(d["dur"]) + 1, 2):
        ax.text(tx(sec), H - 0.12, f"{sec} s", ha="center", va="top", fontsize=4.8, color=MUTED)
    # 1. the segment rows, one speaker each
    y1 = 4.85
    lab(y1 + 0.05, "Segment rows", "one speaker, cut at pauses")
    for k, name in enumerate("AB"):
        yy = y1 + 0.2 - k * 0.36
        ax.plot([xa, xb], [yy + 0.12, yy + 0.12], color=BORDER, lw=0.5, zorder=1)
        ax.text(xa - 0.02, yy + 0.12, name, ha="right", va="center", fontsize=5.0, color=TEXT)
        for r in rows:
            if r["speaker"].endswith(name):
                ax.add_patch(Rectangle((tx(r["start"]), yy), tx(r["end"]) - tx(r["start"]), 0.24, fc=spk[name], ec="none", zorder=3))
    # 2. the speech no segment holds, transcribed alone and given out word by word
    y2 = 3.7
    lab(y2 + 0.05, "Speech in no segment", "transcribed alone")
    ax.plot([xa, xb], [y2 + 0.12, y2 + 0.12], color=BORDER, lw=0.5, zorder=1)
    items = [it for p in pcs for it in C.runs_of(p, d["turns"], SE.DEFAULTS["edge_pad_s"])]
    for it in items:
        col = spk[it["speaker"]]
        ax.add_patch(Rectangle((tx(it["s"]), y2), tx(it["e"]) - tx(it["s"]), 0.24, fc=tint(col, 0.55), ec=col, lw=0.6,
                               hatch="/////" if it["kind"] == "overlap" else None, zorder=3))
        both = it["kind"] == "overlap"
        ax.text(tx((it["s"] + it["e"]) / 2), y2 - 0.1 if both else y2 + 0.34, "both talk: overlap" if both
                else f"{it['speaker']} alone", ha="center", va="top" if both else "bottom", fontsize=4.8,
                color=S6 if both else TEXT)
    for p in pcs:
        ax.text(tx(p["s"]) - 0.1, y2 + 0.12, f"{p['e'] - p['s']:.1f} s the segments left out", ha="right", va="center",
                fontsize=4.8, color=TEXT)
    # 3. the conversation row: the recording as it ran, a block a turn
    y3 = 2.5
    lab(y3 + 0.05, "Conversation row", "one stretch, every speaker")
    ax.add_patch(Rectangle((tx(t0), y3 - 0.06), tx(t1) - tx(t0), 0.36, fc="#ffffff", ec=FG, lw=0.7, zorder=2))
    for t in ann["turns"]:
        a, b = t0 + t["start"], t0 + t["end"]
        ax.add_patch(Rectangle((tx(a), y3), tx(b) - tx(a), 0.24, fc=tint(tok[t["speaker"] % 2], 0.7), ec="none", zorder=3))
        ax.text(tx((a + b) / 2), y3 + 0.12, f"speaker {t['speaker']}", ha="center", va="center", fontsize=4.6, color="#ffffff",
                weight="bold", zorder=4)
    for e in ann["events"]:
        if e["kind"] == "pause":
            a, b = t0 + e["start"], t0 + e["end"]
            ax.add_patch(Rectangle((tx(a), y3), tx(b) - tx(a), 0.24, fc="#ffffff", ec="none", zorder=4))
            ax.text(tx((a + b) / 2), y3 + 0.12, f"{b - a:.1f} s", ha="center", va="center", fontsize=4.6, color=TEXT, zorder=5)
            ax.text(tx((a + b) / 2), y3 - 0.16, "a pause, kept", ha="center", va="top", fontsize=4.8, color=TEXT)
    ax.text(tx(t1), y3 - 0.16, f"{t1 - t0:.1f} s of audio", ha="right", va="top", fontsize=4.8, color=TEXT)
    for x0 in (tx(t0), tx(t1)):                      # the stretch, down from the rows
        ax.plot([x0, x0], [y3 + 0.3, y1 + 0.5], color=RULE, lw=0.5, ls=(0, (2, 2)), zorder=0)
    # 4. its text, a line a turn
    lines = row["tagged_text"].split("\n")
    ytop, lh = 1.85, 0.36
    ax.text(xa - 0.2, ytop - 0.1, "Its text", ha="right", va="center", fontsize=5.8, color=FG, weight="bold")
    ax.text(xa - 0.2, ytop - 0.34, "a line a turn", ha="right", va="center", fontsize=5.0, color=MUTED)
    y = ytop
    for line, t in zip(lines, ann["turns"]):
        head, body = line.split("|>", 1)
        words = [[head + "|>", "tag", False]]
        for w in body.split(" "):
            parts = [q for q in re.split(r"(</?[a-z ]+>|\[[a-z ]+\])", w) if q]
            words += [[q, "tag" if q[0] in "[<" else "", k > 0] for k, q in enumerate(parts)]
        words[1][2] = True
        rows_needed = 2 if len(line) > 165 else 1
        hh = lh * rows_needed + 0.08
        text_card(fig, ax, xa - 0.05, y - hh, xb - xa + 0.1, hh, words, tok[t["speaker"] % 2], fs=5.0, pad=0.06)
        y -= hh
    save(fig, "fig_conversation.png")


# ---- the gaps between words ------------------------------------------------------------------------------------------
def fig_gaps():
    """The followed segment's level, its aligned words, and what the two gap rules find between them."""
    from melati import nv_gaps as NG
    from melati.plotstyle import frame, legend_below
    d = demo()
    db = level_db(d["x"])
    t = np.arange(len(db)) * 0.01
    inside = np.zeros(len(db), bool)
    for w in d["words"]:
        inside[int(w["s"] / 0.01):int(w["e"] / 0.01) + 1] = True
    speech, floor = float(np.median(db[inside])), float(np.percentile(db, 10))     # as melati.nv_gaps.candidates
    thr = max(floor + NG.FLOOR_DB, speech + NG.REL_DB)
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    frame(ax, "time in the segment (s)", "level of 10 ms frames (dB)", axis="y")
    ax.plot(t, db, color=TEXT, lw=0.7, zorder=3)
    top = speech + 16
    for w in d["words"]:
        ax.add_patch(Rectangle((w["s"], top - 5.5), w["e"] - w["s"], 5.5, fc=tint(S8, 0.5), ec="white", lw=0.4, zorder=3))
        ax.text((w["s"] + w["e"]) / 2, top - 2.75, w["w"].strip(".,"), ha="center", va="center", fontsize=5.4, color=FG, zorder=4)
    ax.axhline(thr, color=S5, lw=0.9, ls="--", zorder=2,
               label=f"candidate level: the higher of noise floor + {NG.FLOOR_DB:g} dB and speech {NG.REL_DB:g} dB")
    ax.axhline(speech - 18, color=S4, lw=0.9, ls="--", zorder=2, label="voiced level: speech -18 dB")
    notes = {"breath": "candidate\ngap head: breath", "erm": "candidate, and voiced\ntranscribed alone: \"erm\"",
             "laugh": "candidate, and voiced\nframe head: a laugh"}
    for c in d["cands"]:
        which = next(k for k in ("breath", "erm", "laugh") if c["s"] < d[k][1] and c["e"] > d[k][0])
        ax.axvspan(c["s"], c["e"], color=S5, alpha=0.13, lw=0, zorder=1)
        ax.text((c["s"] + c["e"]) / 2, floor - 3.5, notes[which], ha="center", va="top", fontsize=5.8, color=FG, linespacing=1.2)
    for g in d["voiced"]:
        ax.plot([g["s"], g["e"]], [speech - 18 - 2.5] * 2, color=S4, lw=2.0, solid_capstyle="butt", zorder=4)
    ax.set_ylim(floor - 16, top + 1)
    ax.set_xlim(0, t[-1])
    legend_below(ax, ncol=2, pad=0.3)
    save(fig, "fig_gapmethod.png")


# ---- the non-verbal heads --------------------------------------------------------------------------------------------
def _frame_probs(d, fps):
    """Stand-ins for the frame head's four outputs on the followed segment, from how the example was made."""
    n = int(np.ceil(len(d["x"]) / SR * fps))
    t = (np.arange(n) + 0.5) / fps
    rng = np.random.default_rng(3)
    on = lambda ivs: np.clip(sum(((t >= a) & (t <= b)).astype(float) for a, b in ivs), 0, 1)
    sp = on([(w["s"], w["e"]) for w in d["full"]])
    p = {"laugh": 0.99 * on([d["laugh"]]), "cough": np.zeros(n), "other": 0.8 * on([d["breath"]]), "speech": 0.97 * sp}
    return t, {k: np.clip(v + 0.03 * rng.random(n), 0, 1) for k, v in p.items()}


def fig_nv_model():
    """The two non-verbal heads on one frozen encoder, drawn over the followed segment: the frame head time-aligned with
    the audio, the gap head on one candidate cut out of it."""
    import inspect
    from melati import nv_frames as NF
    from melati import nv_gaps as NG
    from melati import ser
    d = demo()
    cfg = J("dataset/export_config.json") or {}
    fh = {k: v.default for k, v in inspect.signature(NF.frame_head).parameters.items()}
    gh = {k: v.default for k, v in inspect.signature(ser.head_module).parameters.items()}
    head = J("nonverbal/head_whisper_rel4.json") or {}
    mix = head.get("layer_mix") or []
    n_layers, width = (head.get("features") or [33, 1280])[:2]
    thr_f, thr_g = cfg.get("nv_frame_thresholds", {}), cfg.get("nv_thresholds", {}).get("heads", {})
    W, H = 14.0, 9.6
    fig, ax = canvas(7.0, H / 2, W, H)
    xa, xb = 2.75, 9.25
    sdur = len(d["x"]) / SR
    tx = lambda t: xa + (xb - xa) * t / sdur

    def lab(y, title, sub=""):
        ax.text(xa - 0.2, y + (0.11 if sub else 0), title, ha="right", va="center", fontsize=5.8, color=FG, weight="bold")
        if sub:
            ax.text(xa - 0.2, y - 0.14, sub, ha="right", va="center", fontsize=4.9, color=TEXT)

    # the segment: waveform, words, log-mel
    y0 = 1.0
    wave = d["x"][:: 40]
    tt = np.arange(len(wave)) * 40 / SR
    ax.plot(tx(tt), y0 + 0.3 * wave / np.abs(wave).max(), color=MUTED, lw=0.35, zorder=2)
    lab(y0, "Segment", "16 kHz")
    for w in d["words"]:
        ax.text(tx((w["s"] + w["e"]) / 2), y0 - 0.38, w["w"].strip(".,"), ha="center", va="center", fontsize=4.2, color=TEXT)
    for (a, b), name in ((d["breath"], "a breath"), (d["erm"], "\"erm\""), (d["laugh"], "a laugh")):
        ax.text(tx((a + b) / 2), y0 - 0.38, name, ha="center", va="center", fontsize=4.2, color=S5, style="italic")
    ym = 1.55
    draw_spec(ax, d["x"], xa, ym, xb - xa, 0.6)
    lab(ym + 0.3, "Log-mel", "128 bins, 100 frames/s")
    # the frozen encoder: the layers the frame head reads
    ye = 2.45
    for k, layer in enumerate(NF.LAYERS):
        yy = ye + k * 0.2
        ax.add_patch(Rectangle((xa, yy), xb - xa, 0.15, fc=tint(S1, 0.18 + 0.05 * k), ec="none", zorder=2))
        ax.text(xb + 0.08, yy + 0.075, f"{layer}", ha="left", va="center", fontsize=4.2, color=MUTED)
    ax.text(xb + 0.08, ye + len(NF.LAYERS) * 0.2 + 0.06, "layer", ha="left", va="center", fontsize=4.2, color=MUTED)
    lab(ye + 0.9, "Whisper-large-v3 encoder", f"frozen; {n_layers - 1} layers, width {width},")
    ax.text(xa - 0.2, ye + 0.9 - 0.36, "50 frames/s; every 4th is read", ha="right", va="center", fontsize=4.9, color=TEXT)
    for yy in (ym + 0.6, ym - 0.08):
        arrow(ax, ((xa + xb) / 2, yy + 0.02), ((xa + xb) / 2, yy + 0.22 if yy > ym else yy + 0.1), lw=0.6, scale=5)
    # frame head, time-aligned
    fps = NF.FPS
    t, P = _frame_probs(d, fps)
    n = len(t)
    cw = (xb - xa) / (sdur * fps)
    yf = ye + len(NF.LAYERS) * 0.2 + 0.85
    panel(ax, 0.1, yf - 0.5, xb + 1.0 - 0.1, H - 0.1 - (yf - 0.5))
    ax.text(0.3, H - 0.38, "Frame head", ha="left", va="center", fontsize=6.6, color=FG, weight="bold")
    ax.text(1.95, H - 0.38, "laughs and coughs, over speech too", ha="left", va="center", fontsize=5.4, color=MUTED)
    arrow(ax, ((xa + xb) / 2, yf - 0.78), ((xa + xb) / 2, yf + 0.06), lw=0.6, scale=5)
    rows = [("Mix of the layers", f"mean of five frames: {fps} a second;\nsoftmax weights over {len(NF.LAYERS)} layers", S1)]
    rows += [(f"Convolution, dilation {dl}", "", S2) for dl in fh["dilations"]]
    yrow = []
    for k, (title, sub, col) in enumerate(rows):
        yy = yf + 0.12 + k * 0.42 + (0.1 if k else 0)
        yrow.append(yy)
        for i in range(n):
            ax.add_patch(Rectangle((xa + i * cw + 0.008, yy), cw - 0.016, 0.2, fc=tint(col, 0.3 + 0.1 * k), ec="none", zorder=2))
        if k == 0:
            lab(yy + 0.1, title, "")
            ax.text(xa - 0.2, yy - 0.12, f"5 frames averaged: {fps} a second,", ha="right", va="center", fontsize=4.9, color=TEXT)
            ax.text(xa - 0.2, yy - 0.34, f"LayerNorm, linear to {fh['hidden']}", ha="right", va="center", fontsize=4.9, color=TEXT)
    ax.text(xa - 0.2, (yrow[1] + yrow[-1]) / 2 + 0.2, "Dilated convolutions", ha="right", va="center", fontsize=5.8, color=FG,
            weight="bold")
    ax.text(xa - 0.2, (yrow[1] + yrow[-1]) / 2 - 0.05, f"{len(fh['dilations'])} residual blocks, kernel {fh['k']},", ha="right",
            va="center", fontsize=4.9, color=TEXT)
    ax.text(xa - 0.2, (yrow[1] + yrow[-1]) / 2 - 0.27, "dilation " + ", ".join(str(v) for v in fh["dilations"]), ha="right",
            va="center", fontsize=4.9, color=TEXT)
    # what one output frame reads: the kernel's taps, wider with each block
    c0 = int(np.argmin(np.abs(t - (d["laugh"][0] + d["laugh"][1]) / 2))) - 1
    lo = hi = c0
    for k, dl in enumerate(fh["dilations"]):
        ysrc, ydst = yrow[k] + 0.2, yrow[k + 1]
        for j in range(-(fh["k"] // 2), fh["k"] // 2 + 1):
            i = c0 + j * dl
            if 0 <= i < n:
                ax.plot([xa + (i + 0.5) * cw, xa + (c0 + 0.5) * cw], [ysrc, ydst], color=S2, lw=0.35, zorder=3)
                lo, hi = min(lo, i), max(hi, i)
        ax.add_patch(Rectangle((xa + c0 * cw + 0.008, ydst), cw - 0.016, 0.2, fc=S2, ec="none", zorder=4))
    reach = sum((fh["k"] - 1) * dl for dl in fh["dilations"]) / fps
    ax.text(xa + (c0 + 0.5) * cw - 0.25, yrow[-1] + 0.33, f"one frame reads {reach:g} s of context", ha="right", va="center",
            fontsize=4.8, color=S2)
    # the four outputs, every 0.1 s
    yo = yrow[-1] + 0.62
    names = {"laugh": "laugh", "cough": "cough", "other": "other vocal sound", "speech": "speech"}
    for k, c in enumerate(reversed(NF.CLASSES)):
        yy = yo + k * 0.22
        ax.text(xa - 0.2, yy + 0.09, names[c], ha="right", va="center", fontsize=4.9, color=TEXT)
        for i in range(n):
            ax.add_patch(Rectangle((xa + i * cw + 0.008, yy), cw - 0.016, 0.18, fc=tint(S5, 0.06 + 0.94 * P[c][i]), ec="none", zorder=2))
    ytop = yo + len(NF.CLASSES) * 0.22
    ax.text(xb + 0.08, yo + 0.4, "one sigmoid\na class,\nevery 0.1 s", ha="left", va="center", fontsize=4.5, color=MUTED, linespacing=1.15)
    ev = NF.events(P["laugh"], thr_f.get("laugh", 0.97))
    for a, b, _ in ev:
        x1, x2 = xa + a * cw, xa + b * cw
        ax.plot([x1, x1, x2, x2], [ytop + 0.05, ytop + 0.16, ytop + 0.16, ytop + 0.05], color=S5, lw=0.8, zorder=4)
        ax.text((x1 + x2) / 2, ytop + 0.33, f"[laughs]  {a / fps:.1f} to {b / fps:.1f} s", ha="center", va="center", fontsize=5.4,
                color=FG, weight="bold")
    ax.text(xa, ytop + 0.56, f"an event: frames at {thr_f.get('laugh', 0.97):g} or more (a cough: {thr_f.get('cough', 0.999):g}), "
            "two or more, joined across two", ha="left", va="center", fontsize=4.9, color=TEXT)
    # gap head, on one candidate
    gx, gw = 10.6, 3.1
    panel(ax, gx - 0.2, 0.12, gw + 0.4, H - 0.22)
    ax.text(gx, H - 0.38, "Gap head", ha="left", va="center", fontsize=6.6, color=FG, weight="bold")
    ax.text(gx + 1.3, H - 0.38, "breaths", ha="left", va="center", fontsize=5.4, color=MUTED)
    c = next(c for c in d["cands"] if c["s"] < d["breath"][1] and c["e"] > d["breath"][0])
    clip = NG.clip_of(d["x"], c)
    yy = 0.72
    ct = np.arange(len(clip)) / SR
    cx = lambda v: gx + gw * v / ct[-1]
    ax.add_patch(Rectangle((cx(NG.PAD_S), yy - 0.3), cx(ct[-1] - NG.PAD_S) - cx(NG.PAD_S), 0.6, fc=tint(S5, 0.13), ec="none", zorder=1))
    ax.plot(cx(ct), yy + 0.26 * clip / (np.abs(clip).max() + 1e-9), color=MUTED, lw=0.35, zorder=2)
    ax.text(gx + gw / 2, yy + 0.48, f"a candidate, cut out, {NG.PAD_S:g} s of silence each side", ha="center", va="center", fontsize=4.8,
            color=TEXT)
    yl = y0 - 0.62
    ax.plot([tx(c["s"]), tx(c["e"])], [yl, yl], color=S5, lw=1.4, solid_capstyle="butt", zorder=4)
    ax.plot([tx(c["e"]), gx - 0.45, gx - 0.45], [yl, yl, yy], color=S5, lw=0.6, ls=(0, (3, 2)), zorder=5)
    arrow(ax, (gx - 0.45, yy), (gx - 0.03, yy), col=S5, lw=0.6, scale=5, z=5)
    ax.text(tx(c["e"]) + 0.15, yl - 0.16, "sound in a gap between two words, over the candidate level: a candidate", ha="left",
            va="center", fontsize=4.7, color=S5)
    steps_y = 1.6
    chip(ax, gx, steps_y, gw, 0.34, "the same frozen encoder", S1, fs=5.0)
    arrow(ax, (gx + gw / 2, yy + 0.6), (gx + gw / 2, steps_y - 0.02), lw=0.6, scale=5)
    # the learned mix over every layer: real weights
    ymix = steps_y + 0.85
    if mix:
        bw = gw / len(mix)
        top = max(mix)
        for i, v in enumerate(mix):
            ax.add_patch(Rectangle((gx + i * bw + 0.012, ymix), bw - 0.024, 1.3 * v / top, fc=S1, ec="none", zorder=3))
        ax.plot([gx, gx + gw], [ymix, ymix], color=RULE, lw=0.5)
        ax.text(gx, ymix - 0.13, "input", ha="left", va="center", fontsize=4.3, color=MUTED)
        ax.text(gx + gw, ymix - 0.13, f"layer {len(mix) - 1}", ha="right", va="center", fontsize=4.3, color=MUTED)
        ax.text(gx + gw / 2, ymix + 1.55, f"learned weights over its {len(mix)} outputs", ha="center", va="center", fontsize=4.8, color=TEXT)
    arrow(ax, (gx + gw / 2, steps_y + 0.36), (gx + gw / 2, ymix - 0.26), lw=0.6, scale=5)
    ych = ymix + 2.1
    for k, txt in enumerate(("mean over the clip's frames", f"LayerNorm, linear to {gh['hidden']}, GELU", f"linear to {len(NG.HEAD_LABELS)} classes, softmax")):
        chip(ax, gx, ych + k * 0.56, gw, 0.34, txt, S8, fs=5.0)
        arrow(ax, (gx + gw / 2, ych + k * 0.56 - 0.2), (gx + gw / 2, ych + k * 0.56 - 0.02), lw=0.6, scale=5)
    # its answer for this candidate: stand-in probabilities, the real threshold
    probs = {"breath": 0.93, "other": 0.03, "noise": 0.02, "speech": 0.01, "filler": 0.01}
    yb = ych + 3 * 0.56 + 0.3
    arrow(ax, (gx + gw / 2, yb - 0.26), (gx + gw / 2, yb - 0.1), lw=0.6, scale=5)
    shown = [k for k in NG.HEAD_LABELS if k in probs] + ["..."]
    for k, name in enumerate(reversed(shown)):
        yy2 = yb + k * 0.26
        ax.text(gx + 0.62, yy2 + 0.08, name if name != "..." else f"{len(NG.HEAD_LABELS) - len(probs)} more", ha="right",
                va="center", fontsize=4.6, color=TEXT if name != "..." else MUTED)
        if name != "...":
            ax.add_patch(Rectangle((gx + 0.72, yy2), 1.9, 0.16, fc=BORDER, ec="none", zorder=2))
            ax.add_patch(Rectangle((gx + 0.72, yy2), 1.9 * probs[name], 0.16, fc=S5 if name == "breath" else RULE, ec="none", zorder=3))
            ax.text(gx + 2.68, yy2 + 0.08, f"{probs[name]:.2f}", ha="left", va="center", fontsize=4.4, color=FG)
    ybt = yb + len(shown) * 0.26
    if thr_g.get("breath"):
        xt = gx + 0.72 + 1.9 * thr_g["breath"]
        ax.plot([xt, xt], [yb - 0.04, ybt - 0.04], color=FG, lw=0.6, ls=(0, (2, 2)), zorder=4)
        ax.text(xt, ybt + 0.08, f"tagged at {thr_g['breath']:g} or more", ha="center", va="center", fontsize=4.5, color=FG)
    ax.text(gx + gw / 2, ybt + 0.45, "[breathes]", ha="center", va="center", fontsize=5.4, color=FG, weight="bold")
    save(fig, "fig_nv_model.png")


# ---- the emotion tagger ----------------------------------------------------------------------------------------------
EMO_ROWS = [("whisper", "Whisper-large-v3"), ("whisper_ft", "our Whisper merge"), ("w2vbert", "w2v-BERT 2.0"),
            ("wavlm", "WavLM-large"), ("e2v", "emotion2vec+ features")]
EMO_OWN = [("meralion", "MERaLiON-SER"), ("e2v", "emotion2vec+ large")]
EMO_ALL = "whisper + whisper_ft + w2vbert + wavlm + e2v + meralion + e2v"


def fig_emo_model():
    """The emotion tagger on one phrase of the example: five heads on frozen encoders (their learned layer weights from
    the result files), two released classifiers, the mean of the seven, and each label's threshold."""
    import inspect
    from melati import ser
    d = demo()
    labels = list(ser.LABELS)
    hid = inspect.signature(ser.head_module).parameters["hidden"].default
    ens = ((J("emotion/ensemble_all.json") or {}).get("results") or {}).get(EMO_ALL) or {}
    thr = {k: v["threshold"] for k, v in (ens.get("thresholds") or {}).items() if v}
    cur = J("emotion/current.json") or {}
    W, H = 14.0, 6.3
    fig, ax = canvas(7.0, H / 2, W, H)
    # the phrase
    w = d["words"][:3]
    a, b = w[0]["s"] - 0.12, w[-1]["e"] + 0.12
    x = d["x"][int(a * SR):int(b * SR)]
    px, pw = 0.15, 2.3
    ym = H / 2 - 0.2
    ax.text(px + pw / 2, ym + 1.25, "One phrase", ha="center", va="center", fontsize=6.4, color=FG, weight="bold")
    ax.text(px + pw / 2, ym + 0.98, "the words between two pauses", ha="center", va="center", fontsize=5.0, color=TEXT)
    ax.add_patch(Rectangle((px, ym - 0.75), pw, 1.5, fc="white", ec=S4, lw=0.9, zorder=1))
    draw_spec(ax, x, px + 0.03, ym - 0.05, pw - 0.06, 0.77)
    tt = np.arange(len(x[::20])) * 20 / SR
    ax.plot(px + 0.03 + (pw - 0.06) * tt / tt[-1], ym - 0.4 + 0.26 * x[::20] / np.abs(x).max(), color=MUTED, lw=0.35, zorder=3)
    for k in w:
        ax.text(px + 0.03 + (pw - 0.06) * ((k["s"] + k["e"]) / 2 - a) / (b - a), ym - 0.9, k["w"], ha="center", va="center",
                fontsize=4.8, color=TEXT)
    # seven rows
    rng = np.random.default_rng(11)
    base = np.array([0.24, 0.06, 0.02, 0.03, 0.58, 0.05, 0.02])             # stand-ins: what each model answers
    rows = [(k, name, True) for k, name in EMO_ROWS] + [(k, name, False) for k, name in EMO_OWN]
    x_name, x_strip, w_strip, x_head, x_bars = 2.95, 5.05, 2.3, 7.5, 8.85
    top = H - 0.95
    pitch = 0.74
    ax.text(x_name, H - 0.3, "Seven models", ha="left", va="center", fontsize=6.4, color=FG, weight="bold")
    ax.text(x_strip, H - 0.3, "the weight each layer gets, learned", ha="left", va="center", fontsize=5.0, color=TEXT)
    ax.text(x_bars + 0.55, H - 0.3, "seven probabilities", ha="center", va="center", fontsize=5.0, color=TEXT)
    ax.text(x_bars + 1.45, H - 0.3, "UAR", ha="center", va="center", fontsize=5.0, color=TEXT)
    allp = []
    for i, (key, name, ours) in enumerate(rows):
        y = top - i * pitch
        col = S1 if ours else S5
        ax.text(x_name, y + 0.13, name, ha="left", va="center", fontsize=5.6, color=FG, weight="bold")
        arrow(ax, (px + pw + 0.05, ym + (0.5 - i / (len(rows) - 1)) * 1.2), (x_name - 0.08, y + 0.05), lw=0.4, scale=4, col=RULE)
        if ours:
            r = J(f"emotion/probe_{key}.json") or {}
            mix = r.get("layer_mix") or [1.0]
            ax.text(x_name, y - 0.13, f"frozen; {r.get('layers', len(mix))} outputs, width {r.get('dim', '')}" if len(mix) > 1
                    else f"frozen; one vector, width {r.get('dim', '')}", ha="left", va="center", fontsize=4.7, color=TEXT)
            cw = w_strip / max(len(mix), 12)
            mx = max(mix)
            for j, v in enumerate(mix):
                ax.add_patch(Rectangle((x_strip + j * cw + 0.008, y - 0.14), cw - 0.016, 0.32,
                                       fc=tint(col, 0.12 + 0.88 * (v / mx) ** 2), ec="none", zorder=2))
            chip(ax, x_head, y - 0.14, 1.15, 0.32, f"mean, {hid}, {len(labels)}", S8, fs=4.6)
            arrow(ax, (x_strip + max(len(mix), 12) * cw + 0.04 if len(mix) > 1 else x_strip + cw + 0.04, y + 0.02), (x_head - 0.03, y + 0.02), lw=0.5, scale=4)
            uar = r.get("held_out", {}).get("all", {}).get("uar")
        else:
            ax.text(x_name, y - 0.13, "a released classifier", ha="left", va="center", fontsize=4.7, color=TEXT)
            ax.add_patch(Rectangle((x_strip, y - 0.14), x_head + 1.15 - x_strip, 0.32, fc=tint(col, 0.1), ec=col, lw=0.6, zorder=2))
            ax.text((x_strip + x_head + 1.15) / 2, y + 0.02, "as released, its labels mapped onto the seven", ha="center", va="center",
                    fontsize=4.7, color=FG, zorder=3)
            uar = (cur.get(key) or {}).get("held_out", {}).get("all", {}).get("uar")
        p = np.clip(base + 0.11 * rng.standard_normal(len(base)), 0.005, None)
        p /= p.sum()
        allp.append(p)
        bw = 1.1 / len(labels)
        for j, v in enumerate(p):
            ax.add_patch(Rectangle((x_bars + j * bw + 0.012, y - 0.14), bw - 0.024, 0.02 + 0.5 * v, fc=col, ec="none", zorder=2))
        arrow(ax, (x_head + 1.18, y + 0.02), (x_bars - 0.03, y + 0.02), lw=0.5, scale=4)
        if uar:
            ax.text(x_bars + 1.45, y + 0.02, f"{uar:.3f}", ha="center", va="center", fontsize=4.9, color=TEXT)
    ax.text(x_strip, top - len(rows) * pitch + 0.3, "first layer", ha="left", va="center", fontsize=4.3, color=MUTED)
    ax.text(x_strip + w_strip, top - len(rows) * pitch + 0.3, "last", ha="right", va="center", fontsize=4.3, color=MUTED)
    ax.text(x_head + 0.57, top - len(rows) * pitch + 0.3, "mean over time,\nhidden layer, outputs", ha="center", va="center", fontsize=4.3,
            color=MUTED, linespacing=1.15)
    # the mean of the seven, and the thresholds
    mean = np.mean(allp, axis=0)
    mx0, mw = 11.9, 1.2
    ax.text(mx0 - 0.75, H - 0.3, "Their mean", ha="left", va="center", fontsize=6.4, color=FG, weight="bold")
    if ens.get("held_out"):
        ax.text(mx0 + 0.75, H - 0.3, f"UAR {ens['held_out']['uar']:.3f}", ha="left", va="center", fontsize=5.0, color=TEXT)
    xbr = x_bars + 1.8
    ax.plot([xbr - 0.1, xbr, xbr, xbr - 0.1], [top + 0.2, top + 0.2, top - (len(rows) - 1) * pitch - 0.16, top - (len(rows) - 1) * pitch - 0.16],
            color=MUTED, lw=0.7, zorder=3)
    arrow(ax, (xbr, top - (len(rows) - 1) * pitch / 2), (xbr + 0.3, top - (len(rows) - 1) * pitch / 2), lw=0.7, scale=5)
    y1 = top + 0.1
    for j, lab_ in enumerate(labels):
        y = y1 - j * 0.6
        ax.text(mx0 - 0.08, y, lab_, ha="right", va="center", fontsize=5.0, color=FG)
        ax.add_patch(Rectangle((mx0, y - 0.11), mw, 0.22, fc=BORDER, ec="none", zorder=2))
        t_ = thr.get(lab_)
        on = t_ is not None and mean[j] >= t_
        ax.add_patch(Rectangle((mx0, y - 0.11), mw * mean[j], 0.22, fc=S4 if on else (S5 if t_ is not None else RULE), ec="none", zorder=3))
        ax.text(mx0 + mw + 0.06, y, f"{mean[j]:.2f}", ha="left", va="center", fontsize=4.8, color=FG, weight="bold" if on else "normal")
        if t_ is not None:
            ax.plot([mx0 + mw * t_] * 2, [y - 0.17, y + 0.17], color=FG, lw=0.8, zorder=4)
            ax.text(mx0 + mw * t_, y - 0.27, f"{t_:.2f}", ha="center", va="center", fontsize=4.2, color=MUTED)
        else:
            ax.text(mx0 + mw + 0.06, y - 0.2, "never tagged", ha="left", va="center", fontsize=4.2, color=MUTED)
    yb = y1 - len(labels) * 0.6
    ax.text(mx0 + mw / 2 + 0.1, yb + 0.02, "a label over its threshold is a span:", ha="center", va="center", fontsize=4.8, color=TEXT)
    won = [labels[j] for j in range(len(labels)) if thr.get(labels[j]) is not None and mean[j] >= thr[labels[j]]]
    if won:
        ax.text(mx0 + mw / 2 + 0.1, yb - 0.3, f"<{won[0]}>Wah serious lah,</{won[0]}>", ha="center", va="center", fontsize=4.9,
                color=FG, weight="bold")
    save(fig, "fig_emo_model.png")


# ---- the AudioSet student --------------------------------------------------------------------------------------------
AS_M = "melati:/mnt/data/melati/models/audioset/"      # results keys: where the box kept each checkpoint, not a path
AS_TEACHERS = [("ced-base", "CED-base"), ("eat-large", "EAT-large"), ("sslam", "SSLAM"), ("beats", "BEATs"),
               (AS_M + "frames1/clip.pt", "our v3"), (AS_M + "frames1_fw0/clip.pt", "our v4")]
EAT_LARGE = dict(mel=128, frames=1024, patch=16, depth=24, width=1024, classes=527)      # its config.json


def fig_as_student():
    """The AudioSet tagger's training on one clip: six teachers' probabilities averaged into the target, the student's
    patches, layers and outputs, and the loss between the two."""
    d = demo()
    r = J("audioset/student_v5_release_fp32.json") or {}
    m, av = r.get("models", {}), r.get("averages", {})
    E = EAT_LARGE
    W, H = 14.0, 6.6
    fig, ax = canvas(7.0, H / 2, W, H)
    clip = d["mix"][: 10 * SR]
    # the clip, in patches
    cx, cw_, cy, ch = 0.2, 3.5, 2.55, 1.5
    ax.text(cx + cw_ / 2, cy + ch + 0.5, "One clip", ha="center", va="center", fontsize=6.4, color=FG, weight="bold")
    ax.text(cx + cw_ / 2, cy + ch + 0.22, f"10 s; {E['mel']} mel bins, {E['frames']:,} frames", ha="center", va="center", fontsize=5.0,
            color=TEXT)
    draw_spec(ax, clip, cx, cy, cw_, ch)
    nt, nf = E["frames"] // E["patch"], E["mel"] // E["patch"]
    for i in range(nt + 1):
        ax.plot([cx + cw_ * i / nt] * 2, [cy, cy + ch], color="white", lw=0.25, zorder=3)
    for j in range(nf + 1):
        ax.plot([cx, cx + cw_], [cy + ch * j / nf] * 2, color="white", lw=0.25, zorder=3)
    ax.add_patch(Rectangle((cx, cy), cw_, ch, fc="none", ec=S2, lw=0.9, zorder=4))
    ax.text(cx + cw_ / 2, cy - 0.22, f"{E['patch']} by {E['patch']} patches: {nt} by {nf}, {nt * nf} tokens", ha="center", va="center",
            fontsize=5.0, color=TEXT)
    # teachers
    tx0, tw_ = 4.55, 2.2
    ty = H - 0.95
    ax.text(tx0, H - 0.3, "Six teachers", ha="left", va="center", fontsize=6.4, color=FG, weight="bold")
    ax.text(tx0 + 1.75, H - 0.3, "each as released; mAP", ha="left", va="center", fontsize=5.0, color=TEXT)
    rng = np.random.default_rng(5)
    shown = ["Speech", "Music", "Male speech", "Jingle", "Laughter", "Silence"]
    base = np.array([0.97, 0.82, 0.55, 0.31, 0.05, 0.01])                    # stand-ins: what a tagger answers
    probs = []
    for i, (key, name) in enumerate(AS_TEACHERS):
        y = ty - i * 0.42
        chip(ax, tx0, y - 0.15, tw_, 0.32, "", S5, fs=5.0)
        ax.text(tx0 + 0.1, y + 0.01, name, ha="left", va="center", fontsize=5.0, color=FG, zorder=5)
        if m.get(key):
            ax.text(tx0 + tw_ - 0.1, y + 0.01, f"{m[key]:.4f}", ha="right", va="center", fontsize=4.8, color=TEXT, zorder=5)
        p = np.clip(base + 0.07 * rng.standard_normal(len(base)), 0.005, 0.995)
        probs.append(p)
        bw = 1.0 / len(shown)
        for j, v in enumerate(p):
            ax.add_patch(Rectangle((tx0 + tw_ + 0.35 + j * bw + 0.012, y - 0.15), bw - 0.024, 0.02 + 0.3 * v, fc=S5, ec="none", zorder=2))
        arrow(ax, (tx0 + tw_ + 0.04, y + 0.01), (tx0 + tw_ + 0.3, y + 0.01), lw=0.5, scale=4)
    arrow(ax, (cx + cw_ + 0.08, cy + ch * 0.8), (tx0 - 0.08, ty - 1.05), lw=0.6, scale=5)
    # the target: their mean
    gx = 9.2
    target = np.mean(probs, axis=0)

    def strip(y, vals, col, title, sub):
        ax.text(gx, y + 1.02, title, ha="left", va="center", fontsize=6.0, color=FG, weight="bold")
        ax.text(gx, y + 0.8, sub, ha="left", va="center", fontsize=4.8, color=TEXT)
        for j, (name, v) in enumerate(zip(shown, vals)):
            yy = y + 0.56 - j * 0.2
            ax.text(gx + 0.95, yy, name, ha="right", va="center", fontsize=4.4, color=TEXT)
            ax.add_patch(Rectangle((gx + 1.02, yy - 0.06), 1.0, 0.12, fc=BORDER, ec="none", zorder=2))
            ax.add_patch(Rectangle((gx + 1.02, yy - 0.06), 1.0 * v, 0.12, fc=col, ec="none", zorder=3))
            ax.text(gx + 2.08, yy, f"{v:.2f}", ha="left", va="center", fontsize=4.3, color=FG)
        ax.text(gx + 1.52, y + 0.56 - len(shown) * 0.2, f"and {E['classes'] - len(shown)} more classes", ha="center", va="center",
                fontsize=4.3, color=MUTED)

    y_t = H - 1.75
    strip(y_t, target, S5, "The target", "the mean of the six" + (f", mAP {av[k6]:.4f}" if (k6 := next((k for k in av if k.count('+') == 5), None)) else ""))
    for i in range(len(AS_TEACHERS)):
        arrow(ax, (tx0 + tw_ + 1.42, ty - i * 0.42 + 0.01), (gx - 0.1, y_t + 0.1), lw=0.35, scale=4, col=RULE)
    # the student
    sx0, sw_ = 4.55, 3.55
    sy = 0.55
    ax.text(sx0, sy + 2.05, "The student", ha="left", va="center", fontsize=6.4, color=FG, weight="bold")
    ax.text(sx0 + 1.62, sy + 2.05, f"EAT-large; {E['depth']} layers, width {E['width']:,}", ha="left", va="center", fontsize=5.0, color=TEXT)
    lh = 1.45 / E["depth"]
    ncell = 32
    for k in range(E["depth"]):
        for i in range(ncell + 1):
            first = i == 0
            ax.add_patch(Rectangle((sx0 + (0 if first else 0.16) + (i - (0 if first else 1)) * (sw_ - 0.16) / ncell * (0 if first else 1) + (0 if first else 0.004), sy + 0.25 + k * lh),
                                   0.11 if first else (sw_ - 0.16) / ncell - 0.008, lh - 0.012,
                                   fc=S4 if first else tint(S1, 0.2 + 0.6 * k / E["depth"]), ec="none", zorder=2))
    ax.text(sx0 + 0.055, sy + 0.1, "CLS", ha="center", va="center", fontsize=4.0, color=S4)
    ax.text(sx0 + 0.16 + (sw_ - 0.16) / 2, sy + 0.1, f"{nt * nf} patch tokens (one cell here is {nt * nf // ncell})", ha="center", va="center",
            fontsize=4.3, color=MUTED)
    arrow(ax, (cx + cw_ + 0.08, cy + ch * 0.3), (sx0 - 0.08, sy + 0.9), lw=0.6, scale=5)
    chip(ax, sx0 + sw_ + 0.25, sy + 0.72, 0.62, 0.5, f"linear\nto {E['classes']}", S8, fs=4.5)
    arrow(ax, (sx0 + 0.055, sy + 0.25 + 1.45 + 0.02), (sx0 + 0.055, sy + 1.86), lw=0.5, scale=4, col=S4)
    ax.plot([sx0 + 0.055, sx0 + sw_ + 0.56, sx0 + sw_ + 0.56], [sy + 1.86, sy + 1.86, sy + 1.24], color=S4, lw=0.5, zorder=3)
    student = np.clip(target + 0.05 * rng.standard_normal(len(target)), 0.005, 0.995)
    y_s = sy + 0.3
    strip(y_s, student, S1, "Its answer", "one sigmoid a class")
    arrow(ax, (sx0 + sw_ + 0.9, sy + 0.97), (gx - 0.1, y_s + 0.3), lw=0.6, scale=5)
    # the loss
    lx = 12.35
    ax.plot([lx - 0.35, lx, lx, lx - 0.35], [y_t + 0.1, y_t + 0.1, y_s + 0.3, y_s + 0.3], color=FG, lw=0.7, zorder=3)
    chip(ax, lx - 0.1, (y_t + y_s) / 2 - 0.2, 1.65, 0.75, "binary cross-entropy,\nclass by class", S6, fs=4.8)
    best = m.get(AS_M + "v5_big6/best.pt")
    ax.text(lx + 0.72, (y_t + y_s) / 2 - 0.45, "AudioSet's own labels\nare not used", ha="center", va="top", fontsize=4.5, color=MUTED,
            linespacing=1.15)
    if best:
        ax.text(lx + 0.72, y_s + 0.05, f"the student, after\nfour stages: {best:.4f}", ha="center", va="center", fontsize=4.8, color=FG,
                linespacing=1.15)
    save(fig, "fig_as_student.png")


# ---- the decoder's first token ---------------------------------------------------------------------------------------
def fig_decode():
    """Why the default decoding hid the fix: the first token after the prompt on a voice-free clip, for base and for the
    fine-tune, with Hugging Face's default (end of text forbidden there) and as vLLM serves (nothing forbidden)."""
    sup = J("asr/suppress_check.json") or {}

    def pooled(model, mode, key="words_rate"):
        arms = (sup.get(model) or {}).get(mode) or {}
        n = sum(a["n"] for a in arms.values())
        return sum(a[key] * a["n"] for a in arms.values()) / n if n else None

    W, H = 14.0, 5.75
    fig, ax = canvas(7.0, H / 2, W, H)
    toks = ["<|endoftext|>", ".", "you", "Thank"]
    # stand-ins for the first token's probabilities; the shares under each panel are measured
    P = {"base": [0.02, 0.31, 0.27, 0.22], "fix25": [0.93, 0.03, 0.02, 0.01]}
    names = {"base": "whisper-large-v3", "fix25": "fine-tuned, 25% replay"}
    modes = [("hf", "Hugging Face default", "end of text forbidden as the first token"),
             ("vllm", "as vLLM serves", "nothing forbidden")]
    # the prompt, once
    px = 0.2
    ax.text(px, H - 0.3, "A voice-free clip", ha="left", va="center", fontsize=6.4, color=FG, weight="bold")
    ax.text(px, H - 0.58, "the decoder has read the prompt", ha="left", va="center", fontsize=5.0, color=TEXT)
    for k, t in enumerate(["<|sot|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"]):
        chip(ax, px, H - 1.3 - k * 0.5, 2.3, 0.36, t, S1, fs=5.0)
    chip(ax, px, H - 1.3 - 4 * 0.5 - 0.1, 2.3, 0.36, "the first token?", S4, fs=5.0, weight="bold")
    arrow(ax, (px + 1.15, H - 1.3 - 3 * 0.5 - 0.02), (px + 1.15, H - 1.3 - 4 * 0.5 + 0.28), lw=0.6, scale=5)
    gx0, gw, gh = 3.1, 5.25, 2.2
    for r_, model in enumerate(("base", "fix25")):
        for c_, (mode, title, sub) in enumerate(modes):
            x, y = gx0 + c_ * (gw + 0.25), H - 0.75 - (r_ + 1) * gh - r_ * 0.2
            panel(ax, x, y, gw, gh)
            if r_ == 0:
                ax.text(x + gw / 2, H - 0.3, title, ha="center", va="center", fontsize=6.2, color=FG, weight="bold")
                ax.text(x + gw / 2, H - 0.58, sub, ha="center", va="center", fontsize=5.0, color=TEXT)
            ax.text(x + 0.15, y + gh - 0.22, names[model], ha="left", va="center", fontsize=5.4, color=FG, weight="bold")
            p = list(P[model])
            banned = mode == "hf"
            if banned:
                rest = sum(p[1:])
                q = [0.0] + [v / rest * (1 - 0.18) for v in p[1:]]
            else:
                q = p
            win = int(np.argmax(q))
            for k, t in enumerate(toks):
                yy = y + gh - 0.62 - k * 0.3
                ax.text(x + 1.5, yy, t, ha="right", va="center", fontsize=4.8, color=MUTED if (banned and k == 0) else FG,
                        family="DejaVu Sans Mono")
                ax.add_patch(Rectangle((x + 1.6, yy - 0.09), 1.9, 0.18, fc=BORDER, ec="none", zorder=2))
                if banned and k == 0:
                    ax.add_patch(Rectangle((x + 1.6, yy - 0.09), 1.9 * p[0], 0.18, fc="none", ec=S6, lw=0.5, hatch="/////", zorder=3))
                    ax.text(x + 1.6 + 1.9 * max(p[0], 0.02) + 0.06 if p[0] < 0.6 else x + 3.56, yy, "forbidden", ha="left",
                            va="center", fontsize=4.5, color=S6)
                else:
                    ax.add_patch(Rectangle((x + 1.6, yy - 0.09), 1.9 * q[k], 0.18, fc=S1 if k == win else RULE, ec="none", zorder=3))
            out = "nothing" if win == 0 else f"\"{toks[win]}\" ..."
            ax.text(x + 4.4, y + gh - 1.07, "writes", ha="center", va="center", fontsize=4.6, color=MUTED)
            ax.text(x + 4.4, y + gh - 1.35, out, ha="center", va="center", fontsize=5.6, color=FG, weight="bold")
            v = pooled(model, mode)
            if v is not None:
                ax.text(x + 0.15, y + 0.2, f"text written over {100 * v:.1f}% of the voice-free clips", ha="left", va="center",
                        fontsize=5.0, color=TEXT)
    save(fig, "fig_decode.png")


# ---- what the decoder reads in training ------------------------------------------------------------------------------
def fig_prefix():
    """The decoder's inputs and targets, position by position: at inference, in training as the recipe was published
    (the inputs are the labels shifted right, so every masked label is read as padding) and in training as fixed."""
    SOT, LANG, TASK, NOTS, EOT, PAD, OFF = "<|sot|>", "<|ms|>", "<|transcribe|>", "<|notimestamps|>", "<|endoftext|>", "pad", "−100"
    words = ["And", "then"]
    prompt = [SOT, LANG, TASK, NOTS]
    rows = [("Inference", "the prompt is given and the\nmodel writes on from it", "writes",
             prompt + words, [None] * 3 + words + [EOT], "own", "after the prompt"),
            ("Training, as published", f"the labels, shifted right, are\nthe inputs, and every {OFF}\nis read as padding", "target",
             [SOT] + [PAD] * 4 + words, [OFF] * 4 + words + [EOT], "shift", "after padding, one position late"),
            ("Training, fixed", "the prompt is fed as input\nand left out of the loss", "target",
             prompt + words, [OFF] * 3 + words + [EOT], None, "after the prompt")]
    W, ph, gap = 14.0, 1.95, 0.14
    H = 0.5 + len(rows) * ph + (len(rows) - 1) * gap + 0.1
    fig, ax = canvas(7.0, H / 2, W, H)
    x0, pitch, cw, chh = 4.3, 1.36, 1.22, 0.36
    cx = lambda k: x0 + k * pitch                                              # noqa: E731

    def colour(t):
        return S6 if t == PAD else MUTED if t == OFF else S1 if t.startswith("<|") else S3

    for k in range(7):
        ax.text(cx(k) + cw / 2, H - 0.25, f"position {k}", ha="center", va="center", fontsize=4.8, color=MUTED)
    for r, (title, detail, out_name, inputs, targets, feed, note) in enumerate(rows):
        y = H - 0.5 - (r + 1) * ph - r * gap
        panel(ax, 0.1, y, W - 0.2, ph)
        ax.text(0.3, y + ph - 0.38, title, ha="left", va="center", fontsize=6.2, color=FG, weight="bold")
        ax.text(0.3, y + ph - 0.62, detail, ha="left", va="top", fontsize=4.9, color=TEXT, linespacing=1.25)
        yi, yo = y + 0.24, y + 1.08
        ax.text(x0 - 0.12, yi + chh / 2, "decoder reads", ha="right", va="center", fontsize=4.7, color=MUTED)
        ax.text(x0 - 0.12, yo + chh / 2, out_name, ha="right", va="center", fontsize=4.7, color=MUTED)
        first = next(k for k, t in enumerate(targets) if t in words)           # where the first word is predicted
        ax.add_patch(Rectangle((cx(first) - 0.07, y + 0.1), cw + 0.14, ph - 0.2, fc=tint(S4, 0.16), ec="none", zorder=1))
        ax.text(cx(first) + cw / 2, yo + chh + 0.2, f"the first word, {note}", ha="center", va="center", fontsize=4.7, color=S4,
                weight="bold")
        for k, t in enumerate(inputs):
            chip(ax, cx(k), yi, cw, chh, t, colour(t), fs=4.9 if len(t) > 13 else 5.3, fc="white" if t != PAD else None)
        for k, t in enumerate(targets):
            if t is None:
                continue
            if t == OFF:                                                       # a masked label: no loss at this position
                ax.add_patch(FancyBboxPatch((cx(k), yo), cw, chh, boxstyle="round,pad=0.0,rounding_size=0.05", lw=0.6, ec=RULE,
                                            fc="none", ls=(0, (2, 1.5)), zorder=3))
                ax.text(cx(k) + cw / 2, yo + chh / 2, f"{t}, no loss", ha="center", va="center", fontsize=4.6, color=MUTED, zorder=4)
            else:
                chip(ax, cx(k), yo, cw, chh, t, colour(t), fs=4.9 if len(t) > 12 else 5.3)
                arrow(ax, (cx(k) + cw / 2, yi + chh + 0.03), (cx(k) + cw / 2, yo - 0.03), col=FG, lw=0.6, scale=5, z=4)
        if targets[0] is None:
            ax.text((cx(0) + cx(first - 1) + cw) / 2, yo + chh / 2, "the prompt is given, and nothing is read off these positions",
                    ha="center", va="center", fontsize=4.6, color=MUTED)
        if feed:                                                               # what a position's output or label becomes next
            for k in range(len(inputs) - 1):
                t = targets[k]
                if t is None:
                    continue
                col = S6 if t == OFF else RULE
                arrow(ax, (cx(k) + cw - 0.12, yo - 0.03), (cx(k + 1) + 0.12, yi + chh + 0.03), col=col, lw=0.5, scale=4, z=2)
            ax.text(cx(len(inputs) - 1) + cw + 0.1 if len(inputs) < 7 else 0.3, (yi + chh + yo) / 2 if len(inputs) < 7 else y + 0.28,
                    "each word written\nis read next" if feed == "own" else "each label is the\nnext position's input",
                    ha="left", va="center", fontsize=4.5, color=MUTED, linespacing=1.15)
    save(fig, "fig_prefix.png")


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    fig_pipeline()
    fig_segment()
    fig_gaps()
    fig_nv_model()
    fig_emo_model()
    fig_as_student()
    fig_prefix()
    fig_decode()
    fig_conversation()


if __name__ == "__main__":
    main()
