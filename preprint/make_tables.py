#!/usr/bin/env python3
"""The \\val{} numbers (numbers.tex) and abstract.txt for the preprint, from result files only.

    ../.venv/bin/python make_tables.py

Reads the aggregate JSON under ../results/ (pulled from the box); nothing here reads audio,
transcripts of real recordings or per-file predictions. A number that is not in a result file yet
is simply absent, and LaTeX prints ?? for it, so a pending result cannot pass for a measured one.
"""
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
NUM = {}


def J(rel):
    p = RES / rel
    return json.loads(p.read_text()) if p.exists() else None


def put(k, v):
    if v is not None:
        NUM[k] = v


def pct(v, nd=0):
    return None if v is None else f"{100 * v:.{nd}f}\\%"


def fx(v, nd=3):
    return None if v is None else f"{v:.{nd}f}"


def audit():
    for k in ("v1", "v2"):
        d = J(f"emilia/audit_emilia_{k}.json")
        if not d:
            continue
        put(f"audit/{k}/files", f"{d['files']:,}")
        put(f"audit/{k}/kbps", f"{d['bitrate_kbps']['p50']:.0f}")
        put(f"audit/{k}/cutoff", f"{d['cutoff_khz']['50']:.1f}")
        put(f"audit/{k}/fullscale", pct(d["share_peak_at_full_scale"]))
        put(f"audit/{k}/peak95", f"{d['peak_db']['95']:+.2f}")


def separation():
    d = J("separation/nv_injection.json")
    if not d:
        return
    none = {k.split("/")[0]: v for k, v in d.items() if k.endswith("/none")}
    put("sep/n_stimuli", sum(v["n"] for v in none.values()))
    put("sep/speech_max", pct(max(v["dbs_speech"] for v in none.values()), 1))
    put("sep/vocal_min", pct(min(v["dbs_speech"] + v["dbs_sfx"] for v in none.values())))
    put("sep/uvr_breath", pct(none["breathes"]["uvr_vocals"]))
    put("sep/uvr_min_other", pct(min(v["uvr_vocals"] for k, v in none.items() if k != "breathes")))
    put("sep/dnsmos_min", f"{-max(v['dnsmos_delta'] for v in none.values()):.2f}")
    put("sep/dnsmos_max", f"{-min(v['dnsmos_delta'] for v in none.values()):.2f}")
    put("sep/cross_min", pct(min(v["dnsmos_cross_3"] for v in none.values())))
    put("sep/cross_max", pct(max(v["dnsmos_cross_3"] for v in none.values())))
    put("sep/speech_lt_half_min", pct(min(v["dbs_speech_lt_half"] for v in none.values())))


def newest(*rels):
    """The first result file that exists: the pipeline as it ships (release model, non-verbal head), else the run
    before it."""
    for r in rels:
        d = J(r)
        if d:
            return d
    return None


def vox():
    compare("vox", compare_file("vox"))     # with Emilia2-Pipe merged in once measured (compare_files.py)
    compare("pil", compare_file("pil"))
    compare("pilb", J("compare/pilot_ft_seg_before_backoff.json"))      # the pilot before the overlap back-off
    compare("pila", J("compare/pilot_ft.json"))      # and after it, same transcriber: the back-off alone
    for k, v in (J("compare/empty_drops.json") or {}).items():      # segments export drops for an empty transcript
        put(f"drops/{k}/share", pct(v["empty"] / v["segments"], 1))     # from the counts: the stored share is rounded
        put(f"drops/{k}/n", f"{v['empty']:,}")
        put(f"drops/{k}/segments", f"{v['segments']:,}")


def compare(tag, d):
    """scripts/compare_emilia.py's output under keys <tag>/<pipeline>/<measure>."""
    if not d:
        return
    put(f"{tag}/recs", d["recordings"])
    put(f"{tag}/hours", f"{d['input_hours']:.2f}")
    for k, p in d["pipelines"].items():
        y, pu = p["yield"], p.get("purity", {})
        put(f"{tag}/{k}/segs", f"{y['segments']:,}")
        put(f"{tag}/{k}/hours", f"{y['hours']:.2f}")
        put(f"{tag}/{k}/recs", y.get("recordings_with_output"))
        for lang, n in (y.get("languages") or {}).items():
            put(f"{tag}/{k}/lang/{lang}", f"{n:,}")
        put(f"{tag}/{k}/kept", pct(y["share_of_input"]))
        put(f"{tag}/{k}/single", pct(pu.get("single_speaker_speech_kept")))
        put(f"{tag}/{k}/impure", pct(pu.get("share_purity_lt_0_9"), 1))
        put(f"{tag}/{k}/second", pct(pu.get("share_second_speaker_ge_0_5s"), 1))
        put(f"{tag}/{k}/overlap", pct(pu.get("share_overlap_ge_0_2s"), 1))
        put(f"{tag}/{k}/lt3", pct(y.get("share_lt_3s")))
        put(f"{tag}/{k}/dur50", (y.get("duration_s") or {}).get("50") and f"{y['duration_s']['50']:.0f}")
        put(f"{tag}/{k}/fullscale", pct(p["audio"]["share_peak_at_full_scale"], 1))
        put(f"{tag}/{k}/overfull", pct(p["audio"]["share_over_full_scale"], 1))
        put(f"{tag}/{k}/kbps", (p["audio"]["bitrate_kbps"] or {}).get("50") and f"{p['audio']['bitrate_kbps']['50']:.0f}")
        put(f"{tag}/{k}/cutoff", (p["audio"].get("cutoff_khz") or {}).get("50") and f"{p['audio']['cutoff_khz']['50']:.1f}")
        put(f"{tag}/{k}/codec", ", ".join(p["audio"].get("codecs") or []))
        cs = p.get("code_switch") or {}
        put(f"{tag}/{k}/en_in_ms", pct(cs.get("english_word_share"), 1))
    for k, e in (d.get("edges_by_alignment") or {}).items():
        put(f"{tag}/{k}/firstcut", pct(e["share_first_word_at_cut"], 1))
        put(f"{tag}/{k}/lastcut", pct(e["share_last_word_at_cut"], 1))
        put(f"{tag}/{k}/eithercut", pct(e["share_either"], 1))
    for k, t in (d.get("throughput") or {}).items():
        if t:
            put(f"{tag}/{k}/xrt", f"{t['x_realtime']:.1f}")
    nv_all = d.get("nonverbal") or {}
    for k, nv in nv_all.items():
        if k in ("recordings", "floor", "source_events") or not isinstance(nv, dict):
            continue
        lg = nv.get("laugh") or {}
        put(f"{tag}/{k}/laugh_kept", pct(lg.get("still_audible")))
        put(f"{tag}/{k}/laugh_tagged", pct(lg.get("tagged")))


from asr_runs import ASR_RUNS, RELEASE, asr as asr_row  # noqa: E402
from compare_files import compare_file  # noqa: E402

LANG = {"am": "Amharic", "ar": "Arabic", "az": "Azerbaijani", "bg": "Bulgarian", "bn": "Bengali", "cs": "Czech",
        "da": "Danish", "de": "German", "el": "Greek", "en": "English", "es": "Spanish", "et": "Estonian",
        "fi": "Finnish", "fr": "French", "gu": "Gujarati", "ha": "Hausa", "hi": "Hindi", "hu": "Hungarian",
        "hy": "Armenian", "id": "Indonesian", "it": "Italian", "ja": "Japanese", "ka": "Georgian", "kk": "Kazakh",
        "km": "Khmer", "kn": "Kannada", "ko": "Korean", "lo": "Lao", "lt": "Lithuanian", "mg": "Malagasy",
        "ml": "Malayalam", "mn": "Mongolian", "mr": "Marathi", "ms": "Malay", "my": "Burmese", "ne": "Nepali",
        "nl": "Dutch", "pa": "Punjabi", "pl": "Polish", "ps": "Pashto", "pt": "Portuguese", "ro": "Romanian",
        "sd": "Sindhi", "si": "Sinhala", "sk": "Slovak", "sl": "Slovenian", "sn": "Shona", "so": "Somali",
        "sv": "Swedish", "sw": "Swahili", "ta": "Tamil", "te": "Telugu", "th": "Thai", "tr": "Turkish",
        "ur": "Urdu", "uz": "Uzbek", "vi": "Vietnamese", "yo": "Yoruba", "yue": "Cantonese", "zh": "Chinese"}


def asr():
    for key in ASR_RUNS:
        s = asr_row(key)
        if not s:
            continue
        for m in ("silence_hr", "music_hr", "nonspeech_hr", "wild_words", "lexicon_recovered"):
            put(f"asr/{key}/{m}", pct(s.get(m), 1))
        # corpus WER (errors over every reference word), the standard one; the per-clip mean is kept in the
        # summary, but on short clips one inserted filler weighs as much as a sentence of errors
        put(f"asr/{key}/librispeech_wer", pct(s.get("librispeech_wer_corpus", s.get("librispeech_wer")), 2))
        put(f"asr/{key}/genuine_wer", pct(s.get("genuine_wer_corpus", s.get("genuine_wer")), 1))
        put(f"asr/{key}/genuine_wer_clipmean", pct(s.get("genuine_wer"), 1))
        put(f"asr/{key}/fleurs", fx(s.get("fleurs_cer_macro")))
        put(f"asr/{key}/cv22", fx(s.get("cv22_cer_macro")))
        put(f"asr/{key}/fleurs_langs", s.get("fleurs_n_langs"))
        put(f"asr/{key}/cv22_langs", s.get("cv22_n_langs"))
        put(f"asr/{key}/runaway", pct(s.get("redup_runaway"), 1))
        put(f"asr/{key}/redup_empty", pct(s.get("redup_empty"), 1))
        e = s.get("empty_on_speech") or {}
        for arm, tag in (("librispeech_test_clean", "ls_empty"), ("genuine", "my_empty"), ("fleurs", "fleurs_empty"),
                         ("cv22", "cv22_empty"), ("speech_in_noise", "noise_empty")):
            put(f"asr/{key}/{tag}", pct(e.get(arm), 1))
        snr = s["fail"].get("noise_empty_by_snr") or {}
        for db, tag in (("20", "noise20"), ("0", "noise0"), ("-5", "noisem5")):
            put(f"asr/{key}/{tag}", pct(snr.get(db), 1))
        langs = s["fail"].get("fleurs_empty_by_lang") or {}
        if langs:
            worst = sorted(langs.items(), key=lambda kv: (-kv[1], kv[0]))
            put(f"asr/{key}/fleurs_empty_max", pct(worst[0][1], 0))
            top = [f"{LANG.get(l, l)} ({100 * v:.0f}\\%)" for l, v in worst[:4] if v > 0]
            if top:
                put(f"asr/{key}/fleurs_empty_top", ", ".join(top[:-1]) + " and " + top[-1] if len(top) > 1 else top[0])
            put(f"asr/{key}/fleurs_empty_langs", sum(v > 0 for v in langs.values()))
        cfg = s.get("config") or {}
        put(f"asr/{key}/clips", cfg.get("n_clips") and f"{cfg['n_clips']:,}")
        put(f"asr/{key}/blank", pct(cfg.get("blank_share")))
        ms = cfg.get("mix_stats") or {}
        put(f"asr/{key}/mix_hours", ms.get("hours") and f"{ms['hours']:.0f}")
        put(f"asr/{key}/mix_langs", ms.get("languages"))
        put(f"asr/{key}/cv22_pool_langs", cfg.get("cv22_pool_languages"))
        put(f"asr/{key}/tts_clips", (ms.get("arms") or {}).get("tts44k") and f"{ms['arms']['tts44k']:,}")
        for arm, tag in (("fleurs", "det"), ("fleurs_forced", "forced")):
            a = s["lid"].get(arm) or {}
            put(f"asr/{key}/{tag}", fx(a.get("macro_cer")))
            put(f"asr/{key}/{tag}_failed", a.get("failed"))
            if a.get("lid_accuracy") is not None:
                put(f"asr/{key}/lid_acc", pct(a["lid_accuracy"], 1))
            if arm == "fleurs":
                put("asr/fleurs_clips", a.get("n") and f"{a['n']:,}")
                put("asr/fleurs_langs", a.get("n_langs"))
    put("asr/release", ASR_RUNS[RELEASE][1].replace("%", "\\%"))
    bl = J("asr/blank_langs.json") or {}
    if bl.get("n"):
        put("asr/blank_n", f"{bl['n']:,}")
        put("asr/blank_en", pct(bl["counts"].get("en", 0) / bl["n"]))
    # vLLM itself against our decoding of the same clips (asr/bench/vllm_check.py), float16 and bfloat16
    vc = J("asr/vllm_check.json") or {}
    blank = [v for k, d in vc.items() if not k.split("/")[0].endswith("_fleurs") for v in d.values()]
    if blank:
        put("asr/vllm/blank_n", f"{sum(v['n'] for v in blank) // max(1, len([k for k in vc if not k.split('/')[0].endswith('_fleurs')])):,}")
        put("asr/vllm/blank_same", pct(min(v.get("same_transcript", 0) for v in blank), 1))
    for k, d in vc.items():
        f = d.get("fleurs")
        if f:
            tag = "bf16" if k.endswith("bfloat16") else "fp16"
            put(f"asr/vllm/fleurs_{tag}_same", pct(f.get("same_transcript"), 1))
            put(f"asr/vllm/fleurs_{tag}_lang", pct(f.get("same_language"), 1))
            put(f"asr/vllm/fleurs_{tag}_cer", fx(f.get("cer_macro_vllm")))
            put("asr/vllm/fleurs_hf_cer", fx(f.get("cer_macro_hf")))
            put("asr/vllm/fleurs_n", f"{f['n']:,}")
    # the same checkpoints decoded twice: Hugging Face's default suppression against vLLM's none
    sup = J("asr/suppress_check.json") or {}
    for m, modes in sup.items():
        for mode, arms in modes.items():
            n = sum(a["n"] for a in arms.values())
            if len(arms) == 3 and n:
                put(f"asr/sup/{m}/{mode}", pct(sum(a["words_rate"] * a["n"] for a in arms.values()) / n, 1))
                put(f"asr/sup/{m}/{mode}_any", pct(sum(a["any_output_rate"] * a["n"] for a in arms.values()) / n, 0))
                put("asr/sup/n", f"{n:,}")
            for arm, a in arms.items():
                put(f"asr/sup/{m}/{mode}/{arm}", pct(a["words_rate"], 1))
                put(f"asr/sup/{arm}_n", f"{a['n']:,}")


EMO_HEADS = ("whisper", "whisper_ft", "w2vbert", "wavlm", "e2v")
ENSEMBLE = "whisper + whisper_ft + w2vbert + wavlm + e2v + meralion + e2v"


def emotion_mer2023():
    """MER2023 (Mandarin film and TV) trained in: each head left out of it (LOCO), and the held-out average with it
    beside the released one (deploy/box_emo_mer2023.sh; scripts/compare_emotion_ensembles.py)."""
    for h in EMO_HEADS:
        r = J(f"emotion/mer2023/probe_{h}.json") or {}
        lo = (r.get("loco") or {}).get("mer2023")
        if lo:
            put("emo3/mer/n", f"{lo['n']:,}")
            put(f"emo3/mer/loco/{h}", fx(lo["uar"], 2))
            put(f"emo3/mer/fear/{h}", pct(lo["recall"].get("fearful")))
            put(f"emo3/h_{h}/uar", fx(r["held_out"]["all"]["uar"]))
    ens = (J("emotion/mer2023/ensemble_all.json") or {}).get("results", {})
    seven = [k for k in ens if k.count("+") == 6]
    if seven:
        put("emo3/ens/uar", fx(ens[seven[0]]["held_out"]["uar"]))
    c = J("emotion/mer2023/compare_per_corpus.json") or {}
    for key, name in (("emo2c", "live"), ("emo3", "with_mer2023")):
        for corpus, tag in (("cameo", "nemo"), ("nvtts", "nvtts")):
            r = (c.get(name) or {}).get(corpus)
            if r:
                put(f"{key}/{tag}", fx(r["uar"]))


def emotion_heads():
    """Melati's own heads (emotion/probe.py), the released classifiers on the same clips (emotion/score_current.py),
    and the seven averaged (emotion/ensemble.py)."""
    ms = J("emotion/manifest_stats.json") or {}
    if ms:
        put("emo2/clips", f"{ms['clips']:,}")
        put("emo2/train_clips", f"{ms['train']['clips']:,}")
        put("emo2/train_corpora", ms["train"]["corpora"])
        put("emo2/train_langs", len(ms["train"]["languages"]))
        put("emo2/held_clips", f"{ms['held_out']['clips']:,}")
        for c in ("meld", "expresso", "emovdb"):
            if c in ms["per_corpus"]:
                put(f"emo2/{c}_n", f"{ms['per_corpus'][c]['n']:,}")
    mt = J("emotion/my_test_sample.json") or {}
    put("emo/my_sample", mt.get("clips") and f"{mt['clips']:,}")
    put("emo/my_random", mt.get("random") and f"{mt['random']:,}")
    cur = J("emotion/current.json") or {}
    for m, r in cur.items():
        k = m.replace("+", "_")
        put(f"emo2/{k}/uar", fx(r["held_out"]["all"]["uar"]))
        put(f"emo2/{k}/acc", pct(r["held_out"]["all"]["acc"]))
    for h in EMO_HEADS:
        r = J(f"emotion/probe_{h}.json") or {}
        if r:
            put(f"emo2/h_{h}/uar", fx(r["held_out"]["all"]["uar"]))
            put(f"emo2/h_{h}/acc", pct(r["held_out"]["all"]["acc"]))
            put(f"emo2/h_{h}/loco", fx(r.get("loco_mean_uar")))
            put(f"emo2/h_{h}/nemo", fx(r["held_out"]["nemo"]["uar"]))
    ens = (J("emotion/ensemble_all.json") or {}).get("results", {})
    for name, key in ((ENSEMBLE, "ens"), ("meralion + e2v", "cur")):
        r = ens.get(name)
        if not r:
            continue
        put(f"emo2/{key}/uar", fx(r["held_out"]["uar"]))
        put(f"emo2/{key}/acc", pct(r["held_out"]["acc"]))
        for lab, v in (r.get("thresholds_cv") or {}).items():
            put(f"emo2/{key}/{lab}/recall", pct(v["recall"]) if v else "none")
            put(f"emo2/{key}/{lab}/prec", pct(v["precision_at_prior"]) if v else None)
        for lab, v in (r.get("thresholds") or {}).items():
            put(f"emo2/{key}/{lab}/t", v and f"{v['threshold']:.2f}")


def fillers():
    """PodcastFillers test episodes through Melati, with base Whisper and with the released model (scripts/eval_fillers.py)."""
    for tag in ("base", "rel"):
        d = J(f"fillers/podcastfillers_{tag}.json")
        if not d:
            continue
        put("fill/episodes", d.get("episodes"))
        put("fill/tol_ms", d.get("tol_s") and f"{1000 * d['tol_s']:.0f}")
        for scope, block in (d.get("scopes") or {}).items():
            for cls, m in block.items():
                put(f"fill/{tag}/{scope}/{cls}/p", pct(m.get("precision"), 1))
                put(f"fill/{tag}/{scope}/{cls}/r", pct(m.get("recall"), 1))
                put(f"fill/{tag}/{scope}/{cls}/pred", m.get("pred") is not None and f"{m['pred']:,}")
                put(f"fill/{scope}/{cls}/ref", m.get("ref") is not None and f"{m['ref']:,}")


def emotion():
    d = J("emotion/eval.json")
    if not d:
        return
    put("emo/n", f"{d['n']:,}")
    put("emo/corpora", len(d["corpora"]))
    put("emo/seen", len(d["seen"].get("e2v", [])))
    held = [c for c in d["corpora"] if c not in set(d["seen"].get("e2v", []))]
    put("emo/held_n", f"{sum(d['corpora'][c] for c in held):,}")
    put("emo/target", pct(d["target_precision"]))
    for k, m in d["models"].items():
        kk = k.replace("+", "_")
        put(f"emo/{kk}/acc", fx(m["acc"], 2)); put(f"emo/{kk}/uar", fx(m["uar"], 2))
        put(f"emo/{kk}/held_acc", fx(m["held_out"]["acc"], 2)); put(f"emo/{kk}/held_uar", fx(m["held_out"]["uar"], 2))
        for c in ("jl_corpus", "pavoque", "nemo", "nonverbaltts"):
            put(f"emo/{kk}/{c}", fx(m["per_corpus"].get(c, {}).get("acc"), 2))
        for lab, t in m["thresholds"].items():
            if t:
                put(f"emo/{kk}/{lab}/t", fx(t["threshold"], 2))
                put(f"emo/{kk}/{lab}/p_prior", fx(t["precision_at_prior"], 2))
                put(f"emo/{kk}/{lab}/p_bal", fx(t["precision_balanced"], 2))
                put(f"emo/{kk}/{lab}/recall", fx(t["recall"], 2))
    for lab, v in d["priors"].items():
        put(f"emo/prior/{lab}", pct(v))


NV_ENCODERS = ("whisper", "wavlm", "ast")
NV_RULE = '{"floor_db": 2}'             # the candidate rule the pipeline ships (melati.nv_gaps FLOOR_DB)
NV_TAGGED = ("breath", "laugh", "cough")    # the classes test can measure, so the only ones tagged


def nv_heads():
    """Melati's own non-verbal heads (nonverbal/): what they trained on, how each scores on clips nothing trained
    on, the gap protocol beside Qwen3-Omni's (same candidates, same calibration, same scoring), PodcastFillers
    through the pipeline, and the AudioSet audit of the tags PodcastFillers has no label for."""
    ms = J("nonverbal/manifest_stats.json") or {}
    for split in ("train", "validation", "test"):
        for corpus in ("podcastfillers", "vocalsound"):
            block = ms.get(f"{corpus}/{split}") or {}
            put(f"nvh/n/{corpus}/{split}", block and f"{sum(block.values()):,}")
    h = J("nonverbal/head_whisper.json") or {}
    by = {}
    for k, v in (h.get("train") or {}).items():
        by[k.split("/")[0]] = by.get(k.split("/")[0], 0) + v
    for corpus, key in (("pf_cands", "pfc"), ("nvtts_cands", "nvc"), ("podcastfillers", "pf"), ("vocalsound", "vs")):
        put(f"nvh/n/{key}", by.get(corpus) and f"{by[corpus]:,}")
    put("nvh/n/train", by and f"{sum(by.values()):,}")
    for tag, suffix in (("nvh", ""), ("nvhe", "_events")):
        for enc in NV_ENCODERS:
            r = (J(f"nonverbal/head_{enc}{suffix}.json") or {}).get("test", {}).get("all")
            if r:
                put(f"{tag}/{enc}/f1", fx(r["macro_f1"], 2))
                for lab, m in r["per_class"].items():
                    put(f"{tag}/{enc}/{lab.replace(' ', '_')}/f1", fx(m["f1"], 2))
        g = J(f"nonverbal/nonverbaltts_gaps_heads{suffix}.json")
        if g:
            put(f"{tag}/cands", f"{g['candidates']:,}")
            for name, v in g["variants"].items():
                key = "mix" if "+" in name else name
                for c, t in v["thresholds"].items():
                    if t:
                        put(f"{tag}/thr/{key}/{c}", fx(t["threshold"], 2))
                for c, r in v["calibrated"].items():
                    put(f"{tag}/gap/{key}/{c}/tagp", pct(r.get("tag_precision")))
                    put(f"{tag}/gap/{key}/{c}/tagr", pct(r.get("tag_recall")))
    # the gap finder: why test breaths had no candidate under the old rule and the new one (nonverbal/gap_rule.py)
    for key in ("old", "new"):
        d = J(f"nonverbal/gap_diagnose_test_{key}.json") or {}
        why = (d.get("breath") or {}).get("why") or {}
        n = sum(why.values())
        if n:
            for k, tag in (("found", "found"), ("no gap", "nogap"), ("too brief", "brief"), ("too quiet", "quiet")):
                put(f"gap/{key}/{tag}", pct(why.get(k, 0) / n))
                put(f"gap/{key}/{tag}/n", f"{why.get(k, 0):,}")
            q = d["breath"].get("quiet_margin_db") or []
            put(f"gap/{key}/quiet_db", q and fx(float(np.median(q)), 1))
    sw = J("nonverbal/gap_sweep_test.json") or {}
    for key, rule in (("old", "{}"), ("new", NV_RULE)):        # "{}" ran before the defaults changed: the old rule
        if rule in sw:
            put(f"gap/{key}/per_clip", fx(sw[rule]["per_clip"], 1))
            put(f"gap/{key}/candr", pct(sw[rule]["candidate_recall"].get("breath")))
    for key, rel in (("nv3", "gap_eval_v3head"), ("nvf", "gap_eval_rel2")):
        # nv3: the new rule with the head retrained on its candidates (VocalSound in); nvf: the released head, which
        # the pipeline ships (PodcastFillers' CC BY episodes, NonverbalTTS, COUGHVID)
        ev = (J(f"nonverbal/{rel}.json") or {}).get(NV_RULE)
        if not ev:
            continue
        for c, r in ev["test"].items():
            put(f"{key}/{c}/tagp", pct(r.get("tag_precision")))
            put(f"{key}/{c}/tagr", pct(r.get("tag_recall")))
        for c in NV_TAGGED:
            t = ev["thresholds"].get(c)
            put(f"{key}/thr/{c}", t and fx(t["threshold"], 2))
    final = (J("nonverbal/gap_eval_rel2.json") or {}).get(NV_RULE)
    omni = (J("nonverbal/nonverbaltts_gaps.json") or {}).get("test", {}).get("calibrated", {}).get("laugh", {})
    head = (final or {}).get("test", {}).get("laugh", {})
    if omni.get("tag_recall") and head.get("tag_recall"):
        put("nvh/laugh_x", fx(head["tag_recall"] / omni["tag_recall"], 1))      # laughs found, head over Qwen3-Omni
    for key, rel in (("nvw", f"podcastfillers_nv{NV_SHIP}"), ("nvp", "podcastfillers_nvrel2"),
                     ("nvg", "podcastfillers_nvrel4pf"), ("nvw3", "podcastfillers_nvwhisper3"),
                     ("nvw2", "podcastfillers_nvwhisper"),
                     ("nvh", "podcastfillers_nvheads"),
                     ("nvhe", "podcastfillers_nvheads_events"), ("rel", "podcastfillers_rel")):
        pf = J(f"fillers/{rel}.json")
        if not pf:
            continue
        un = pf.get("unmatched_predictions_overlap") or {}
        for scope, block in (pf.get("scopes") or {}).items():
            for cls, m in block.items():
                put(f"fill/{key}/{scope}/{cls}/p", pct(m.get("precision"), 1))
                put(f"fill/{key}/{scope}/{cls}/r", pct(m.get("recall"), 1))
                put(f"fill/{key}/{scope}/{cls}/pred", m.get("pred") is not None and f"{m['pred']:,}")
        for cls in ("laughter", "breath"):
            m = (pf.get("scopes") or {}).get("inside", {}).get(cls) or {}
            if not m.get("pred"):
                continue
            hit = round((m.get("precision") or 0) * m["pred"])
            wrong = sum(v for k, v in (un.get(cls) or {}).items() if k != "(no label)")
            put(f"fill/{key}/lab/{cls}/p", pct(hit / max(hit + wrong, 1), 0))       # where PodcastFillers has a label
            put(f"fill/{key}/unl/{cls}", f"{(un.get(cls) or {}).get('(no label)', 0):,}")
    ev = J("compare/pilot_events.json") or {}             # tags in the 200-podcast pilot's export, per labeller
    for key, tag in (("qwen3_omni", "qwen"), ("head_old_rule", "old"), ("head_vocalsound", "vs"), ("head_rel2", "prev"),
                     ("head", "head")):
        r = ev.get(key)
        if r:
            for kind, v in r["events"].items():
                put(f"pev/{tag}/{kind}", f"{v:,}")
                put(f"pev/{tag}/{kind}/h", fx(r["per_hour"][kind], 0 if r["per_hour"][kind] >= 10 else 1))
            put("pev/hours", fx(r["hours"], 1))
    a = J(f"fillers/audit_nv_tags_{NV_SHIP}.json") or J("fillers/audit_nv_tags_rel2.json") or {}
    for key, grp in (("unl", "breath/unlabelled"), ("hand", "breath/control"), ("matched", "breath/matched"),
                     ("words", "words/control")):
        r = a.get(grp)
        if r:
            put(f"audit/breath/{key}", pct(r["breath_like"]))
            put(f"audit/breath/{key}/n", f"{r['n']:,}")
            put(f"audit/breath/{key}/speech", fx(r["mean_Speech"], 2))
    for key, grp in (("unl", "laughter/unlabelled"), ("hand", "laughter/control")):
        for tag, src in (("ship", a), ("gap", J("fillers/audit_nv_tags_rel4pf.json") or {}),
                         ("prev", J("fillers/audit_nv_tags_rel2.json") or {})):
            r = src.get(grp)
            if r:
                put(f"audit/laugh/{tag}/{key}", fx(r["mean_Laughter"], 3))
                put(f"audit/laugh/{tag}/{key}/n", f"{r['n']:,}")
                put(f"audit/laugh/{tag}/{key}/gasp", pct(r["top1"].get("Gasp", 0) / r["n"]))


NV_SHIP = "rel4f"            # the pipeline run with the released model: gap head rel4 (breaths), frame head v3


def nv_release():
    """The released non-verbal model: why NonverbalTTS left its training, what calibrating on PodcastFillers instead
    gives, and the frame head (nonverbal/frames.py) for laughs and coughs over speech, on every test set."""
    ev = J("nonverbal/gap_eval_rel2nonv.json") or {}
    r = (ev.get(NV_RULE) or {})
    for c in ("breath", "laugh"):
        t = (r.get("thresholds") or {}).get(c)
        put(f"nonv/thr/{c}", t and fx(t["threshold"], 2))
        put(f"nonv/nv/{c}/tagr", pct((r.get("test") or {}).get(c, {}).get("tag_recall")))
    for c in ("breath", "laugh", "cough"):                       # the previous release, which trained on NonverbalTTS
        x = ((J("nonverbal/gap_eval_rel2.json") or {}).get(NV_RULE) or {}).get("test", {}).get(c) or {}
        put(f"prev/nv/{c}/tagr", pct(x.get("tag_recall"))); put(f"prev/nv/{c}/tagp", pct(x.get("tag_precision")))
    cal = (J("nonverbal/gap_eval_rel4pf.json") or {}).get(NV_RULE, {}).get("thresholds") or {}
    for c in ("breath", "laugh"):
        if cal.get(c):
            put(f"rel/thr/{c}", fx(cal[c]["threshold"], 2))
            put(f"rel/cal/{c}/p", pct(cal[c]["precision"])); put(f"rel/cal/{c}/r", pct(cal[c]["recall"]))
    cv = (J("nonverbal/gap_curve_rel4.json") or {}).get("curves", {}).get("test", {})
    if cal.get("breath") and cv:
        x = cv["breath"][str(cal["breath"]["threshold"])]
        put("rel/nv/breath/tagr", pct(x["tag_recall"])); put("rel/nv/breath/tagp", pct(x["tag_precision"]))
        x = cv["laugh"][str(cal["laugh"]["threshold"])]
        put("rel/nv/laugh/tagr", pct(x["tag_recall"])); put("rel/nv/laugh/tagp", pct(x["tag_precision"]))
    h = J("nonverbal/head_whisper_rel4.json") or {}
    by = {}
    for k, v in (h.get("train") or {}).items():
        by[k.split("/")[0]] = by.get(k.split("/")[0], 0) + v
    for corpus, key in (("ami_cands", "amic"), ("ami_unmarked", "amiu"), ("coswara", "coswara"),
                        ("coughvid", "coughvid")):
        put(f"rel/n/{key}", by.get(corpus) and f"{by[corpus]:,}")
    put("rel/n/train", by and f"{sum(by.values()):,}")
    # AMI's test meetings: where its laughs and coughs are, and what each model finds
    for tag, f in (("prev", "ami_eval_rel2"), ("gap", "ami_eval_rel4pf")):
        a = (J(f"nonverbal/{f}.json") or {}).get("test", {}).get("nonverbaltts_thresholds") or {}
        for c in ("laugh", "cough"):
            x = a.get(c) or {}
            if x:
                put(f"ami/{tag}/{c}/r", pct(x.get("recall"))); put(f"ami/{tag}/{c}/p", pct(x.get("precision")))
                put(f"ami/{c}/n", f"{x['marks']:,}")
                put(f"ami/{c}/nocand_speech", pct(x["no_candidate_in_speech"] / x["marks"]))
                put(f"ami/{c}/with_cand", pct(x["with_candidate"] / x["marks"]))
    fe = J("nonverbal/frames3_eval_pf.json") or {}
    if fe:
        lt = (fe.get("podcastfillers") or {}).get("threshold")
        ct = fe["ami"]["cough"]["threshold"]
        put("frm/thr/laugh", lt and fx(lt, 2)); put("frm/thr/cough", ct and fx(ct, 3))
        al = fe["ami"]["laugh"].get("test_at_pf_threshold") or fe["ami"]["laugh"]["test"]
        ac = fe["ami"]["cough"]["test"]
        for c, x in (("laugh", al), ("cough", ac)):
            put(f"frm/ami/{c}/r", pct(x["recall"])); put(f"frm/ami/{c}/p", pct(x["precision"]))
            put(f"frm/ami/{c}/rs", pct(x["recall_in_speech"]))
        pf = (fe.get("podcastfillers") or {}).get("test") or {}
        put("frm/pf/laugh/r", pct(pf.get("recall"))); put("frm/pf/laugh/p", pct(pf.get("precision")))
        put("frm/pf/laugh/n", pf.get("refs") and f"{pf['refs']:,}")
        put("frm/pf/laugh/cal_p", pct(((fe.get("podcastfillers") or {}).get("validation") or {}).get("precision")))
    sw = J("nonverbal/frames_sweep_pf.json")       # laughs at every threshold, through the pipeline (sweep_frames.py)
    if sw and fe:
        ta, tp = fe["ami"]["laugh"]["threshold"], (fe.get("podcastfillers") or {}).get("threshold")
        put("frm/ds/thr", fx(ta, 2))
        for k, x in (("ds", sw["laugh"].get(str(ta))), ("ship", sw["laugh"].get(str(tp))),
                     ("prev", sw["others"]["previous release"]), ("omni", sw["others"]["Qwen3-Omni"])):
            if x:
                put(f"frm/sweep/{k}/r", pct(x["recall"])); put(f"frm/sweep/{k}/p", pct(x["precision_labelled"]))
                put(f"frm/sweep/{k}/r1", pct(x["recall"], 1))
    fn = (J("nonverbal/frames3_nvtts.json") or {}).get("test") or {}
    for c, t in (("laugh", fe and (fe.get("podcastfillers") or {}).get("threshold")),
                 ("cough", fe and fe["ami"]["cough"]["threshold"])):
        x = (fn.get(c) or {}).get(str(t)) if t else None
        if x:
            put(f"frm/nv/{c}/r", pct(x["recall"])); put(f"frm/nv/{c}/p", pct(x["precision"]))
            put(f"frm/nv/{c}/hyp", x["hyp"])
    v4 = J("nonverbal/frames4_eval_pf.json") or {}
    if v4:                                                     # the phone-recorded coughs added: they did not help
        put("frm4/ami/cough/r", pct(v4["ami"]["cough"]["test"]["recall"]))
        put("frm4/ami/cough/p", pct(v4["ami"]["cough"]["test"]["precision"]))
    d = J("nonverbal/gap_diagnose_test_new.json") or {}
    why = (d.get("laugh") or {}).get("why") or {}
    if why:
        put("gap/new/laugh/nogap/n", why.get("no gap", 0)); put("gap/new/laugh/n", sum(why.values()))


def nonverbal():
    g = J("nonverbal/nonverbaltts_gaps.json")
    if g:
        put("nv/test_clips", g["test"]["clips"])
        put("nv/calib_clips", g["calibration"]["clips"])
        put("nv/target", pct(g["calibration"]["target_precision"]))
        put("nv/test_cands", sum(g["test"]["labels"].values()))
        for c, r in g["test"]["calibrated"].items():
            put(f"nv/gap/{c}/tagp", pct(r.get("tag_precision"))); put(f"nv/gap/{c}/tagr", pct(r.get("tag_recall")))
            put(f"nv/gap/{c}/candr", pct(r.get("candidate_recall")))
            put(f"nv/gap/{c}/ref", r.get("ref"))
        for c, r in g["test"]["argmax"].items():
            put(f"nv/gaparg/{c}/tagp", pct(r.get("tag_precision"))); put(f"nv/gaparg/{c}/tagr", pct(r.get("tag_recall")))
            put(f"nv/gaparg/{c}/candr", pct(r.get("candidate_recall")))
        for c, t in g["calibration"]["thresholds"].items():
            if t:
                put(f"nv/thr/{c}", fx(t["threshold"], 2))
    nv_heads()
    nv_release()
    for key, tag in (("nonverbaltts_omni", "omni"), ("nonverbaltts_omni_breath", "omnib"), ("nonverbaltts_omni_strict", "omnis")):
        d = J(f"nonverbal/{key}.json")
        if not d:
            continue
        for c, r in d["per_class"].items():
            put(f"nv/{tag}/{c}/p", pct(r["precision"])); put(f"nv/{tag}/{c}/r", pct(r["recall"]))
            put(f"nv/{tag}/{c}/place", pct(r.get("placement")))
            put(f"nv/{tag}/{c}/fp", r.get("fp"))
    panns = J("nonverbal/nonverbaltts_panns.json")
    if panns:
        rt = panns["reference_tags"]
        for c, n in rt.items():
            put(f"nv/ref/{c}", n)
        best = {}
        for f, cls in panns["by_floor"].items():
            for c, r in cls.items():
                f1 = 2 * r["precision"] * r["recall"] / max(r["precision"] + r["recall"], 1e-9)
                if c not in best or f1 > best[c][0]:
                    best[c] = (f1, r)
        for c, (_, r) in best.items():
            put(f"nv/panns/{c}/p", pct(r["precision"])); put(f"nv/panns/{c}/r", pct(r["recall"], 1))


def dataset():
    """The published dataset (its stats.json: a sample cut from the run's first shards, scripts/repack_release.py), the
    run it was cut from, the check of the first release (deploy/box_release_check.sh; scripts/release_summary.py keeps
    the counts), the full run's throughput (scripts/full_timeline.py) and the batched encoders' check
    (scripts/check_ssl_batching.py)."""
    num = lambda v, nd=1: f"{v:,.0f}" if v >= 100 else f"{v:.{nd}f}"            # noqa: E731
    v1 = J("dataset/stats.json")                       # the first release: the run's first 108 shards
    d = J("release/sample_stats.json") or v1
    if d:
        put("ds/recs", f"{d['release_recordings']:,}"); put("ds/src_recs", f"{d['source_recordings']:,}")
        put("ds/hours", num(d["hours"])); put("ds/segments", f"{d['segments']:,}"); put("ds/speakers", f"{d['speakers']:,}")
        if "windowed" in d:
            put("ds/win/recs", f"{d['windowed']['recordings']:,}"); put("ds/win/h", num(d["windowed"]["hours"], 0))
        put("ds/empty", d["empty_source_files"])
        put("ds/gib", num(d["parquet_gib"])); put("ds/shards", d["shards"])
        for k, h in d["hours_by_language"].items():
            put(f"ds/lang/{k}/h", f"{h:,.0f}" if h >= 10 else f"{h:.1f}")
            put(f"ds/lang/{k}/share", pct(h / d["hours"], 1))
        for k, v in d["events_per_hour"].items():
            put(f"ds/ev/{k.split()[-1]}/ph", f"{v:.1f}" if v >= 1 else f"{v:.2f}")     # "clears throat" -> throat
        for k, v in (d.get("delivery_per_hour") or {}).items():
            put(f"ds/dlv/{k}/ph", f"{v:.2f}")
        put("ds/fill/ph", f"{d['fillers_per_hour']:.0f}")
        for k, v in d["emotion_spans"].items():
            put(f"ds/emo/{k}/ph", f"{v / d['hours']:.1f}")
        put("ds/laughs_over", pct(d["laughs_over_speech"] / max(d["events"].get("laughs", 0), 1)))
        put("ds/emilia/h", num(d["emilia_filter"]["hours"])); put("ds/emilia/segs", f"{d['emilia_filter']['segments']:,}")
        put("ds/emilia/share", pct(d["emilia_filter"]["hours"] / d["hours"]))
        put("ds/mos50", f"{d['mos']['50']:.2f}"); put("ds/dnsmos50", f"{d['dnsmos']['50']:.2f}")
        put("ds/dur50", f"{d['duration_s']['50']:.1f}")
        put("ds/vocal", pct(d["audio_version"].get("vocal", 0) / d["segments"]))
        if "squeezed" in d:
            put("ds/squeezed", pct(d["squeezed"]["segments"] / d["segments"], 1))
        snd, sn = d.get("sound_tags") or {}, d.get("sounds") or {}
        if snd and sn:                             # the sounds stage: its point tags and the `sounds` column
            put("ds/snd/music/ph", f"{d['sound_tags_per_hour'].get('music', 0):.1f}")
            others = sorted(((k, v) for k, v in snd.items() if k != "music"), key=lambda kv: -kv[1])
            put("ds/snd/other/n", f"{sum(v for _, v in others):,}")
            put("ds/snd/other/kinds", ", ".join(f"{k} {v:,}" for k, v in others[:4])
                + (f", and {len(others) - 4} more kinds" if len(others) > 4 else ""))
            put("ds/snd/kinds", str(len(snd)))
            put("ds/snd/rows", f"{d['rows_with_sound_tags']:,}")
            put("ds/snd/music_share", pct(sn["music_rows"] / d["segments"]))
            put("ds/snd/music_mix_share", pct(sn["music_by_audio_version"].get("mix", 0) / max(sn["music_rows"], 1)))
        # the run the sample was cut from: what was processed, and what the export left out of it by rule
        pr = d.get("processed") or (v1 and {"recordings": v1["release_recordings"], "segments": v1["segments"],
                                            "hours": v1["hours"], "source_hours": v1["release_source_hours"],
                                            "left_out": v1.get("left_out") or {}})
        if pr:
            put("run/recs", f"{pr['recordings']:,}"); put("run/rows", f"{pr['segments']:,}")
            put("run/hours", num(pr["hours"])); put("run/src_h", num(pr["source_hours"]))
            put("run/kept", pct(pr["hours"] / pr["source_hours"]))
            lo = pr.get("left_out") or {}
            n, h = sum(v["segments"] for v in lo.values()), sum(v["hours"] for v in lo.values())
            put("run/left/n", f"{n:,}"); put("run/left/h", f"{h:.1f}"); put("run/left/share", pct(n / (n + pr["segments"]), 1))
            for k, v in lo.items():
                put(f"run/left/{k}/n", f"{v['segments']:,}")
        rp, lo = d.get("repack") or {}, d.get("left_out") or {}
        if rp:                                     # what the re-pack changed in the sample's rows
            put("ds/fix/text/n", f"{lo.get('text_not_clip', {}).get('segments', 0):,}")
            put("ds/fix/fillers", f"{rp['fillers_split']:,}"); put("ds/fix/neighbours", f"{rp['neighbours_renamed']:,}")
    if v1:                                         # the first release, as it was
        put("v1/shards", v1["shards"]); put("v1/gib", f"{v1['parquet_gib']:,.0f}")
        put("v1/speakers", f"{v1['speakers']:,}")
    release_check()
    emotion_retrain()
    t = J("dataset/timeline.json")
    if t:
        put("ds/run/wall_h", f"{t['wall_h']:.0f}"); put("ds/run/xrt", f"{t['x_realtime']:.0f}")
        put("ds/run/recs", f"{t['recordings']:,}"); put("ds/run/audio_h", f"{t['audio_h']:,.0f}")
        put("ds/run/peak_xrt", f"{max(p['x_realtime'] or 0 for p in t['points']):.0f}")
    s = J("dataset/ssl_batching.json")
    if s:
        e = s["encoders"]
        put("ds/ssl/clips", s["clips"]); put("ds/ssl/w2v", f"{e['w2vbert']['speedup']:.1f}")
        put("ds/ssl/wavlm", f"{e['wavlm']['speedup']:.1f}")
        put("ds/ssl/cos", f"{min(v['feature_min_cosine'] for v in e.values()):.4f}")
        put("ds/ssl/p", f"{max(v['prob_max_abs_diff'] for v in e.values()):.3f}")


def conversations():
    """The conversation rows: the published sample's recordings run again with the conv stage
    (deploy/box_conv_sample.sh; scripts/conv_summary.py keeps the counts and the same rows under other settings)."""
    d = J("conversations/sample.json")
    if not d or not d["conversations"].get("rows"):
        return
    num = lambda v, nd=1: f"{v:,.0f}" if v >= 100 else f"{v:.{nd}f}"            # noqa: E731
    c, sg = d["conversations"], d["segments"]
    put("conv/recs", f"{sg['release_recordings']:,}"); put("conv/seg/n", f"{sg['segments']:,}")
    put("conv/seg/h", num(sg["hours"])); put("conv/seg/dur50", f"{d['segment_duration_s']['50']:.1f}")
    put("conv/rows", f"{c['rows']:,}"); put("conv/hours", num(c["hours"])); put("conv/in_recs", f"{c['recordings']:,}")
    put("conv/share", pct(c["share_of_segment_hours"]))
    for q in ("10", "50", "90"):
        put(f"conv/dur{q}", f"{c['duration_s'][q]:.0f}"); put(f"conv/turns{q}", f"{c['turns'][q]:.0f}")
    put("conv/multi/rows", f"{c['two_or_more']['rows']:,}"); put("conv/multi/h", num(c["two_or_more"]["hours"]))
    put("conv/multi/share", pct(c["two_or_more"]["rows"] / c["rows"]))
    put("conv/single/share", pct(1 - c["two_or_more"]["rows"] / c["rows"]))
    put("conv/segs", f"{c['segments']:,}"); put("conv/added", f"{c['added_turns']:,}")
    put("conv/overlaps", f"{c['overlaps']:,}"); put("conv/overlap/h", f"{c['overlap_hours']:.2f}")
    put("conv/overlap/rows", pct(c["rows_with_overlap"] / c["rows"]))
    put("conv/pause/h", num(c["pause_hours"])); put("conv/pause/share", pct(c["pause_hours"] / c["hours"]))
    put("conv/pause/tags", f"{c['pauses_tagged']:,}"); put("conv/pause/ph", f"{c['pauses_tagged'] / c['hours']:.0f}")
    be = c.get("between_events") or {}
    put("conv/between/n", f"{sum(be.values()):,}")
    noun = {"laughs": ("laugh", "laughs"), "breathes": ("breath", "breaths"), "coughs": ("cough", "coughs"),
            "sniffs": ("sniff", "sniffs"), "clears throat": ("throat clearing", "throat clearings")}
    said = [f"{v:,} {noun.get(k, (k, k))[v != 1]}" for k, v in sorted(be.items(), key=lambda kv: -kv[1])]
    put("conv/between/kinds", (", ".join(said[:-1]) + " and " + said[-1]) if len(said) > 1 else (said[0] if said else "none"))
    nw = c.get("not_written") or {}
    refused = sum(v for k, v in nw.items() if k not in ("unowned", "overlap", "inside_a_row", "segment_left_out",
                                                        "items", "items_in_rows"))
    put("conv/piece/refused", f"{refused:,}"); put("conv/piece/unowned", f"{nw.get('unowned', 0):,}")
    put("conv/piece/inside", f"{nw.get('inside_a_row', 0):,}"); put("conv/seg/left", f"{nw.get('segment_left_out', 0):,}")
    for name, s in (d.get("settings") or {}).items():
        put(f"conv/set/{name}/rows", f"{s['rows']:,}"); put(f"conv/set/{name}/h", num(s["hours"]))
        put(f"conv/set/{name}/share", pct(s["share_of_segment_hours"])); put(f"conv/set/{name}/dur50", f"{s['duration_s']['50']:.0f}")
        put(f"conv/set/{name}/multi", pct(sum(v for k, v in s["speakers"].items() if int(k) >= 2) / max(s["rows"], 1)))
    r = d.get("run")
    if r and r.get("stage_seconds"):
        tot = sum(r["stage_seconds"].values())
        put("conv/run/conv_share", pct(r["stage_seconds"].get("conv", 0) / max(tot, 1e-9), 1))


def emotion_retrain():
    """The five heads trained a second time from the same corpora (results/emotion/retrain/compare_v1.json): the
    released heads are these, and the dataset was tagged with the first."""
    c = J("emotion/retrain/compare_v1.json")
    if not c:
        return
    old, new = c["old"], c["new"]
    put("emo4/ens/uar", fx(new["average"]["seven"]["held_out_uar"]))
    d = [abs(new["heads"][k]["held_out_all"] - old["heads"][k]["held_out_all"]) for k in old["heads"]]
    put("emo4/head/maxdiff", fx(max(d)))
    t0, t1 = old["average"]["seven"]["thresholds"], new["average"]["seven"]["thresholds"]
    put("emo4/thr/maxdiff", fx(max(abs(t1[k] - t0[k]) for k in t0 if t0[k] is not None and t1.get(k) is not None), 2))


def text_check(path, pre):
    """One transcript check's numbers under a prefix: the first release's (rc) and the full release's (rcf)."""
    t = (J(path) or {}).get("release")
    if t:
        put(f"{pre}/suspect", f"{t['suspect_rows']:,}"); put(f"{pre}/suspect/bad", f"{t['suspect_rows_whose_text_is_not_their_clip']:,}")
        put(f"{pre}/suspect/share", pct(t["suspect_rows_whose_text_is_not_their_clip"] / t["suspect_rows"]))
        put(f"{pre}/control", f"{t['control_rows']:,}"); put(f"{pre}/control/bad", t["control_rows_whose_text_is_not_their_clip"])
        put(f"{pre}/control/share", pct(t["control_rows_whose_text_is_not_their_clip"] / t["control_rows"], 1))
        put(f"{pre}/rows", f"{d['rows']:,}" if (d := J(path)) else None)
        put(f"{pre}/bad", f"{t['suspect_rows_whose_text_is_not_their_clip'] + t['control_rows_whose_text_is_not_their_clip']:,}")
        put(f"{pre}/neighbour", f"{t['by_kind']['a neighbour\'s text'] + t['control_by_kind'].get('a neighbour\'s text', 0):,}")
        put(f"{pre}/est/rows", f"{t['estimated_in_the_release']:,}"); put(f"{pre}/est/share", f"{t['estimated_share_of_rows_pct']:.1f}\\%")
        for k, v in t["suspect_by_reason"].items():
            put(f"{pre}/why/{k}", f"{v:,}"); put(f"{pre}/why/{k}/bad", f"{t['by_reason'][k]:,}")
        ba = t["by_align_score"]
        lo, hi = ba["0-0.3"], ba["0.8-1.01"]
        put(f"{pre}/align/lo", pct(lo["not_their_clip"] / lo["suspect_rows"])); put(f"{pre}/align/hi", pct(hi["not_their_clip"] / hi["suspect_rows"]))
        sw = t["stock_whisper_sides_with"]
        put(f"{pre}/stock/clip", pct(sw["the clip"] / (sw["the clip"] + sw["the text"])))
        put(f"{pre}/rows/share", pct(t["suspect_rows"] / (t["suspect_rows"] + t["rest_rows"]), 1))
        put(f"{pre}/neighbour/control", t["control_by_kind"].get("a neighbour's text", 0))
        put(f"{pre}/stock/text", pct(sw["the text"] / (sw["the clip"] + sw["the text"])))


def release_check():
    """The check of the first release (results/release/, written by scripts/release_summary.py from the box's
    release_check folder): the rows whose text is not what their audio says, what the ASR server does under load at each
    --max-num-seqs, the same probe of the diarization server, the other faults, and how the sample was chosen."""
    text_check("release/text_check.json", "rc")
    text_check("release_full/release_text_check.json", "rcf")
    f = J("release/followup.json")
    if f:
        put("rc/neigh_ids", f"{f['neighbour_ids_not_in_release']['rows_with_either']:,}")
        put("rc/fillers_multi", f"{f['fillers_of_several_tokens']['words']:,}")
        put("rc/repeated", f["repeated_recordings"]["recordings_that_repeat_another"])
        e = f.get("emotion_by_speaker", {}).get("happy")
        if e:
            put("rc/happy/speakers", f"{e['big_speakers_over_half_tagged']:,}"); put("rc/happy/of", f"{f['emotion_by_speaker']['speakers_with_300_words']:,}")
            put("rc/happy/share", f"{e['their_share_of_the_tag_pct']:.0f}\\%")
    p = J("release/server_probe.json")
    if p:
        for name, v in p.items():
            lv = v["levels"]
            put(f"probe/{name}/asked", f"{v['clips'] * len(lv):,}")
            put(f"probe/{name}/swapped", sum(x["of_them_another_clips_answer"] for x in lv.values()))
            put(f"probe/{name}/s", f"{sum(x['seconds'] for x in lv.values()) / len(lv):.0f}")
            for k, x in lv.items():
                put(f"probe/{name}/{k}", x["of_them_another_clips_answer"])
        v = p["seqs256"]
        put("probe/clips", f"{v['clips']:,}"); put("probe/alone", f"{v['one_at_a_time_twice_identical']:,}")
        put("probe/levels", " to ".join((min(v["levels"], key=int), max(v["levels"], key=int))))
    dp = J("release/diar_probe.json")
    if dp:
        put("dprobe/clips", dp["clips"]); put("dprobe/alone", dp["one_at_a_time_twice_identical"])
        put("dprobe/asked", f"{sum(x['asked'] for x in dp['levels'].values()):,}")
        put("dprobe/swapped", sum(x["of_them_another_clips_answer"] for x in dp["levels"].values()))
        put("dprobe/past", sum(x["ends_past_its_audio"] for x in dp["levels"].values()))
    sel = J("release/selection.json")
    if sel:
        put("sel/labels", sel["holds"]["audioset_labels"]); put("sel/labels/all", sel["of"]["audioset_labels"])
        put("sel/labels/chance", sel["by_chance"]["audioset_labels"])
        put("sel/of_recs", f"{sel['of']['recordings']:,}"); put("sel/min_p", f"{sel['min_p']:g}")
        put("sel/chance/h", f"{sel['by_chance']['hours']:.1f}")
        put("sel/eff", f"{sel['holds']['audioset_labels_effective']:.1f}"); put("sel/eff/all", f"{sel['of']['audioset_labels_effective']:.1f}")
        put("sel/tags", sel["holds"]["sound_tags"]); put("sel/tags/chance", sel["by_chance"]["sound_tags"])


def emilia_nv():
    """Melati beside NVSpeech on Emilia-NV's clips (scripts/emilia_nv_compare.py merge): the dataset's settings and the
    looser ones that also tag sighs and crying. The whole set once the run is over, else the part measured so far."""
    rel = newest("emilia_nv/compare_release.json", "emilia_nv/compare_28k_release.json")
    cand = newest("emilia_nv/compare_candidates.json", "emilia_nv/compare_28k_candidates.json")
    if not rel:
        return
    put("nvc/clips", f"{rel['clips']:,}")
    put("nvc/total", f"{rel['clips'] + rel['unfinished'] + rel['errors']:,}")
    put("nvc/norows", f"{rel['no_rows']:,}")
    for tag, d in (("rel", rel), ("cand", cand)):
        for kind, v in (d or {}).get("shared", {}).items():
            k = kind.replace(" ", "_")
            put(f"nvc/{tag}/{k}/nr", pct(v["nv_rate"], 1)); put(f"nvc/{tag}/{k}/mr", pct(v["melati_rate"], 1))
            put(f"nvc/{tag}/{k}/p", pct(v["melati_precision"]) if v["melati_precision"] is not None else "--")
            put(f"nvc/{tag}/{k}/r", pct(v["melati_recall"]))
            put(f"nvc/{tag}/{k}/k", fx(v["kappa"], 2))
    under = rel["melati_under_nv_tag"]
    put("nvc/laugh_happy", pct(under["Laughter"]["melati"]["happy"]["rate"]))
    put("nvc/laugh_happy_lift", f"{under['Laughter']['melati']['happy']['lift']:.1f}")
    put("nvc/cough_throat_lift", f"{under['Cough']['melati']['clears throat']['lift']:.0f}")
    put("nvc/sigh_sad_lift", f"{under['Sigh']['melati']['sad']['lift']:.1f}")
    if cand:
        th = cand["config"]["audioset_thresholds"]
        put("nvc/cand/thr/sigh", fx(th["sigh"], 2)); put("nvc/cand/thr/cry", fx(th["cry"], 2))
        put("nvc/cand/thr/cough", fx(th["cough"], 2))
        put("nvc/cand/sigh_lift", f"{cand['melati_under_nv_tag']['Sigh']['melati']['sighs']['lift']:.0f}")


def scribe():
    """Melati beside ElevenLabs Scribe v1's audio events on TTS-AGI/EN_Emilia_Yodas_ScribeEvents (the same compare
    script, Scribe's events in place of NVSpeech's tags), at the dataset's settings."""
    rel = J("scribe/compare_release.json")
    if not rel:
        return
    put("sc/clips", f"{rel['clips']:,}")
    put("sc/norows", f"{rel['no_rows']:,}")
    for kind, v in rel["shared"].items():
        k = kind.replace(" ", "_")
        put(f"sc/{k}/nr", pct(v["nv_rate"], 1)); put(f"sc/{k}/mr", pct(v["melati_rate"], 1))
        put(f"sc/{k}/p", pct(v["melati_precision"]) if v["melati_precision"] is not None else "--")
        put(f"sc/{k}/r", pct(v["melati_recall"]))
        put(f"sc/{k}/k", fx(v["kappa"], 2))
    under = rel["melati_under_nv_tag"]
    put("sc/cough_lift", f"{under['Cough']['melati']['coughs']['lift']:.0f}")
    put("sc/sniff_lift", f"{under['Sniff']['melati']['sniffs']['lift']:.0f}")
    put("sc/throat_lift", f"{under['ClearsThroat']['melati']['clears throat']['lift']:.0f}")
    put("sc/gasp_surprised_lift", f"{under['Gasp']['melati']['surprised']['lift']:.1f}")
    put("sc/laugh_happy", pct(under["Laughter"]["melati"]["happy"]["rate"]))


def full_release():
    """The published dataset: every recording of the source through the corrected pipeline (2026-12-03, six boxes),
    its segment rows (scripts/expressive_summary.py's copy of the pack's stats.json, no example rows) and its
    conversation rows (results/conversations/full.json)."""
    s = J("release/full_stats.json")
    if not s:
        return
    put("full/src_recs", f"{s['source_recordings']:,}"); put("full/recs", f"{s['recordings_with_rows']:,}")
    put("full/src_h", f"{s['release_source_hours']:,.0f}")
    put("full/segments", f"{s['segments']:,}"); put("full/hours", f"{s['hours']:,.0f}")
    put("full/kept", pct(s["hours"] / s["release_source_hours"]))
    put("full/speakers", f"{s['speakers']:,}"); put("full/shards", str(s["shards"]))
    for lang in ("ms", "en"):
        put(f"full/lang/{lang}/share", pct(s["hours_by_language"][lang] / s["hours"], 1))
    for k, v in s["events_per_hour"].items():
        put(f"full/ev/{k.split()[-1]}/ph", f"{v:.1f}")
    put("full/fill/ph", f"{s['fillers_per_hour']:.0f}")
    for k, v in s["emotion_spans"].items():
        put(f"full/emo/{k}/ph", f"{v / s['hours']:.1f}")
    put("full/squeezed", pct(s["squeezed"]["segments"] / s["segments"], 1))
    put("full/dur50", f"{s['duration_s']['50']:.1f}")
    d = J("conversations/full.json")
    if d:
        c = d["conversations"]
        put("full/conv/rows", f"{c['rows']:,}"); put("full/conv/hours", f"{c['hours']:,.0f}")
        put("full/conv/dur50", f"{c['duration_s']['50']:.0f}")
        put("full/conv/multi/share", pct(c["two_or_more"]["rows"] / c["rows"]))
        put("full/conv/multi/h", f"{c['two_or_more']['hours']:,.0f}")
        put("full/conv/overlaps", f"{c['overlaps']:,}"); put("full/conv/added", f"{c['added_turns']:,}")


RT_KINDS = ["laughs", "breathes", "happy", "angry", "sniffs", "gasps", "clears throat"]


def stt_release():
    """The released recogniser beside whisper-large-v3 on FLEURS (roundtrip/stt_bench.py), and the check of the
    repository as loaded from the Hub."""
    f, c = J("roundtrip/stt_fleurs.json"), J("roundtrip/stt_release_check.json")
    if not f:
        return
    for name, key in (("tags", "ft"), ("base", "base")):
        for lang, v in f["models"][name].items():
            put(f"sttr/{lang}/{key}", pct(v["error_rate"], 1))
    tg = f["models"]["tags"]
    emo = [sum(n for k, n in v["tags_written"].items() if k in ("happy", "sad", "angry", "surprised", "fearful", "disgusted"))
           for v in tg.values()]
    put("sttr/emo/max", max(emo)); put("sttr/clips/min", min(v["clips"] for v in tg.values()))
    if c:
        put("sttr/hub/rows", c["rows"]); put("sttr/hub/recall", fx(c["nothing_passed"]["recall"], 2))
    lp = J("roundtrip/stt_fleurs_loops.json")
    if lp:
        zh = lp["models"]["tags"]["zh"]
        put("sttr/zh/loops", zh["greedy"]["looped_clips"]); put("sttr/zh/clips", f'{zh["greedy"]["clips"]:,}')
        put("sttr/zh/noloop", pct(zh["greedy"]["error_rate_without_them"], 1))
        put("sttr/zh/fb", pct(zh["fallback"]["error_rate"], 1)); put("sttr/zh/fb/loops", zh["fallback"]["looped_clips"])
        others = [g for g, v in lp["models"]["tags"].items() if g != "zh"]
        put("sttr/loops/other", sum(lp["models"]["tags"][g][m]["looped_clips"] for g in others for m in lp["models"]["tags"][g]))
    # the second release: one more pass with read speech in 77 languages (results/roundtrip/*_zh.json, *_sttzh.json)
    f2, l2, s2, r2 = (J(f"roundtrip/{n}") for n in ("stt_fleurs_zh.json", "stt_fleurs_loops_zh.json",
                                                      "score_round6_sttzh.json", "stt_zh_replay.json"))
    if f2 and l2 and s2 and r2:
        for name, key in (("tags", "ft"), ("base", "base")):
            for lang, v in f2["models"][name].items():
                put(f"sttr2/{lang}/{key}", pct(v["error_rate"], 1))
        nl = l2["models"]["new"]
        put("sttr2/loops", sum(nl[g]["greedy"]["looped_clips"] for g in f2["models"]["tags"]))
        put("sttr2/zh/fb", pct(nl["zh"]["fallback"]["error_rate"], 1))
        put("sttr2/ms/tagged", f2["models"]["tags"]["ms"]["clips_given_a_tag"]); put("sttr/ms/tagged", tg["ms"]["clips_given_a_tag"])
        put("sttr2/ms/clips", tg["ms"]["clips"])
        for nm, sc in (("sttr2", s2["real"]), ("sttr", J("roundtrip/score_round6.json")["real"])):
            pk = [x for k, x in sc["per_kind"].items() if k not in ("fast", "slow", "loud", "soft")]
            ref, hyp, both = (sum(x[c] for x in pk) for c in ("ref", "hyp", "both"))
            put(f"{nm}/real/recall", fx(both / ref, 2)); put(f"{nm}/real/precision", fx(both / hyp, 2))
            put(f"{nm}/real/wer", pct(sc["wer_words"], 1))
        put("sttr2/replay/clips", f'{r2["replay_clips"]:,}'); put("sttr2/replay/langs", r2["replay_languages"])
        put("sttr2/replay/zh", f'{r2["replay_by_language"]["zh"]:,}'); put("sttr2/replay/rows", f'{r2["tagged_rows"]:,}')


def strength():
    """How strongly the synthesiser performs a tag (roundtrip/README.md): AudioSet's frame taggers as a judge that saw
    neither model's training rows, and guidance at generation (the untagged text as the other branch)."""
    sd, g, sg = J("roundtrip/sounds_round6.json"), J("roundtrip/score_round6_guided.json"), J("roundtrip/sounds_round6_guided.json")
    if not (sd and g and sg):
        return
    kinds = sd["pairs"]["ft_tagged:ft_plain"]["kinds"]
    judged = [k for k in ("laughs", "breathes", "sniffs", "sighs", "gasps", "clears throat", "cries", "coughs") if k in kinds]
    put("rt7/judge/kinds", len(judged))
    ab = sorted(kinds[k]["asked"]["tagged_above_plain"] for k in judged)
    put("rt7/judge/above/min", pct(ab[0])); put("rt7/judge/above/max", pct(ab[-1]))
    au = sorted(kinds[k]["auc"]["tagged"] for k in judged)
    put("rt7/judge/auc/min", fx(au[0], 2)); put("rt7/judge/auc/max", fx(au[-1], 2))
    for k in ("laughs", "coughs", "cries", "gasps"):
        a = kinds[k]["asked"]
        put(f"rt7/judge/{k}/gen", fx(a["tagged_median"], 2)); put(f"rt7/judge/{k}/real", fx(a["real_median"], 2))
        put(f"rt7/judge/{k}/pass/real", pct(a["real_at_threshold"]))
        for sc, pair in (("1", "ft_g1:ft_plain"), ("2", "ft_g2:ft_plain"), ("3", "ft_g3:ft_plain")):
            b = sg["pairs"][pair]["kinds"][k]["asked"]
            put(f"rt7/judge/{k}/g{sc}", fx(b["tagged_median"], 2)); put(f"rt7/judge/{k}/pass/g{sc}", pct(b["tagged_at_threshold"]))
    delivery = ("fast", "slow", "loud", "soft")

    def tot(v, ks=None):
        pk = v["per_kind"]
        ks = ks or [k for k in pk if k not in delivery]
        return {y: sum(pk[k][y] for k in ks if k in pk) for y in ("ref", "hyp", "both")}

    put("rt7/rows", f"{g['gen:ft_g1']['rows']:,}")
    for name, pre, scales in (("clean", "ft", ("1", "15", "2", "3")), ("carry", "vm", ("1", "2")), ("free", "nv", ("1", "2"))):
        for sc in scales:
            v = g[f"gen:{pre}_g{sc}"]; t = tot(v)
            put(f"rt7/g/{name}/{sc}", fx(t["both"] / t["ref"], 2)); put(f"rt7/g/{name}/{sc}/p", fx(t["both"] / t["hyp"], 2))
            put(f"rt7/g/{name}/{sc}/wer", fx(v["wer_words"], 2))
            for k in ("angry", "sad", "laughs", "soft", "happy"):
                d = v["per_kind"][k]
                put(f"rt7/g/{k}/{name}/{sc}", fx(d["both"] / d["ref"], 2))
    low = sorted(g[c]["per_kind"][k]["both"] / g[c]["per_kind"][k]["ref"] for c in g
                 for k in ("gasps", "coughs", "cries", "pause", "clears throat"))
    put("rt7/g/low/min", fx(low[0], 2)); put("rt7/g/low/max", fx(low[-1], 2))
    for sc in ("1", "2", "3"):
        d = J(f"roundtrip/delivery_round6_ft_g{sc}.json")
        if not d:
            continue
        for k, m, nd in (("fast", "rate", 2), ("slow", "rate", 2), ("loud", "loud", 1), ("soft", "loud", 1)):
            x = d["paired"][k][m]["median"]
            put(f"rt7/g/del/{k}/{sc}", f"{x:+.{nd}f}".replace("-", "$-$").replace("+", "$+$"))


def training_changes():
    """Two changes to the synthesiser's training (roundtrip/README.md): the loss on an event's frames weighted 4x,
    then Emilia-NV rows where two labellers agree added to it. Each beside the model before it, round 6's rows and
    recogniser, every tag but delivery."""
    r6, w, n = J("roundtrip/score_round6.json"), J("roundtrip/score_round6_weighted.json"), J("roundtrip/score_round7_nv.json")
    sw, sn = J("roundtrip/sounds_round6_weighted.json"), J("roundtrip/sounds_round7_nv.json")
    ca, cb, pk = J("emilia_nv/confirm_part_a.json"), J("emilia_nv/confirm_part_b.json"), J("roundtrip/round7_pack.json") or {}
    if not (r6 and w and n and sw and sn and ca and cb):
        return
    delivery = ("fast", "slow", "loud", "soft")

    def rec(v, kinds=None):
        pk_ = v["per_kind"]
        ks = kinds or [k for k in pk_ if k not in delivery]
        b, r = sum(pk_[k]["both"] for k in ks if k in pk_), sum(pk_[k]["ref"] for k in ks if k in pk_)
        return b / r if r else 0.0
    conds = (("clean", "ft_tagged", "w_tagged", "n_tagged"), ("carry", "vm_tagged", "wvm_tagged", "nvm_tagged"),
             ("free", "nv_tagged", "wnv_tagged", "nnv_tagged"))
    for name, a, b, c in conds:
        put(f"rt8/{name}/r6", fx(rec(r6[f"gen:{a}"]), 2)); put(f"rt8/{name}/w", fx(rec(w[f"gen:{b}"]), 2))
        put(f"rt8/{name}/n", fx(rec(n[f"gen:{c}"]), 2))
    diff = [abs(rec(w[k]) - rec(n[k.replace("gen:w", "gen:n")])) for k in w if k.startswith("gen:w") and k.endswith(("_tagged", "_g2"))
            and k.replace("gen:w", "gen:n") in n]
    put("rt8/maxdiff", fx(max(diff), 2))
    short = ("gasps", "coughs", "cries", "pause")
    for tag, src in (("w", w), ("n", n)):
        vals = [src[k]["per_kind"][x]["recall"] for k in src if k.endswith(("_tagged", "_g2")) for x in short
                if src[k]["per_kind"].get(x, {}).get("recall") is not None]
        put(f"rt8/short/{tag}/min", fx(min(vals), 2)); put(f"rt8/short/{tag}/max", fx(max(vals), 2))
    for tag, src, pair in (("w", sw, "w_tagged:w_plain"), ("n", sn, "n_tagged:n_plain")):
        put(f"rt8/cough/{tag}", fx(src["pairs"][pair]["kinds"]["coughs"]["asked"]["tagged_median"], 3))
    if pk:
        put("rt8/event/tokens", pct(pk["event_tokens"] / pk["tokens"], 0))
    put("rt8/nv/labelled", f'{ca["rows_a_recogniser_labelled"] + cb["rows_a_recogniser_labelled"]:,}')
    put("rt8/nv/kept", f'{ca["kept_rows"] + cb["kept_rows"]:,}'); put("rt8/nv/hours", fx(ca["kept_hours"] + cb["kept_hours"], 1))
    for k, key in (("surprised", "surprised"), ("pause", "pause"), ("sighs", "sighs"), ("coughs", "coughs"), ("gasps", "gasps")):
        put(f"rt8/nv/{key}", f'{ca["kinds"][k]["kept"] + cb["kinds"][k]["kept"]:,}')


def roundtrip():
    """The round trip (roundtrip/README.md): a TTS and a Whisper fine-tuned on the full release's tags, the kinds
    kept by cross-fold kappa (round 4), the same rows in voices that carry each tag, delivery measured on the audio,
    and the held-out Whisper on the films and cartoons."""
    s4, kp, bv = J("roundtrip/score_round4.json"), J("roundtrip/kappa_crossfold.json"), J("roundtrip/by_voice_round4.json")
    if not (s4 and kp and bv):
        return
    rp = lambda d: f"{d['both'] / d['ref']:.2f} / {d['both'] / d['hyp']:.2f}" if d["ref"] and d["hyp"] else "--"   # noqa: E731

    def tot(v, kinds=RT_KINDS):
        return {y: sum(v["per_kind"][k][y] for k in kinds if k in v["per_kind"]) for y in ("ref", "hyp", "both")}

    j = J("roundtrip/round5_join.json")
    if j:
        put("rt/train/rows", f"{j['0']['train']['rows']:,}"); put("rt/train/h", f"{j['0']['train']['hours']:,.0f}")
        put("rt/test/rows", f"{j['0']['test']['rows']:,}"); put("rt/test/h", f"{j['0']['test']['hours']:.0f}")
    put("rt/speakers", f"{bv['speakers']:,}"); put("rt/rows", f"{s4['real']['rows']:,}")
    for k in RT_KINDS:
        q = k.replace(" ", "_")
        put(f"rt/{q}/kappa", fx(kp["kinds"][k]["kappa"], 2)); put(f"rt/{q}/given", str(s4["real"]["per_kind"][k]["ref"]))
        put(f"rt/{q}/real", rp(s4["real"]["per_kind"][k])); put(f"rt/{q}/clean", rp(s4["gen:ft_tagged"]["per_kind"][k]))
        put(f"rt/{q}/carry", rp(s4["gen:vm_tagged"]["per_kind"][k]))
        b = bv["kinds"][k]
        put(f"rt/{q}/lift", f"{b['lift']:.1f}")
    for name, src in (("real", "real"), ("clean", "gen:ft_tagged"), ("carry", "gen:vm_tagged")):
        t = tot(s4[src])
        put(f"rt/all/{name}", rp(t)); put(f"rt/all/{name}/recall", fx(t["both"] / t["ref"], 2))
        put(f"rt/all/{name}/precision", fx(t["both"] / t["hyp"], 2))
    put("rt/all/given", f"{tot(s4['real'])['ref']:,}")
    put("rt/plain/clean", str(tot(s4["gen:ft_plain"])["hyp"])); put("rt/plain/carry", str(tot(s4["gen:vm_plain"])["hyp"]))
    for k in ("pause", "cries", "sighs", "shout", "groans", "sad", "screams", "coughs"):
        put(f"rt/kappa/{k}", fx(kp["kinds"][k]["kappa"], 2))
    low = sorted(kp["kinds"][k]["kappa"] for k in ("pause", "cries", "sighs", "shout", "groans", "sad", "screams", "coughs"))
    put("rt/kappa/low/min", fx(low[0], 2)); put("rt/kappa/low/max", fx(low[-1], 2))
    put("rt/angry/own", pct(bv["kinds"]["angry"]["own_speaker_rate"])); put("rt/angry/rate", pct(bv["kinds"]["angry"]["row_rate"], 1))
    put("rt/happy/own", pct(bv["kinds"]["happy"]["own_speaker_rate"])); put("rt/happy/rate", pct(bv["kinds"]["happy"]["row_rate"]))
    a = bv["round_trip"]["vm_tagged"]["angry"]["voice_has"]
    put("rt/angry/carry/share", pct(a["share"])); put("rt/angry/carry/unasked", pct(a["unasked"]))
    # label cleaning: the seven kinds on round 2's rows, each round's own TTS and Whisper
    s2, s3, s43 = J("roundtrip/score_round2.json"), J("roundtrip/score_round3.json"), J("roundtrip/score_round4_stt3.json")
    if s2 and s3 and s43:
        for name, v in (("r2", s2["gen:ft_tagged"]), ("r3", s3["gen:r2_tagged"]), ("r4", s43["gen:r2_tagged"])):
            t = tot(v)
            put(f"rt/{name}/recall", fx(t["both"] / t["ref"], 2)); put(f"rt/{name}/precision", fx(t["both"] / t["hyp"], 2))
        for name, v in (("r2", s2), ("r3", s3)):
            kinds = [k for k, d in v["gen:ft_tagged"]["per_kind"].items() if d["ref"]]
            for c, src in (("clean", "gen:ft_tagged"), ("carry", "gen:vm_tagged")):
                t = tot(v[src], kinds)
                put(f"rt/{name}/{c}/all", fx(t["both"] / t["ref"], 2))
            put(f"rt/{name}/kinds", str(len(kinds)))
        for k in ("fearful", "surprised", "disgusted"):
            d = s2["real"]["per_kind"][k]
            put(f"rt/r2/{k}/real", fx(d["both"] / d["ref"], 2))
            d = s2["gen:vm_tagged"]["per_kind"][k]
            put(f"rt/r2/{k}/carry", fx(d["both"] / d["ref"], 2))
    # the next synthesiser (films and cartoons added, a fifth of its documents naming no speaker), asked with no name
    s54, s53, s5 = J("roundtrip/score_round5_stt4.json"), J("roundtrip/score_round5_stt3.json"), J("roundtrip/score_round5.json")
    jn, pk = J("roundtrip/round5_join.json"), J("roundtrip/round5_pack.json")
    if s54 and s53 and s5 and s3 and jn and pk:
        for k in RT_KINDS:
            put(f"rt/{k.replace(' ', '_')}/free", rp(s54["gen:r4nv_tagged"]["per_kind"][k]))
        t = tot(s54["gen:r4nv_tagged"])
        put("rt/all/free", rp(t)); put("rt/all/free/recall", fx(t["both"] / t["ref"], 2))
        put("rt/all/free/precision", fx(t["both"] / t["hyp"], 2))
        put("rt/plain/free", str(tot(s54["gen:r4nv_plain"])["hyp"]))
        kinds = [k for k, d in s3["gen:ft_tagged"]["per_kind"].items() if d["ref"]]
        for name, v in (("r3/free/all", s53["gen:r3nv_tagged"]), ("r5/clean/all", s53["gen:r3_tagged"]),
                        ("r5/carry/all", s53["gen:r3vm_tagged"])):
            t = tot(v, kinds)
            put(f"rt/{name}", fx(t["both"] / t["ref"], 2))
        rec = lambda d: fx(d["both"] / d["ref"], 2)   # noqa: E731
        put("rt/sad/clean", rec(s3["gen:ft_tagged"]["per_kind"]["sad"])); put("rt/sad/carry", rec(s3["gen:vm_tagged"]["per_kind"]["sad"]))
        put("rt/sad/free", rec(s53["gen:r3nv_tagged"]["per_kind"]["sad"]))
        put("rt/angry/clean/recall", rec(s4["gen:ft_tagged"]["per_kind"]["angry"]))
        put("rt/angry/free/recall", rec(s54["gen:r4nv_tagged"]["per_kind"]["angry"]))
        put("rt5/train/rows", f"{sum(v['train']['rows'] for v in jn.values()):,}")
        put("rt5/train/h", f"{sum(v['train']['hours'] for v in jn.values()):,.0f}")
        put("rt5/unnamed/share", pct(pk["unnamed"] / pk["documents"]))
        low = [s5[c]["per_kind"][k] for k in ("gasps", "pause", "cries", "coughs") for c in ("gen:ft_tagged", "gen:vm_tagged", "gen:nv_tagged")]
        low = sorted(d["both"] / d["ref"] for d in low)
        put("rt5/low/min", fx(low[0], 2)); put("rt5/low/max", fx(low[-1], 2))
        lowr = sorted(s5["real"]["per_kind"][k]["both"] / s5["real"]["per_kind"][k]["ref"] for k in ("gasps", "pause", "cries", "coughs"))
        put("rt5/low/real/min", fx(lowr[0], 2)); put("rt5/low/real/max", fx(lowr[-1], 2))
    # the labels of the films and cartoons by a vote of the candidates and two recognisers; the pair trained on them
    # beside the pair before, on the rows and the tags of the pair before
    vt, mg = J("expressive/vote.json"), J("expressive/merge.json")
    s65, s56, s6 = J("roundtrip/score_round6_stt5.json"), J("roundtrip/score_round5_stt6.json"), J("roundtrip/score_round6.json")
    if vt and mg and s65 and s56 and s6 and s5:
        for k in ("sad", "gasps", "cries"):
            put(f"rt6/kappa/{k}", fx(vt["kinds"][k]["kappa"]["stt_a~stt_b"], 2))
            put(f"rt6/kappa/{k}/cand", fx(vt["kinds"][k]["kappa"]["pseudo~stt_a"], 2))
            put(f"rt6/vote/{k}", f"{vt['kinds'][k]['after']:,}"); put(f"rt6/merge/{k}", f"{mg['kinds'][k]['after']:,}")
        heard = [k for k, d in s5["real"]["per_kind"].items() if d["ref"] and k not in ("fast", "slow", "loud", "soft")]
        rec = lambda v, kinds=heard: (lambda t: fx(t["both"] / t["ref"], 2))(tot(v, kinds))   # noqa: E731
        put("rt6/real/r5", rec(s5["real"])); put("rt6/real/r6", rec(s56["real"]))
        put("rt6/real/sad/r5", rec(s5["real"], ["sad"])); put("rt6/real/sad/r6", rec(s56["real"], ["sad"]))
        put("rt6/free/r5", rec(s5["gen:nv_tagged"])); put("rt6/free/r6", rec(s65["gen:r5nv_tagged"]))
        put("rt6/free/own", rec(s6["gen:r5nv_tagged"]))
        low = sorted(s65[c]["per_kind"][k]["both"] / s65[c]["per_kind"][k]["ref"] for k in ("gasps", "pause", "cries", "coughs")
                     for c in ("gen:r5_tagged", "gen:r5vm_tagged", "gen:r5nv_tagged"))
        put("rt6/low/min", fx(low[0], 2)); put("rt6/low/max", fx(low[-1], 2))
    for name, f in (("clean", "roundtrip/delivery_round4.json"), ("carry", "roundtrip/delivery_round4_voiced.json"),
                    ("free", "roundtrip/delivery_round5_novoice.json")):
        d = J(f)
        if not d:
            continue
        for k, m, unit in (("fast", "rate", 2), ("slow", "rate", 2), ("loud", "loud", 1), ("soft", "loud", 1)):
            v = d["paired"][k][m]
            put(f"rt/del/{name}/{k}", f"{v['median']:+.{unit}f}".replace("-", "$-$").replace("+", "$+$"))
            put(f"rt/del/{name}/{k}/share", pct(v["share_the_tags_way"]))
        c = d["paired"]["no delivery tag"]
        put(f"rt/del/{name}/none/rate", f"{c['rate']['median']:+.2f}".replace("-", "$-$").replace("+", "$+$"))
        put(f"rt/del/{name}/none/loud", f"{c['loud']['median']:+.1f}".replace("-", "$-$").replace("+", "$+$"))
    ke = J("expressive/kappa_h0.json")
    cl, ct = J("expressive/classic.json"), J("expressive/cartoons.json")
    if ke and cl and ct:
        put("ex/rows", f"{cl['segments'] + ct['segments']:,}"); put("ex/hours", f"{cl['hours'] + ct['hours']:.0f}")
        put("ex/src_h", f"{cl['release_source_hours'] + ct['release_source_hours']:.0f}")
        put("ex/recs", f"{cl['source_recordings'] + ct['source_recordings']:,}")
        for k in ("laughs", "breathes", "happy", "angry", "sad", "cries", "sighs", "shout", "screams", "coughs"):
            put(f"ex/kappa/{k}", fx(ke["kinds"][k]["kappa"], 2))
        full = J("release/full_stats.json")
        if full:
            put("ex/sad/films", f"{cl['emotion_spans']['sad'] / cl['hours']:.1f}")
            put("ex/sad/podcast", f"{full['emotion_spans']['sad'] / full['hours']:.1f}")
            put("ex/angry/films", f"{cl['emotion_spans']['angry'] / cl['hours']:.0f}")
            put("ex/angry/podcast", f"{full['emotion_spans']['angry'] / full['hours']:.0f}")


def write_numbers():
    lines = ["% generated by make_tables.py from results/; do not edit", r"\makeatletter",
             r"\newcommand{\val}[1]{\ifcsname v@#1\endcsname\csname v@#1\endcsname\else\textbf{??}"
             r"\PackageWarning{val}{undefined value #1}\fi}"]
    for k in sorted(NUM):
        lines.append(r"\expandafter\def\csname v@" + k + r"\endcsname{" + str(NUM[k]) + "}")
    lines.append(r"\makeatother")
    (HERE / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"-> preprint/numbers.tex ({len(NUM)} values)")


ABSTRACT_MAX = 1900


def abstract_txt():
    tex = (HERE / "neurips_2023.tex")
    if not tex.exists():
        return
    t = tex.read_text()
    a = t[t.index(r"\begin{abstract}") + len(r"\begin{abstract}"):t.index(r"\end{abstract}")]
    a = re.sub(r"\\val\{([^}]+)\}", lambda m: str(NUM.get(m.group(1), "??")).replace("\\%", "%"), a)
    a = re.sub(r"\\url\{([^}]+)\}", r"\1", a)
    a = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", a).replace("\\%", "%").replace("~", " ")
    a = re.sub(r"\s+", " ", a).strip()
    (HERE / "abstract.txt").write_text(a + "\n")
    print(f"-> preprint/abstract.txt ({len(a)} characters)")
    if len(a) > ABSTRACT_MAX:
        raise SystemExit(f"abstract is {len(a)} characters, over {ABSTRACT_MAX}")


def audioset():
    """AudioSet's taggers (nonverbal/audioset_eval.py: PretrainedSED's BEATs, ATST-F and M2D averaged) at the export's
    thresholds (export_config.json), each half of NonverbalTTS's clips measured at the threshold the other chose, and
    their laughs beside the frame head's through the pipeline on PodcastFillers (nonverbal/sweep_frames.py)."""
    d, cfg = J("nonverbal/audioset_BEATs+ATST-F+M2D.json"), J("dataset/export_config.json") or {}
    if not d:
        return
    rng = lambda xs: (pct(min(xs)) if round(100 * min(xs)) == round(100 * max(xs))  # noqa: E731
                      else f"{100 * min(xs):.0f} to {pct(max(xs))}")
    names = {"sniff": "sniffs", "throat_clear": "clears throat", "cough": "coughs", "laugh": "laughs"}
    for cls, t in (cfg.get("audioset_thresholds") or {}).items():
        h = d["nvtts"].get(names.get(cls, cls) + "/halves")
        if h:
            ms = [x[str(t)] for x in h]
            put(f"as/{cls}/t", fx(t, 2)); put(f"as/{cls}/p", rng([m["precision"] for m in ms]))
            put(f"as/{cls}/r", rng([m["recall"] for m in ms]))
    put("as/nvtts/h", f"{d['nvtts']['hours']:.1f}"); put("as/nvtts/clips", f"{d['nvtts']['clips']:,}")
    w = (cfg.get("audioset_delivery") or {}).get("whisper")
    cov = ((d.get("expresso") or {}).get("covers_half") or {}).get("whisper", {}).get(str(w)) if w else None
    if cov:
        put("as/whisper/t", fx(w, 1)); put("as/whisper/found", pct(cov["whisper"]))
        put("as/whisper/others", pct(max(v for k, v in cov.items() if k != "whisper")))
        put("as/whisper/n_others", f"{sum(n for k, n in d['expresso']['utterances'].items() if k != 'whisper'):,}")
    sw, u = J("nonverbal/frames_sweep_pf_audioset.json"), (cfg.get("audioset_thresholds") or {}).get("laugh")
    if sw and u:
        tf = cfg["nv_frame_thresholds"]["laugh"]
        x, alone = sw["laugh"].get(f"{tf}+audioset_{u}"), sw["laugh"].get(str(tf))
        if x and alone:
            put("as/union/r", pct(x["recall"])); put("as/union/p", pct(x["precision_labelled"]))
            put("as/union/ph", f"{sw['tags_per_hour'][f'{tf}+audioset_{u}']['laughs']:.1f}")
            put("as/frame/ph", f"{sw['tags_per_hour'][str(tf)]['laughs']:.1f}")


AS_RESULTS = "audioset/student_v5_release_fp32.json"
AS_STAGES = (("train_clean_e10", "clean_e10/best.pt"), ("train_big_from_v1", "big_from_v1/best.pt"),
             ("train_frames1_fw0", "frames1_fw0/clip.pt"), ("train_v5_big6", "v5_big6/best.pt"))
AS_FRAMES = "frames1/clip.pt"            # stage 3 trained with the frame head beside it: v3
AS_M = "melati:/mnt/data/melati/models/audioset/"      # results keys: where the box kept each checkpoint, not a path
AS_THREE = "ced-base + eat-large + sslam"                    # stages 1 to 3's teachers, averaged
AS_FIVE = f"ced-base + eat-large + {AS_M}frames1/clip.pt + {AS_M}frames1_fw0/clip.pt + sslam"
AS_SIX = f"beats + {AS_FIVE}"                                # stage 4's teachers: the released ensemble's members


def as_tagger():
    """Melati's own AudioSet tagger (audioset/): the released taggers and each stage of the student on the same
    evaluation clips in fp32 (audioset/evaluate.py), what bf16 costs (the taggers scored both ways), each stage's pool
    and settings (its training log), and its frame head against PretrainedSED's on the strongly labelled test clips
    (audioset/frames_eval.py)."""
    r, b = J(AS_RESULTS), J("audioset/teachers_eval_bf16.json")
    if not r:
        return
    m = r["models"]
    put("astag/clips", f"{r['clips']:,}")
    for k in ("ced-base", "eat-large", "sslam", "eat-base", "ast", "beats"):
        put(f"astag/m/{k}", fx(m[k], 4))
    put("astag/avg", fx(r["averages"][AS_THREE], 4))
    put("astag/avg6", fx(r["averages"][AS_SIX], 4))
    for n, (log, ckpt) in enumerate(AS_STAGES, 1):
        put(f"astag/s{n}", fx(m.get(f"melati:/mnt/data/melati/models/audioset/{ckpt}"), 4))
        rec = [json.loads(line) for line in (RES / "audioset" / f"{log}.jsonl").read_text().splitlines()]
        a = next(x["args"] for x in rec if "args" in x)
        put(f"astag/s{n}/epochs", f"{float(a['epochs']):g}")
    if b:
        put("astag/bf16gap", fx(100 * max(abs(b["models"][k] - m[k]) for k in b["models"]), 1))
    for name in ("clean", "big", "big6"):
        pool = J(f"audioset/pool_{name}.json")
        if pool:
            put(f"astag/pool/{name}/clips", f"{pool['clips']:,}")
            put(f"astag/pool/{name}/h", f"{pool['hours']:,.0f}")
            put(f"astag/pool/{name}/strong", f"{pool['with_timed_events']:,}")
            put(f"astag/pool/{name}/unbal", f"{pool['by_source'].get('unbal_train', 0):,}")
            put(f"astag/pool/{name}/bal", f"{pool['by_source'].get('bal_train', 0):,}")
    put("astag/fh/clip", fx(m.get(f"melati:/mnt/data/melati/models/audioset/{AS_FRAMES}"), 4))
    put("astag/gap3", fx(100 * (r["averages"][AS_THREE] - m[AS_M + AS_STAGES[2][1]]), 2))
    put("astag/gap", fx(100 * (r["averages"][AS_SIX] - m[AS_M + AS_STAGES[-1][1]]), 2))
    put("astag/lift4", fx(100 * (m[AS_M + AS_STAGES[-1][1]] - m[AS_M + AS_STAGES[2][1]]), 2))
    # better teachers (audioset/evaluate.py --add-to): our own v3 and v4, BEATs, and PretrainedSED's frame taggers read
    # at clip level, each added to the three
    tb, tm = J("audioset/teachers_beats_fp32.json"), J("audioset/teachers_more_fp32.json")
    if tb and tm:
        put("astag/t/v3v4", fx(tb["averages"][AS_FIVE], 4))
        put("astag/t/beats", fx(tb["averages"][f"beats + {AS_THREE}"], 4))
        psed = [v for k, v in tm["models"].items() if k.startswith("psed:")]
        put("astag/t/psed/lo", fx(min(psed), 3)); put("astag/t/psed/hi", fx(max(psed), 3))
        av = tm["averages"]
        pairs = [(v, av[" + ".join(sorted(p for p in k.split(" + ") if not p.startswith("psed:")))])
                 for k, v in av.items() if "psed:" in k]
        assert all(w < wo for w, wo in pairs), "the text says they lower every average they join"
        put("astag/t/psed/n", str(len(pairs)))
        put("astag/t/psed/three", fx(max(v for k, v in av.items() if "psed:" in k and k.count(" + ") == 3
                                         and AS_M not in k), 4))
    e = J("audioset/ensemble_fp32.json")          # the six's average as released (audioset/release_ensemble.py)
    if e:
        adds = {k: e["map"] - v for k, v in e["without"].items()}
        put("astag/ens", fx(e["map"], 4)); put("astag/ens/bf16", fx(e["map_bf16"], 4))
        put("astag/ens/params", f"{e['params'] / 1e9:.1f}")
        put("astag/ens/ced1", fx(e["members"]["ced-base"]["map"], 4))
        put("astag/ens/add/beats", f"{adds['beats']:.4f}"); put("astag/ens/add/ced", f"{adds['ced-base']:.4f}")
        put("astag/ens/add/eat", f"{adds['eat-large']:.4f}".replace("-", "$-$"))
        put("astag/ens/five", fx(e["without"]["eat-large"], 4))
    g = J("audioset/engine.json")                 # melati_engine.py from the Hub (audioset/check_engine.py)
    if g:
        ev, one = g["eval"], g["one_gpu_graphs"]
        put("astag/eng/map", fx(ev["map"], 4)); put("astag/eng/n", str(len(ev["gpus"])))
        put("astag/eng/multi", f"{ev['clips_per_s']:.0f}"); put("astag/eng/rt", f"{ev['realtime']:,}")
        put("astag/eng/one", f"{one['clips_per_s']:.0f}"); put("astag/eng/lat", f"{one['latency_ms_p50']:.0f}")
        put("astag/eng/ens64", f"{g['ensemble_bf16_b64_clips_per_s']:.0f}")
        put("astag/eng/tflop", f"{g['tflop_per_clip']:.2f}")
    # the Dasheng-1.2B student, stopped halfway: its log, and its checkpoint (the moving average at the last
    # evaluation) in fp32
    log = RES / "audioset" / "train_dasheng_big.jsonl"
    dz = J("audioset/dasheng_half_fp32.json")
    if log.exists() and dz:
        rec = [json.loads(line) for line in log.read_text().splitlines()]
        a = next(x["args"] for x in rec if "args" in x)
        ev = [x for x in rec if x.get("step", 0) > 0]
        put("astag/dash", fx(next(iter(dz["models"].values())), 4))
        put("astag/dash/step", f"{ev[-1]['step']:,}"); put("astag/dash/epoch", f"{ev[-1]['epoch']:g}")
        put("astag/dash/epochs", f"{float(a['epochs']):g}"); put("astag/dash/every", f"{int(a['eval_every']):,}")
        put("astag/dash/last", fx(ev[-1]["map_ema"] - ev[-2]["map_ema"], 4))
    voc = HERE.parent / "melati" / "sounds_inline.json"     # the inline sound tags' vocabulary (a setting)
    if voc.exists():
        put("snd/vocab", len(json.loads(voc.read_text())["classes"]))
    te, we = J("audioset/timing_eval.json"), J("audioset/window_eval.json")
    if te and we:                                  # what places a sound in time (audioset/timing_eval.py)
        put("astag/win/v4", fx(te["frame_map"]["v4, 2 s windows"], 4))
        put("astag/win/clip", fx(we["windows"]["clip"]["shared"], 4))
        put("astag/win/mean", fx(te["frame_map"]["mean of the two frame models"], 4))
        put("astag/win/gated", fx(te["frame_map"]["pretrainedsed x v4 clip"], 4))
    fe = J("audioset/frames_eval_frames1.json")
    if fe:
        k = next(k for k in fe if k.startswith("/"))
        put("astag/frm/ours", fx(fe[k]["shared"], 4)); put("astag/frm/psed", fx(fe["pretrainedsed"]["shared"], 4))
        put("astag/frm/classes", str(fe["classes_shared"])); put("astag/frm/clips", f"{fe['clips']:,}")


if __name__ == "__main__":
    audit(); separation(); vox(); asr(); emotion(); emotion_heads(); emotion_mer2023(); nonverbal(); fillers()
    audioset()
    as_tagger()
    dataset()
    conversations()
    emilia_nv()
    scribe()
    full_release()
    roundtrip()
    strength()
    training_changes()
    stt_release()
    write_numbers()
    abstract_txt()
