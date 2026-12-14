#!/usr/bin/env python3
"""Fine-tune Whisper large-v3 to write Melati's tagged text. RUNS ON GPUs, under torchrun.

    torchrun --nproc_per_node 8 -m roundtrip.stt_train --rt $MELATI_DATA/roundtrip --out $MELATI_DATA/roundtrip/stt

The target is the row's `tagged_text` (emotion and whisper scopes, `[laughs]`-style point tags, fillers as words)
behind the row's language and the transcribe task. The tags are plain text to the tokenizer. With --timestamps p, a
row that has a timed text (roundtrip/timed.py: each tag and each phrase between Whisper's timestamp tokens) is shown
that way p of the time, without the no-timestamps token, so the model answers both ways. Audio is
roundtrip/pcm.py's 16 kHz. Full fine-tune, fp32 weights under bf16 autocast.

--replay names a folder of read speech in other languages with plain transcripts (asr/scripts/build_cv22.py's
train/: manifest.csv and flac/), mixed into the rows with no tag, so a model continued from a tag-writing checkpoint
keeps the languages it did not train on. --subsample takes that many of the tagged rows (after the oversampling),
for a short continuation.

--teacher names a second checkpoint that reads the same batch and whose answer the model is also drawn to (the
divergence of the two next-token distributions at --kd-temp, added --kd times to the loss on the labels): how a
model with a four-layer decoder learns from one with thirty-two. A row shown with timestamps is left out of that term
unless --teacher-timed says the teacher writes them too. --freeze-encoder trains the decoder alone, and
--share-encoder then gives the teacher's decoder the model's encoder output (the two encoders must be the same
weights: scripts of the kind that copy one into the other).
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperFeatureExtractor,
                          WhisperForConditionalGeneration, WhisperTokenizer)

from roundtrip.tags import fold, parse_fold, repeats

MAX_LABEL = 440


class Rows(torch.utils.data.Dataset):
    def __init__(self, rt: Path, split: str, model: str, floor: int = 0, hold_out: str = "", replay: Path = None,
                 replay_times: int = 1, subsample: int = 0, timestamps: float = 0.0):
        cols = ["id", "recording", "language", "tagged_text", "split"]
        self.timestamps = timestamps
        if timestamps and "timed_text" in pq.read_schema(rt / "meta.parquet").names:
            cols.append("timed_text")                   # roundtrip/timed.py
        meta = pq.read_table(rt / "meta.parquet", columns=cols).to_pylist()
        i, n, salt = parse_fold(hold_out) if hold_out else (-1, 1, "")
        meta = {r["id"]: r for r in meta if r["split"] == split and fold(r["recording"], n, salt) != i}
        self.rows, self.files = [], {}
        for j in sorted((rt / "pcm").glob("*.json")):
            idx = json.load(open(j))
            self.files[j.stem] = rt / "pcm" / f"{j.stem}.bin"
            for rid, off, n in zip(idx["ids"], idx["offsets"], idx["lengths"]):
                if rid in meta:
                    self.rows.append((j.stem, off, n, meta[rid]["language"], meta[rid]["tagged_text"],
                                      meta[rid].get("timed_text")))
        # rows holding a rare kind shown more than once (roundtrip.tags.repeats)
        self.rows = [r for r, k in zip(self.rows, repeats([r[4] for r in self.rows], floor)) for _ in range(k)]
        if subsample and subsample < len(self.rows):
            self.rows = random.Random(0).sample(self.rows, subsample)
        if replay:
            import csv
            self.files["replay"] = replay
            extra = [("replay", r["audio_filepath"], 0, r["lang"], r["text"], None)
                     for r in csv.DictReader(open(replay / "manifest.csv", encoding="utf-8"))]
            self.rows += extra * replay_times
        self.fe = WhisperFeatureExtractor.from_pretrained(model)
        self.tok = WhisperTokenizer.from_pretrained(model)
        self.maps = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        shard, off, n, lang, text, timed = self.rows[i]
        if shard == "replay":
            import soundfile as sf
            x, _ = sf.read(self.files["replay"] / off, dtype="float32")
            x = x[:30 * 16000]
        else:
            if shard not in self.maps:
                self.maps[shard] = np.memmap(self.files[shard], dtype=np.int16, mode="r")
            x = self.maps[shard][off:off + min(n, 30 * 16000)].astype(np.float32) / 32768.0
        feats = self.fe(x, sampling_rate=16000, return_tensors="np").input_features[0]
        stamped = timed is not None and random.random() < self.timestamps
        self.tok.set_prefix_tokens(language=lang, task="transcribe", predict_timestamps=stamped)
        labels = self.tok(timed if stamped else text).input_ids[:MAX_LABEL]
        return {"input_features": feats, "labels": labels, "stamped": stamped}


class Distil(Seq2SeqTrainer):
    """The loss on the labels plus `weight` times the divergence from a teacher's distribution over the next token."""

    def __init__(self, *a, teacher=None, weight=1.0, temp=2.0, share=False, **k):
        super().__init__(*a, **k)
        self.teacher, self.weight, self.temp, self.share = teacher, weight, temp, share

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        soft = inputs.pop("soft")
        out = model(**inputs)
        loss = out.loss
        if soft.any():
            labels = inputs["labels"][soft]
            with torch.no_grad():
                if self.share:
                    t = self.teacher(encoder_outputs=(out.encoder_last_hidden_state[soft].to(self.teacher.dtype),),
                                     labels=labels).logits
                else:
                    t = self.teacher(input_features=inputs["input_features"][soft].to(self.teacher.dtype),
                                     labels=labels).logits
            loss = loss + self.weight * soft_loss(out.logits[soft], t, labels != -100, self.temp)
        return (loss, out) if return_outputs else loss


def soft_loss(student, teacher, keep, temp: float):
    """KL(teacher || student) at a temperature, averaged over the positions that hold a label, times temp squared."""
    s = torch.nn.functional.log_softmax(student.float() / temp, dim=-1)
    t = torch.nn.functional.softmax(teacher.float() / temp, dim=-1)
    kl = torch.nn.functional.kl_div(s, t, reduction="none").sum(-1)
    return (kl * keep).sum() / keep.sum().clamp(min=1) * temp * temp


def collate(batch, sot, soft=None):
    feats = torch.from_numpy(np.stack([b["input_features"] for b in batch]))
    n = max(len(b["labels"]) for b in batch)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    for k, b in enumerate(batch):
        labels[k, :len(b["labels"])] = torch.tensor(b["labels"])
    if (labels[:, 0] == sot).all():                     # the model puts the start token back itself
        labels = labels[:, 1:]
    out = {"input_features": feats, "labels": labels}
    if soft is not None:                                # the rows the teacher is asked about: "all", or the untimed
        out["soft"] = torch.tensor([soft == "all" or not b["stamped"] for b in batch])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-large-v3")
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--oversample", type=int, default=0, help="show rows of a kind with fewer tags about this often")
    ap.add_argument("--hold-out", default="", help="i/n or i/n/salt: leave out the train recordings of fold i (roundtrip.tags.fold)")
    ap.add_argument("--replay", type=Path, default=None, help="build_cv22.py's train folder")
    ap.add_argument("--replay-times", type=int, default=1)
    ap.add_argument("--subsample", type=int, default=0)
    ap.add_argument("--timestamps", type=float, default=0.0,
                    help="share of the rows with a timed text (roundtrip/timed.py) shown with their timestamp tokens")
    ap.add_argument("--teacher", default="", help="a checkpoint whose next-token distribution the model is drawn to")
    ap.add_argument("--kd", type=float, default=1.0, help="weight of the teacher's term")
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--teacher-timed", action="store_true", help="the teacher writes timestamps too: ask it every row")
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--share-encoder", action="store_true", help="the teacher's decoder reads the model's encoder output")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-steps", type=int, default=-1, help="a smoke test")
    ap.add_argument("--save-steps", type=int, default=1000)
    args = ap.parse_args()

    model = WhisperForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.float32,
                                                            attn_implementation="sdpa")
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    # large-v3 suppresses 88 symbol tokens at decoding, "[" and "<" among them: left in, no tag could ever be written
    model.generation_config.suppress_tokens = None
    ds = Rows(args.rt, "train", args.model, args.oversample, args.hold_out, args.replay, args.replay_times, args.subsample,
              args.timestamps)
    print(f"[rows] {len(ds)}", flush=True)
    sot = model.config.decoder_start_token_id
    ta = Seq2SeqTrainingArguments(
        output_dir=str(args.out), num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr, weight_decay=0.01,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum, warmup_steps=args.warmup,
        lr_scheduler_type="linear", bf16=True, logging_steps=20, save_steps=args.save_steps, save_total_limit=3,
        report_to=[], dataloader_num_workers=args.workers, dataloader_persistent_workers=True,
        remove_unused_columns=False, ddp_find_unused_parameters=False, seed=0)
    if args.freeze_encoder:
        model.freeze_encoder()
    if args.teacher:
        teacher = WhisperForConditionalGeneration.from_pretrained(args.teacher, torch_dtype=torch.bfloat16,
                                                                  attn_implementation="sdpa").to(ta.device).eval()
        teacher.requires_grad_(False)
        if args.share_encoder:
            assert args.freeze_encoder, "--share-encoder needs --freeze-encoder"
            teacher.model.encoder = None                # never run: the model's encoder stands in for it
        soft = "all" if args.teacher_timed else "untimed"
        trainer = Distil(model=model, args=ta, train_dataset=ds, data_collator=lambda b: collate(b, sot, soft),
                         teacher=teacher, weight=args.kd, temp=args.kd_temp, share=args.share_encoder)
    else:
        trainer = Seq2SeqTrainer(model=model, args=ta, train_dataset=ds, data_collator=lambda b: collate(b, sot))
    last = sorted(args.out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    trainer.train(resume_from_checkpoint=str(last[-1]) if last else None)
    trainer.save_model(str(args.out / "final"))
    if trainer.is_world_process_zero():
        WhisperTokenizer.from_pretrained(args.model).save_pretrained(str(args.out / "final"))
        WhisperFeatureExtractor.from_pretrained(args.model).save_pretrained(str(args.out / "final"))
        print("STT_TRAIN_DONE")
