#!/usr/bin/env python3
"""Fine-tune the expressive TTS on roundtrip/pack.py's blocks. RUNS ON GPUs, under torchrun.

    torchrun --nproc_per_node 8 -m roundtrip.tts_train --pack $MELATI_DATA/roundtrip/pack \
        --out $MELATI_DATA/roundtrip/tts --epochs 2

The released model's recipe (Scicom-AI-Enterprise-Organization/Multilingual-TTS, qwen3_muonadamw_post.py) at
fine-tuning strength: every token of a document is trained, documents in a block never attend to each other
(flash attention over each document's own span), the loss is Liger's fused linear cross-entropy, fp32 weights under
bf16 autocast. Two changes: AdamW alone at a fine-tuning rate instead of Muon with AdamW, and no document is trained
to predict the next document's first token.

--event-weight W counts the speech tokens inside a point tag's stretch of audio W times in the loss (the blocks'
`wspans`, from `pack.py --events`). The sum is still divided by the number of tokens, so every other token's
gradient is what it was.
"""
import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss, apply_liger_kernel_to_qwen3
from transformers import AutoTokenizer, Qwen3ForCausalLM, Trainer, TrainingArguments

apply_liger_kernel_to_qwen3(rope=True, swiglu=True, rms_norm=True, cross_entropy=False,
                            fused_linear_cross_entropy=False)


class Model(Qwen3ForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        self.ce = LigerFusedLinearCrossEntropyLoss(reduction="sum")
        self.ce_each = LigerFusedLinearCrossEntropyLoss(reduction="none")

    def forward(self, input_ids, position_ids=None, labels=None, num_items_in_batch=None, weights=None, **kwargs):
        out = self.model(input_ids=input_ids, position_ids=position_ids, **kwargs)
        if labels is None:
            return out
        h = out.last_hidden_state[:, :-1].reshape(-1, out.last_hidden_state.shape[-1])
        y = labels[..., 1:].reshape(-1)
        if weights is None:
            loss = self.ce(self.lm_head.weight, h, y)
        else:
            loss = (self.ce_each(self.lm_head.weight, h, y) * weights[..., 1:].reshape(-1).to(h.dtype)).sum()
        n = num_items_in_batch if num_items_in_batch is not None else (y != -100).sum()
        return {"loss": loss / n.to(loss.device)}


class Blocks(torch.utils.data.Dataset):
    def __init__(self, folder: Path, event_weight: float = 1.0):
        t = pa.concat_tables(pq.read_table(p) for p in sorted(folder.glob("blocks-*.parquet")))
        self.ids, self.lens = t.column("input_ids"), t.column("lens")
        self.weight = event_weight
        self.spans = t.column("wspans") if event_weight != 1.0 else None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        d = {"input_ids": np.asarray(self.ids[i].values, dtype=np.int64),
             "lens": np.asarray(self.lens[i].values, dtype=np.int64)}
        if self.spans is not None:
            w = np.ones(len(d["input_ids"]), dtype=np.float32)
            sp = np.asarray(self.spans[i].values, dtype=np.int64)
            for a, b in zip(sp[0::2], sp[1::2]):
                w[a:b] = self.weight
            d["weights"] = w
        return d


def collate(batch):
    out = _collate(batch)
    if "weights" in batch[0]:
        out["weights"] = torch.from_numpy(np.concatenate([b["weights"] for b in batch]))[None]
    return out


def _collate(batch):
    ids = np.concatenate([b["input_ids"] for b in batch])
    lens = np.concatenate([b["lens"] for b in batch])
    pos = np.concatenate([np.arange(n) for n in lens])
    labels = ids.copy()
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    labels[starts] = -100                              # the first token of a document is not predicted from the last
    cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32)
    m = int(lens.max())
    return {"input_ids": torch.from_numpy(ids)[None], "position_ids": torch.from_numpy(pos)[None],
            "labels": torch.from_numpy(labels)[None], "cu_seq_lens_q": cu, "cu_seq_lens_k": cu,
            "max_length_q": m, "max_length_k": m}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Scicom-intl/Multilingual-Expressive-TTS-1.7B")
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=4, help="blocks a GPU a step")
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=-1, help="a smoke test")
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--event-weight", type=float, default=1.0, help="what a speech token inside a point tag's sound counts")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = Model.from_pretrained(args.model, attn_implementation="kernels-community/vllm-flash-attn3",
                                  torch_dtype=torch.float32)
    ta = TrainingArguments(
        output_dir=str(args.out), num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr, weight_decay=0.01,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum, warmup_steps=args.warmup,
        lr_scheduler_type="cosine", bf16=True, gradient_checkpointing=True, logging_steps=10,
        save_steps=args.save_steps, save_total_limit=3, save_only_model=False, report_to=[],
        dataloader_num_workers=4, remove_unused_columns=False, ddp_find_unused_parameters=False, seed=0)
    trainer = Trainer(model=model, args=ta, train_dataset=Blocks(args.pack, args.event_weight), data_collator=collate,
                      processing_class=tok)
    last = sorted(args.out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    trainer.train(resume_from_checkpoint=str(last[-1]) if last else None)
    trainer.save_model(str(args.out / "final"))
    tok.save_pretrained(str(args.out / "final"))
    if trainer.is_world_process_zero():
        cfg = args.out / "final" / "config.json"         # a plain Qwen3 checkpoint, loadable without this file
        cfg.write_text(cfg.read_text().replace('"Model"', '"Qwen3ForCausalLM"'))
        print("TTS_TRAIN_DONE")
