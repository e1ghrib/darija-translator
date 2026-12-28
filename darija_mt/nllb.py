"""NLLB-200 (Meta's 200-language Transformer, which already knows Moroccan Arabic `ary_Arab`):
zero-shot translation and full fine-tuning on the combined corpus, one model for both directions
(Darija -> English with `eng_Latn`, Darija -> MSA with `arb_Arab`). Darija is fed in both scripts."""
from __future__ import annotations

import inspect
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SRC_CODE = "ary_Arab"
TGT_CODE = {"en": "eng_Latn", "msa": "arb_Arab"}
GOLD_SOURCES = {"doda10k", "doda_human", "madar_rab", "madar_fes", "glossary"}


def device() -> str:
    return os.environ.get("DARIJA_MT_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


def build_examples(train: pd.DataFrame, glossary_rows: list[dict], profile: dict, seed: int = 42) -> pd.DataFrame:
    """One row per (source sentence, target sentence, target language)."""
    rows = []
    for r in train.itertuples(index=False):
        for src in {r.darija_ar, r.darija_latn} - {""}:
            if r.en:
                rows.append((src, r.en, "en", r.source))
            if r.msa:
                rows.append((src, r.msa, "msa", r.source))
    ex = pd.DataFrame(rows, columns=["src", "tgt", "lang", "source"])
    gl = pd.DataFrame(glossary_rows)
    rng = np.random.RandomState(seed)

    gold = ex[ex.source.isin(GOLD_SOURCES)]
    rest = ex[~ex.source.isin(GOLD_SOURCES)]
    cap = profile["max_examples"]
    if len(gold) * profile["gold_upsample"] + len(gl) > cap:          # small budgets (quick runs): sample gold too
        gold = gold.sample(min(len(gold), cap // (2 * profile["gold_upsample"])), random_state=rng)
        gl = gl.sample(min(len(gl), cap // 4), random_state=rng)
    budget = max(0, cap - len(gold) * profile["gold_upsample"] - len(gl))
    if len(rest) > budget:
        rest = rest.sample(budget, random_state=rng)
    parts = [gold] * profile["gold_upsample"] + [rest, gl]
    ex = pd.concat(parts, ignore_index=True)

    msa = ex[ex.lang == "msa"]
    share = len(msa) / max(1, len(ex))
    want = profile["msa_min_share"]
    if 0 < share < want:                                   # MSA data is scarcer: upsample it
        k = int(math.ceil(want * (len(ex) - len(msa)) / (1 - want) / len(msa))) - 1
        ex = pd.concat([ex] + [msa] * max(0, k), ignore_index=True)
    ex = ex.sample(frac=1.0, random_state=rng).reset_index(drop=True)
    print(f"[nllb] {len(ex)} training examples | by target: {ex.lang.value_counts().to_dict()} "
          f"| by source: {ex.source.value_counts().to_dict()}", flush=True)
    return ex


def load(model_name: str, dtype=None):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name, src_lang=SRC_CODE, token=os.environ.get("HF_TOKEN") or None)
    kw = {"token": os.environ.get("HF_TOKEN") or None}
    if dtype is not None:
        kw["dtype" if "dtype" in inspect.signature(AutoModelForSeq2SeqLM.from_pretrained).parameters else "torch_dtype"] = dtype
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **kw)
    except TypeError:
        kw["torch_dtype"] = kw.pop("dtype", None)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **kw)
    return model, tok


def _tokenize(tok, df: pd.DataFrame, max_len: int):
    from datasets import Dataset, concatenate_datasets
    parts = []
    for lang, g in df.groupby("lang"):
        tok.src_lang, tok.tgt_lang = SRC_CODE, TGT_CODE[lang]
        d = Dataset.from_pandas(g[["src", "tgt"]].reset_index(drop=True))
        d = d.map(lambda b: tok(b["src"], text_target=b["tgt"], max_length=max_len, truncation=True),
                  batched=True, remove_columns=["src", "tgt"])
        parts.append(d)
    return concatenate_datasets(parts).shuffle(seed=42)


def _shift_right(labels, pad_id: int, start_id: int):
    out = labels.new_full(labels.shape, pad_id)
    out[:, 1:] = labels[:, :-1].clone()
    out[:, 0] = start_id
    return out.masked_fill(out == -100, pad_id)


def _make_collator():
    from transformers import DataCollatorForSeq2Seq

    class Collator(DataCollatorForSeq2Seq):
        """Always builds decoder_input_ids: with label smoothing the Trainer removes `labels` before the forward
        pass, and some transformers versions do not add decoder inputs for NLLB/M2M100 in the collator."""

        def __call__(self, features, return_tensors=None):
            batch = super().__call__(features, return_tensors)
            if "decoder_input_ids" not in batch and "labels" in batch:
                cfg = self.model.config
                batch["decoder_input_ids"] = _shift_right(batch["labels"], cfg.pad_token_id,
                                                          cfg.decoder_start_token_id)
            return batch
    return Collator


def finetune(base: str, examples: pd.DataFrame, valid: pd.DataFrame, out_dir: Path, profile: dict) -> Path:
    from transformers import (DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments,
                              EarlyStoppingCallback)
    _Collator = _make_collator()
    model, tok = load(base)
    if profile.get("grad_ckpt"):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    train_ds = _tokenize(tok, examples, profile["max_len"])
    vrows = [(s, t, l) for r in valid.itertuples(index=False) for s in {r.darija_ar, r.darija_latn} - {""}
             for t, l in ((r.en, "en"), (r.msa, "msa")) if t]
    val_df = pd.DataFrame(vrows, columns=["src", "tgt", "lang"]).sample(frac=1, random_state=0).head(2000)
    val_ds = _tokenize(tok, val_df, profile["max_len"])

    bs, ga = profile["batch_size"], profile["grad_accum"]
    steps = math.ceil(len(train_ds) / (bs * ga)) * profile["epochs"]
    eval_every = max(200, steps // 10)
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    args = dict(
        output_dir=str(out_dir / "checkpoints"), per_device_train_batch_size=bs, per_device_eval_batch_size=bs * 2,
        gradient_accumulation_steps=ga, learning_rate=profile["lr"], num_train_epochs=profile["epochs"],
        warmup_steps=min(1000, max(50, steps // 20)), lr_scheduler_type="inverse_sqrt" if steps > 2000 else "linear",
        weight_decay=0.0, label_smoothing_factor=0.1, max_grad_norm=1.0,
        optim=profile.get("optim", "adamw_torch"), bf16=bf16, fp16=False,
        logging_steps=50, save_strategy="steps", save_steps=eval_every, eval_steps=eval_every,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        predict_with_generate=False, report_to="none", dataloader_num_workers=2, group_by_length=True,
        seed=42,
    )
    sig = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    args["eval_strategy" if "eval_strategy" in sig else "evaluation_strategy"] = "steps"
    args = {k: v for k, v in args.items() if k in sig}
    targs = Seq2SeqTrainingArguments(**args)
    tkw = dict(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
               data_collator=_Collator(tok, model=model, pad_to_multiple_of=8),
               callbacks=[EarlyStoppingCallback(early_stopping_patience=3)])
    tkw["processing_class" if "processing_class" in inspect.signature(Seq2SeqTrainer.__init__).parameters
        else "tokenizer"] = tok
    print(f"[nllb] fine-tuning {base}: {len(train_ds)} examples, {steps} optimizer steps, bf16={bf16}", flush=True)
    trainer = Seq2SeqTrainer(**tkw)
    trainer.train()
    final = out_dir / "nllb_finetuned"
    model.config.use_cache = True
    trainer.save_model(str(final))
    tok.save_pretrained(str(final))
    return final


class NLLBTranslator:
    def __init__(self, model_name: str, beams: int = 5, dev: str | None = None, transliterate=None):
        self.dev = dev or device()
        dtype = torch.bfloat16 if self.dev == "cuda" and torch.cuda.is_bf16_supported() else None
        self.model, self.tok = load(model_name, dtype)
        self.model.to(self.dev).eval()
        # The model is saved with max_length=200: next to max_new_tokens in translate(), it prints a warning per call.
        self.model.generation_config.max_length = None
        self.beams = beams
        self.transliterate = transliterate          # used for the zero-shot model, which only knows Arabic script
        self.name = model_name

    @torch.inference_mode()
    def translate(self, sents: list[str], tgt: str, bs: int = 32, max_new_tokens: int = 128,
                  nbest: int = 1) -> list:
        """One translation per sentence, or a list of `nbest` candidates per sentence when nbest > 1."""
        if self.transliterate is not None:
            sents = [self.transliterate(s) for s in sents]
        self.tok.src_lang = SRC_CODE
        bos = self.tok.convert_tokens_to_ids(TGT_CODE[tgt])
        order = sorted(range(len(sents)), key=lambda i: len(sents[i]))
        out: list = [""] * len(sents)
        nbest = min(nbest, self.beams)
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            enc = self.tok([sents[j] for j in idx], return_tensors="pt", padding=True, truncation=True,
                           max_length=256).to(self.dev)
            gen = self.model.generate(**enc, forced_bos_token_id=bos, num_beams=self.beams,
                                      num_return_sequences=nbest,
                                      max_new_tokens=max_new_tokens, no_repeat_ngram_size=4,
                                      repetition_penalty=1.1)
            texts = [t.strip() for t in self.tok.batch_decode(gen, skip_special_tokens=True)]
            for k, j in enumerate(idx):
                out[j] = texts[k] if nbest == 1 else texts[k * nbest:(k + 1) * nbest]
        return out
