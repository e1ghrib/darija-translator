"""System E: a Darija-specialised LLM used as a translator (Atlas-Chat, MBZUAI-Paris, Gemma-2 based).

Atlas-Chat-9B reports chrF 50.4 / BLEU 28.0 on DODa-10K translation (arXiv 2409.17912, Table 2). The prompt
gives a few examples and, for each culture-bound word found in the sentence, the glossary hint, so the
model keeps or explains words that have no direct equivalent.
Needs ~20 GB GPU memory in bf16 (Atlas-Chat-2B: ~6 GB). Accept the model licence on Hugging Face and set HF_TOKEN
if the download is refused.
"""
from __future__ import annotations

import os

import torch

LANG_NAME = {"en": "English", "msa": "Modern Standard Arabic (الفصحى)"}
SHOTS = {
    "en": [("واش عندك الوقت غدا؟", "Do you have time tomorrow?"),
           ("bghit nmchi l7anout nchri lkhobz", "I want to go to the corner shop to buy bread.")],
    "msa": [("واش عندك الوقت غدا؟", "هل لديك وقت غدا؟"),
            ("bghit nmchi l7anout nchri lkhobz", "أريد أن أذهب إلى الدكان لأشتري الخبز.")],
}


class LLMTranslator:
    def __init__(self, model_name: str = "MBZUAI-Paris/Atlas-Chat-9B", glossary=None, dev: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok_kw = {"token": os.environ.get("HF_TOKEN") or None}
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left", **tok_kw)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map="auto", **tok_kw)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, device_map="auto",
                                                              **tok_kw)
        self.model.eval()
        self.glossary = glossary
        self.name = model_name

    def prompt(self, sent: str, tgt: str) -> str:
        lines = [f"Translate the Moroccan Darija sentence into {LANG_NAME[tgt]}. "
                 "Darija may be written in Arabic or Latin letters (Arabizi). Keep names unchanged. "
                 "For a word with no exact equivalent, keep it and add a short explanation in brackets. "
                 "Answer with the translation only.", ""]
        for s, t in SHOTS[tgt]:
            lines += [f"Darija: {s}", f"{LANG_NAME[tgt]}: {t}", ""]
        if self.glossary is not None:
            hints = [f"- {n['darija']}: {n['en'] if tgt == 'en' else n['msa']}" for n in self.glossary.annotate(sent)
                     if n["kind"] in ("no direct equivalent", "expression", "rare word")]
            if hints:
                lines += ["Glossary:", *hints, ""]
        lines += [f"Darija: {sent}", f"{LANG_NAME[tgt]}:"]
        msgs = [{"role": "user", "content": "\n".join(lines)}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def translate(self, sents: list[str], tgt: str, bs: int = 16, max_new_tokens: int = 128) -> list[str]:
        out = []
        for i in range(0, len(sents), bs):
            prompts = [self.prompt(s, tgt) for s in sents[i:i + bs]]
            enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
            for g in gen[:, enc["input_ids"].shape[1]:]:
                t = self.tok.decode(g, skip_special_tokens=True).strip()
                t = t.split("\n")[0].strip()
                for p in (f"{LANG_NAME[tgt]}:", "English:", "MSA:"):
                    if t.startswith(p):
                        t = t[len(p):].strip()
                out.append(t)
        return out
