"""The translator used by the Colab demo: fine-tuned NLLB (or Atlas-Chat) + transliteration + glossary."""
from __future__ import annotations

import os
import re
from pathlib import Path

from .glossary import load_glossary
from .text import Transliterator, normalize, script_of

BASE_MODEL = "facebook/nllb-200-distilled-600M"
HERE = Path(__file__).resolve().parent.parent


def find_model_dir() -> str:
    env = os.environ.get("DARIJA_MT_MODEL")
    if env:
        return env
    for root in (HERE, Path.cwd(), Path("/workspace/darija-mt"), Path("/workspace")):
        p = root / "outputs" / "nllb_finetuned"
        if (p / "config.json").exists():
            return str(p)
    return BASE_MODEL


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?؟\n])\s+", text.strip())
    return [p for p in parts if p.strip()]


class DarijaTranslator:
    def __init__(self, model: str | None = None, engine: str | None = None, beams: int | None = None):
        self.engine = engine or os.environ.get("DARIJA_MT_ENGINE", "nllb")
        self.model_name = model or (os.environ.get("DARIJA_MT_LLM", "MBZUAI-Paris/Atlas-Chat-9B")
                                    if self.engine == "llm" else find_model_dir())
        nllb_dir = find_model_dir()
        sides = [Path(nllb_dir), HERE / "outputs", Path.cwd() / "outputs"]
        side = next((p for p in sides if (p / "glossary.json").exists()), sides[0])
        self.translit = Transliterator.load(side / "transliteration.json")
        self.glossary = load_glossary(side / "glossary.json")
        fine_tuned = not self.model_name.startswith("facebook/")
        if self.engine == "llm":
            from .llm import LLMTranslator
            self.mt = LLMTranslator(self.model_name, glossary=self.glossary)
        else:
            from .nllb import NLLBTranslator
            self.mt = NLLBTranslator(self.model_name, beams=beams or int(os.environ.get("DARIJA_MT_BEAMS", 5)),
                                     transliterate=None if fine_tuned else self._to_arabic)
        self.label = f"{self.engine}: {self.model_name}"

    def _to_arabic(self, s: str) -> str:
        return s if script_of(s) == "arabic" else self.translit(s)

    def translate(self, text: str, targets=("en", "msa")) -> dict:
        text = (text or "").strip()
        if not text:
            return {"darija_arabic": "", "en": "", "msa": "", "notes": [], "repaired": []}
        sents = split_sentences(text)
        result = {"darija_arabic": " ".join(self._to_arabic(s) for s in sents), "notes": self.glossary.annotate(text),
                  "repaired": [], "script": script_of(text), "model": self.label}
        for tgt in targets:
            hyps = self.mt.translate(sents, tgt)
            fixed = []
            for h in hyps:
                h2, rep = self.glossary.repair(h, tgt, translit=self.translit)
                fixed.append(h2)
                result["repaired"] += rep
            result[tgt] = " ".join(fixed)
        return result
