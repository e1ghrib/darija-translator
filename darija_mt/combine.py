"""System F: one answer from several systems.

1. Translation memory first: if an almost identical sentence was already translated by a human, reuse it.
2. Otherwise consensus (MBR-style) choice: every system proposes candidates, and the one that agrees most with
   the others (mean sentence chrF++) wins. An outlier or a hallucination agrees with nobody, so it loses.
3. The glossary repair runs on the winner, for words that every system left untranslated.
"""
from __future__ import annotations

import sacrebleu

from .text import normalize

_CHRF = sacrebleu.CHRF(word_order=2)


def consensus(cands: list[str], weights: list[float] | None = None) -> int:
    """Index of the candidate closest to the others. Duplicates count as votes; ties go to the earliest."""
    keep = [i for i, c in enumerate(cands) if c and c.strip()]
    if not keep:
        return 0
    w = weights or [1.0] * len(cands)
    norm = [normalize(c or "") for c in cands]
    best, best_score = keep[0], -1.0
    for i in keep:
        others = [j for j in keep if j != i]
        tot = sum(w[j] for j in others)
        s = sum(w[j] * _CHRF.sentence_score(norm[i], [norm[j]]).score for j in others) / tot if tot else 0.0
        if s > best_score + 1e-9:
            best, best_score = i, s
    return best


class CombinedSystem:
    """systems: list of (name, fn, weight), most trusted first; fn(sentences, target) returns one string or a
    list of candidate strings per sentence. memory: a TranslationMemory, or None."""

    def __init__(self, systems, memory=None, glossary=None, translit=None, threshold: float = 0.95):
        self.systems, self.memory = systems, memory
        self.glossary, self.translit, self.threshold = glossary, translit, threshold
        self.origin: list[str] = []

    def translate(self, sents: list[str], tgt: str) -> list[str]:
        mem = self.memory.search(sents, tgt) if self.memory else [("", 0.0)] * len(sents)
        outs = [(name, fn(sents, tgt), w) for name, fn, w in self.systems]
        result, self.origin = [], []
        for i, (m_txt, m_sim) in enumerate(mem):
            if m_txt and m_sim >= self.threshold:
                hyp, who = m_txt, "memory"
            else:
                cands, names, weights = [], [], []
                for name, out, w in outs:
                    c = [out[i]] if isinstance(out[i], str) else list(out[i])
                    cands += c
                    names += [name] * len(c)
                    weights += [w / max(1, len(c))] * len(c)
                k = consensus(cands, weights)
                hyp, who = cands[k], names[k]
            if self.glossary:
                hyp, _ = self.glossary.repair(hyp, tgt, translit=self.translit)
            result.append(hyp)
            self.origin.append(who)
        return result
