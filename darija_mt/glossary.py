"""Words with no direct English / MSA equivalent, and words the model has never seen.

Three sources, most trusted first:
  1. data/cultural_glossary.csv: hand-written entries for culture-bound words (tagine, hchouma, tbarkellah...),
     each with an English and MSA rendering, a short explanation and a policy: "keep" (borrow the word and
     explain it, as human translators do) or "gloss" (translate the meaning).
  2. The DODa lexicon: ~60K Darija words with up to 6 Latin spellings, Arabic script and English.
  3. Spelling matching (vowels, doubled letters, y/i) and clitic stripping (l-, f-, b-, ka-, -ha, -ek, -ch ...).

How it is used:
  * training: glossary and lexicon pairs are added as short training examples, so the model learns them;
  * inference: `annotate()` lists the culture-bound and unknown words of a sentence with explanations (shown
    in the app next to the translation), and `repair()` replaces words the model copied untranslated
    (Arabic script left in English output, Arabizi left in MSA output) with the glossary rendering.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .text import AR_CHAR, normalize, skeleton, tag, tokenize

HERE = Path(__file__).resolve().parent
CULTURAL_CSV = HERE.parent / "data" / "cultural_glossary.csv"

AR_PREFIXES = ["وال", "بال", "فال", "كال", "ال", "كن", "كي", "كت", "تي", "غا", "و", "ف", "ب", "ل", "ك"]
AR_SUFFIXES = ["كوم", "هوم", "ناش", "كش", "هاش", "ها", "هم", "نا", "ني", "كم", "ك", "ه", "و", "ش", "ي"]
LA_PREFIXES = ["wal", "bel", "fel", "l", "f", "b", "w", "ka", "ki", "ta", "ti", "kan", "kat", "gha", "ghadi"]
LA_SUFFIXES = ["hom", "kom", "nach", "kch", "hach", "ha", "ek", "k", "ni", "na", "o", "ou", "ch", "i"]


@dataclass
class Entry:
    darija: str
    en: list[str]
    msa: str = ""
    note: str = ""
    policy: str = "gloss"
    darija_ar: str = ""
    source: str = "lexicon"
    variants: list[str] = field(default_factory=list)


class Glossary:
    def __init__(self):
        self.index: dict[str, Entry] = {}
        self.skel: dict[str, str] = {}
        self.max_ngram = 1
        self.known_words: set[str] = set()          # every word seen in training data

    # ------------------------------------------------------------------ building
    def _add(self, key: str, e: Entry, override: bool = False):
        k = normalize(key)
        if not k:
            return
        if k in self.index and not override:
            old = self.index[k]
            for s in e.en:
                if s not in old.en and len(old.en) < 4:
                    old.en.append(s)
            return
        self.index[k] = e
        self.max_ngram = max(self.max_ngram, len(k.split()))
        if not AR_CHAR.search(k) and " " not in k:
            self.skel.setdefault(skeleton(k), k)

    def add_cultural(self, path: Path = CULTURAL_CSV):
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                variants = [v for v in r["latin"].split("|") if v]
                e = Entry(darija=r["darija_ar"], en=[r["en"]], msa=r["msa"], note=r["note"], policy=r["policy"],
                          darija_ar=r["darija_ar"], source="cultural", variants=variants)
                for k in [r["darija_ar"], *variants]:
                    self._add(k, e, override=True)
        return self

    def add_doda_lexicon(self, doda_dir: Path):
        files = list(doda_dir.glob("semantic categories/*.csv")) + list(doda_dir.glob("syntactic categories/*.csv")) \
            + list(doda_dir.glob("x-tra/*.csv"))
        n = 0
        for f in files:
            with open(f, encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    en = (r.get("eng") or r.get("english") or "").strip()
                    ar = (r.get("darija_ar") or "").strip()
                    if not en:
                        continue
                    variants = [r[k].strip() for k in r if k and (re.fullmatch(r"n\d", k) or k == "darija") and r[k]]
                    e = Entry(darija=variants[0] if variants else ar, en=[en], darija_ar=ar,
                              source=f"doda:{f.stem}", variants=variants)
                    for k in [ar, *variants]:
                        self._add(k, e)
                    n += 1
        print(f"[glossary] DODa lexicon: {n} entries from {len(files)} files")
        return self

    def add_known_words(self, sentences):
        for s in sentences:
            self.known_words.update(t for t in tokenize(normalize(s)) if tag(t) in ("AR", "ARABIZI"))

    @classmethod
    def build(cls, doda_dir: Path | None = None) -> "Glossary":
        g = cls()
        if doda_dir and Path(doda_dir).exists():
            g.add_doda_lexicon(Path(doda_dir))
        g.add_cultural()                       # last: cultural entries win
        return g

    # ------------------------------------------------------------------ lookup
    def _strip_variants(self, w: str):
        ar = bool(AR_CHAR.search(w))
        pre, suf = (AR_PREFIXES, AR_SUFFIXES) if ar else (LA_PREFIXES, LA_SUFFIXES)
        for p in [""] + pre:
            if p and not w.startswith(p):
                continue
            core = w[len(p):]
            for s in [""] + suf:
                if s and not core.endswith(s):
                    continue
                base = core[: len(core) - len(s)] if s else core
                if len(base) >= 2 and (p or s):
                    yield base

    def lookup_word(self, w: str) -> tuple[Entry | None, str]:
        w = normalize(w)
        if w in self.index:
            return self.index[w], "exact"
        if not AR_CHAR.search(w):
            k = self.skel.get(skeleton(w))
            if k:
                return self.index[k], "spelling"
        for base in self._strip_variants(w):
            if base in self.index:
                return self.index[base], "stem"
        return None, ""

    def find(self, text: str):
        """Greedy longest match over n-grams. Yields (surface, Entry, how)."""
        toks = [t for t in tokenize(normalize(text)) if tag(t) in ("AR", "ARABIZI", "FR")]
        i = 0
        while i < len(toks):
            for n in range(min(self.max_ngram, len(toks) - i), 0, -1):
                span = " ".join(toks[i:i + n])
                if n > 1:
                    e = self.index.get(span)
                    how = "exact"
                else:
                    e, how = self.lookup_word(span)
                if e:
                    yield span, e, how
                    i += n
                    break
            else:
                yield toks[i], None, ""
                i += 1

    # ------------------------------------------------------------------ inference helpers
    def annotate(self, text: str) -> list[dict]:
        """Culture-bound words (with explanation) and words unknown to training data and lexicon."""
        notes, seen = [], set()
        for surface, e, how in self.find(text):
            if surface in seen:
                continue
            seen.add(surface)
            if e is not None and e.source == "cultural":
                if e.policy == "keep" or e.note:
                    notes.append({"darija": surface,
                                  "kind": "no direct equivalent" if e.policy == "keep" else "expression",
                                  "en": e.en[0], "msa": e.msa, "note": e.note})
            elif e is None and self.known_words and surface not in self.known_words and tag(surface) != "FR":
                notes.append({"darija": surface, "kind": "unknown word", "en": "", "msa": "",
                              "note": "Not in the training data or the lexicon: the translation may guess it."})
            elif e is not None and self.known_words and surface not in self.known_words:
                notes.append({"darija": surface, "kind": "rare word", "en": " / ".join(e.en[:3]),
                              "msa": e.msa, "note": f"From the DODa lexicon ({how} match)."})
        return notes

    def repair(self, hyp: str, tgt: str, translit=None) -> tuple[str, list[str]]:
        """Replace words the model left untranslated. Returns (fixed text, list of replaced words)."""
        fixed = []

        def sub_en(m):
            w = m.group(0)
            e, _ = self.lookup_word(w)
            if e:
                fixed.append(w)
                return e.en[0]
            return w

        def sub_msa(m):
            w = m.group(0)
            if tag(w.lower()) != "ARABIZI" or w[:1].isupper():      # keep names and French words
                return w
            e, _ = self.lookup_word(w)
            if e and e.msa:
                fixed.append(w)
                return e.msa
            if translit is not None:
                fixed.append(w)
                return translit(w)
            return w

        if tgt == "en":
            out = re.sub(r"[\u0621-\u064A\u0671-\u06D3]+(?:\s+[\u0621-\u064A\u0671-\u06D3]+)*", sub_en, hyp)
        else:
            out = re.sub(r"\b[A-Za-z0-9']*[A-Za-z][A-Za-z0-9']*\b", sub_msa, hyp)
        return out, fixed

    def training_pairs(self, max_lexicon: int = 60000) -> list[dict]:
        """Short (Darija into English/Modern Standard Arabic) examples from the glossary, to teach the model rare words."""
        rows, seen = [], set()
        for e in self.index.values():
            if id(e) in seen:
                continue
            seen.add(id(e))
            srcs = [s for s in [e.darija_ar, *e.variants[:2]] if s]
            for s in srcs:
                if e.source == "cultural":
                    rows.append({"src": s, "tgt": e.en[0], "lang": "en", "source": "glossary"})
                    if e.msa:
                        rows.append({"src": s, "tgt": e.msa, "lang": "msa", "source": "glossary"})
                elif len(rows) < max_lexicon:
                    rows.append({"src": s, "tgt": e.en[0], "lang": "en", "source": "lexicon"})
        return rows


def save_glossary(g: Glossary, path: Path):
    import json
    entries, keys = {}, {}
    for k, e in g.index.items():
        entries.setdefault(id(e), e)
        keys[k] = id(e)
    ids = {i: n for n, i in enumerate(entries)}
    data = {"entries": [e.__dict__ for e in entries.values()], "keys": {k: ids[i] for k, i in keys.items()},
            "known_words": sorted(g.known_words)}
    Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def load_glossary(path: Path | None) -> Glossary:
    import json
    g = Glossary()
    if path and Path(path).exists():
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = [Entry(**d) for d in data["entries"]]
        for k, i in data["keys"].items():
            g.index[k] = entries[i]
            g.max_ngram = max(g.max_ngram, len(k.split()))
            if not AR_CHAR.search(k) and " " not in k:
                g.skel.setdefault(skeleton(k), k)
        g.known_words = set(data.get("known_words", []))
    else:
        g.add_cultural()
    return g
