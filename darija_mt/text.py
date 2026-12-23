"""Text normalization, script detection and Arabizi (Latin-script Darija) -> Arabic transliteration.

Course link: preprocessing (Ch. 3): normalization, regex tokenization, token tags, spelling matcher.
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

AR_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]")
AR_LETTERS = "\u0621-\u063A\u0641-\u064A\u0660-\u0669\u0671-\u06D3"
AR_CHAR = re.compile(rf"[{AR_LETTERS}]")
LATIN_CHAR = re.compile(r"[A-Za-zÀ-ÿ]")
TOKEN_RE = re.compile(rf"[{AR_LETTERS}]+|[A-Za-zÀ-ÿ0-9']+|[^\s\w]", re.UNICODE)

FRENCH = set("""le la les un une des de du et est sont je tu il elle nous vous ils pas oui non merci bonjour bonsoir
salut avec pour dans sur mais ou donc très tres bien mal ça ca cette ce cet voiture travail rendez-vous problème
probleme normal déjà deja toujours vraiment weekend télé tele portable ordinateur""".split())


def normalize(text: str, fold_msa: bool = False) -> str:
    """NFKC, no tatweel/diacritics, unified alef, lower-case Latin, squeezed letter repeats (bzaaaaf -> bzaaf)."""
    t = unicodedata.normalize("NFKC", str(text or "")).replace("\u0640", "")
    t = AR_DIACRITICS.sub("", t)
    t = re.sub(r"[إأآٱ]", "ا", t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    if fold_msa:                                   # extra folding used only for scoring MSA
        t = t.replace("ى", "ي").replace("ة", "ه")
    t = re.sub(r"[A-Za-zÀ-ÿ]+", lambda m: m.group(0).lower(), t)
    return re.sub(r"\s+", " ", t).strip()


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def arabic_ratio(text: str) -> float:
    a = len(AR_CHAR.findall(text))
    lat = len(LATIN_CHAR.findall(text))
    return a / max(1, a + lat)


def script_of(text: str) -> str:
    """'arabic', 'latin' or 'mixed'."""
    r = arabic_ratio(text)
    return "arabic" if r >= 0.7 else ("latin" if r <= 0.3 else "mixed")


def tag(token: str) -> str:
    if AR_CHAR.search(token):
        return "AR"
    if re.fullmatch(r"[^\w]+", token):
        return "PUNCT"
    if token.isdigit():
        return "NUM"
    if re.search(r"[àâçéèêëîïôûùüÿœ]", token) or token in FRENCH:
        return "FR"
    return "ARABIZI"


def skeleton(w: str) -> str:
    """Spelling key: two Arabizi spellings match when they differ only by vowels, doubled letters or y/i."""
    w = w.lower().replace("y", "i")
    w = re.sub(r"(.)\1+", r"\1", w)
    return w[0] + re.sub(r"[aeiou]", "", w[1:]) if w else w


RULES = [("ch", "ش"), ("sh", "ش"), ("kh", "خ"), ("gh", "غ"), ("ou", "و"), ("oo", "و"), ("ee", "ي"),
         ("3", "ع"), ("7", "ح"), ("9", "ق"), ("5", "خ"), ("2", "ء"), ("8", "ه"),
         ("b", "ب"), ("t", "ت"), ("j", "ج"), ("d", "د"), ("r", "ر"), ("z", "ز"), ("s", "س"), ("f", "ف"),
         ("q", "ق"), ("k", "ك"), ("l", "ل"), ("m", "م"), ("n", "ن"), ("h", "ه"), ("w", "و"), ("y", "ي"),
         ("g", "ڭ"), ("p", "ب"), ("v", "ف"), ("x", "كس"), ("c", "ك"), ("i", "ي"), ("u", "و"), ("o", "و"),
         ("e", ""), ("a", "")]


def char_rules(w: str) -> str:
    w = w.lower()
    out, i = "", 0
    while i < len(w):
        for src, dst in RULES:
            if w.startswith(src, i):
                out += dst
                i += len(src)
                break
        else:
            out += w[i]
            i += 1
    if w and w[0] in "aeiou":
        out = "ا" + out
    if w.endswith("a"):
        out += "ة" if len(w) > 3 else "ا"
    return out or w


class Transliterator:
    """Arabizi -> Arabic script in three tries: lexicon, spelling matcher, character rules."""

    def __init__(self, lexicon: dict[str, Counter] | None = None):
        self.counts: dict[str, Counter] = defaultdict(Counter)
        for k, c in (lexicon or {}).items():
            self.counts[k].update(c)
        self._rebuild()

    def _rebuild(self):
        self.best = {k: c.most_common(1)[0][0] for k, c in self.counts.items() if c}
        self.skel: dict[str, Counter] = defaultdict(Counter)
        for k, c in self.counts.items():
            self.skel[skeleton(k)][k] += sum(c.values())

    def add(self, latin: str, arabic: str, n: int = 1):
        latin, arabic = normalize(latin), normalize(arabic)
        if latin and arabic and tag(latin) == "ARABIZI" and AR_CHAR.search(arabic):
            self.counts[latin][arabic] += n

    def learn_from_pairs(self, pairs):
        """Align Latin/Arabic sentences with the same number of words, word by word."""
        for la, ar in pairs:
            lt = [t for t in tokenize(normalize(la)) if tag(t) != "PUNCT"]
            at = [t for t in tokenize(normalize(ar)) if tag(t) != "PUNCT"]
            if lt and len(lt) == len(at):
                for l, a in zip(lt, at):
                    if tag(l) == "ARABIZI" and tag(a) == "AR":
                        self.counts[l][a] += 1
        self._rebuild()
        return self

    def word(self, w: str) -> tuple[str, str]:
        if w in self.best:
            return self.best[w], "lexicon"
        cands = self.skel.get(skeleton(w))
        if cands:
            return self.best[cands.most_common(1)[0][0]], "spelling"
        return char_rules(w), "rules"

    def __call__(self, text: str) -> str:
        out = []
        for t in tokenize(normalize(text)):
            out.append(self.word(t)[0] if tag(t) == "ARABIZI" else t)
        s = re.sub(r"\s+([?!.,؟،])", r"\1", " ".join(out))
        return s.replace("?", "؟").replace(",", "،")

    def save(self, path: str | Path):
        data = {k: dict(c.most_common(3)) for k, c in self.counts.items()}
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path | None) -> "Transliterator":
        if path and Path(path).exists():
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            return cls({k: Counter(v) for k, v in raw.items()})
        return cls()
