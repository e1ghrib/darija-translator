"""Data collection (Ch. 1-2): every open Darija parallel source we could find, cleaned, de-duplicated and split.

Each loader returns a DataFrame with the columns
    darija_ar  Darija in Arabic script ("" if unknown)
    darija_latn Darija in Latin script / Arabizi ("" if unknown)
    en         English ("" if missing)
    msa        Modern Standard Arabic ("" if missing)
    source     short name of the source
A source that cannot be downloaded (no network, gated without a token, renamed) is skipped with a warning,
so the pipeline always runs with whatever is available.
"""
from __future__ import annotations

import csv
import glob
import io
import json
import os
import subprocess
import unicodedata
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .text import AR_CHAR, normalize, script_of, tag, tokenize

COLS = ["darija_ar", "darija_latn", "en", "msa", "source"]
DODA_GIT = "https://github.com/darija-open-dataset/dataset.git"
DODA_500K_URL = ("https://media.githubusercontent.com/media/darija-open-dataset/dataset/main/"
                 "doda-500k/darija_parallel.jsonl")


# Corpora whose licence allows redistribution are stored in the repository (data/corpora/, see its README), so that
# training does not depend on the Hugging Face servers for them. DMT_DATA=hub downloads the originals instead.
LOCAL = Path(__file__).resolve().parent.parent / "data" / "corpora"


def use_local() -> bool:
    return os.environ.get("DMT_DATA", "local") != "hub"


def stored(name: str, loader, cap: int | None = None) -> pd.DataFrame:
    """The corpus stored in the repository (one or several parquet parts), otherwise the one `loader` downloads."""
    parts = sorted(LOCAL.glob(f"{name}*.parquet")) if use_local() else []
    if parts:
        df = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True)
        log(f"{name}: read from {LOCAL.name}/ ({len(parts)} file(s))")
    else:
        df = loader()
    return df.sample(cap, random_state=0) if cap and len(df) > cap else df


def log(*a):
    print("[data]", *a, flush=True)


def _pick(df: pd.DataFrame, *names: str) -> str | None:
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    for n in names:                                  # substring match as a fallback
        for lc, c in low.items():
            if n.lower() in lc:
                return c
    return None


def _frame(**cols) -> pd.DataFrame:
    n = max(len(v) for v in cols.values() if not isinstance(v, str))
    out = {}
    for c in COLS:
        v = cols.get(c, "")
        out[c] = [v] * n if isinstance(v, str) else list(v)
    df = pd.DataFrame(out)
    for c in COLS:
        df[c] = df[c].fillna("").astype(str).str.strip().replace({"nan": "", "None": ""})
    return df


def _nfkc(s: str) -> str:
    """Many web comments use Arabic presentation forms (U+FExx): the same letters, but unknown to every filter."""
    return unicodedata.normalize("NFKC", s)


def _split_by_script(darija: pd.Series) -> tuple[list[str], list[str]]:
    ar, la = [], []
    for s in darija.fillna("").astype(str).map(_nfkc):
        sc = script_of(s)
        ar.append(s if sc == "arabic" else "")
        la.append(s if sc == "latin" else "")
    return ar, la


def _hf(repo: str, config: str | None = None, split: str | None = None) -> pd.DataFrame:
    from datasets import load_dataset
    kw = {"token": os.environ.get("HF_TOKEN") or None}
    ds = load_dataset(repo, config, **kw) if split is None else load_dataset(repo, config, split=split, **kw)
    if hasattr(ds, "keys"):
        return pd.concat([ds[s].to_pandas() for s in ds.keys()], ignore_index=True)
    return ds.to_pandas()


# ------------------------------------------------------------------------------------------------ loaders
def load_doda10k() -> pd.DataFrame:
    """MBZUAI-Paris/DODa-10K: 10K sentences, Darija in both scripts + English + MSA (gold; test set comes from it)."""
    df = _hf("MBZUAI-Paris/DODa-10K")
    ar = _pick(df, "Darija_arabic", "darija_ar", "darija_arab")
    la = _pick(df, "Darija_latin", "darija_latn", "darija_lat")
    en = _pick(df, "English", "eng")
    msa = _pick(df, "MSA", "arabic")
    log("DODa-10K columns:", list(df.columns), "->", dict(ar=ar, la=la, en=en, msa=msa))
    return _frame(darija_ar=df[ar], darija_latn=df[la] if la else "", en=df[en], msa=df[msa], source="doda10k")


def clone_doda(cache: Path) -> Path:
    """The DODa GitHub repo (CC BY-NC 4.0): 49K human sentences + a 60K-entry lexicon with spelling variants."""
    if use_local() and (LOCAL / "doda-github" / "sentences").exists():
        return LOCAL / "doda-github"
    path = cache / "doda-github"
    if not (path / "sentences").exists():
        cache.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")     # the 230 MB DODa-500K file is fetched separately
        subprocess.run(["git", "clone", "--depth", "1", DODA_GIT, str(path)], check=True, env=env)
    return path


def load_doda_sentences(cache: Path) -> pd.DataFrame:
    df = pd.read_csv(clone_doda(cache) / "sentences" / "sentences.csv", dtype=str).fillna("")
    return _frame(darija_ar=df["darija_ar"], darija_latn=df["darija"], en=df["eng"], source="doda_human")


def load_doda500k(cache: Path, modes=("doda_grounded",), cap: int | None = None) -> pd.DataFrame:
    """DODa-500K synthetic rows (not human-validated). Only the DODa-grounded generation mode by default."""
    f = cache / "doda500k.jsonl"
    if not f.exists() or f.stat().st_size < 10_000_000:
        log("downloading DODa-500K (230 MB) ...")
        urllib.request.urlretrieve(DODA_500K_URL, f)
    rows = [json.loads(l) for l in f.open(encoding="utf-8") if l.strip()]
    df = pd.DataFrame(rows)
    mode = _pick(df, "generation_mode")
    if mode:
        df = df[df[mode].isin(modes)]
    ar = _pick(df, "darija_ar", "darija_arab", "arabic")
    la = _pick(df, "darija_latn", "darija_latin", "arabizi", "darija")
    en = _pick(df, "eng", "english", "en")
    if cap and len(df) > cap:
        df = df.sample(cap, random_state=0)
    return _frame(darija_ar=df[ar] if ar else "", darija_latn=df[la] if la and la != ar else "",
                  en=df[en], source="doda500k_synth")


def load_arabizi_pairs() -> pd.DataFrame:
    """ilias-brh/english-darija-arabizi-sentence-pairs (CC BY-NC-SA 4.0): 280K Arabizi-English pairs."""
    df = _hf("ilias-brh/english-darija-arabizi-sentence-pairs")
    ar, la = _split_by_script(df["darija"])
    return _frame(darija_ar=ar, darija_latn=la, en=df["english"], source="arabizi_pairs")


def load_atlasia() -> pd.DataFrame:
    """atlasia/darija_english (CC BY-NC 4.0): comments, stories and web subsets (the doda subset duplicates DODa)."""
    parts = []
    for cfg in ("comments", "stories", "web_data", "doda"):
        try:
            df = _hf("atlasia/darija_english", cfg)
            ar, la = _split_by_script(df[_pick(df, "darija")])
            en = df[_pick(df, "english", "en")].fillna("").astype(str)
            en = en.str.replace(r"^[^\n]{0,120}(?:translation|English)[^\n]{0,80}:\s*\n+", "", regex=True)   # LLM preamble
            parts.append(_frame(darija_ar=ar, darija_latn=la, en=en, source=f"atlasia_{cfg}"))
        except Exception as e:                                     # noqa: BLE001
            log(f"atlasia/{cfg} skipped: {type(e).__name__}: {str(e)[:120]}")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLS)


def _parallel(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Frame from a parallel table whose column names are not documented: columns are recognised by name, then
    each Darija cell goes to the Arabic or the Latin column by its script."""
    en = _pick(df, "english", "eng", "en")
    msa = next((c for c in df.columns if "msa" in c.lower() or "standard" in c.lower() or c.lower() == "arabic"), None)
    dar = [c for c in df.columns if any(k in c.lower() for k in ("darija", "moroccan", "arabizi", "ary_")) and c not in (en, msa)
           and df[c].map(lambda v: isinstance(v, str)).any()]
    if not dar or not (en or msa):
        raise ValueError(f"columns not recognised: {list(df.columns)}")
    log(f"{source} columns: {list(df.columns)} -> darija={dar[:2]} en={en} msa={msa}")
    ar, la = _split_by_script(df[dar[0]])
    for c in dar[1:2]:
        ar2, la2 = _split_by_script(df[c])
        ar, la = [a or b for a, b in zip(ar, ar2)], [a or b for a, b in zip(la, la2)]
    return _frame(darija_ar=ar, darija_latn=la, en=df[en] if en else "", msa=df[msa] if msa else "", source=source)


# atlasia/darija-english-combined is public and already merges Terjman-v2 580K with three other sources. The two
# original Terjman-v2 sets are gated (accept the conditions, then set HF_TOKEN); shared rows are de-duplicated.
TERJMAN = ("atlasia/darija-english-combined",
           "BounharAbdelaziz/Terjman-v2-English-Darija-Dataset-580K",
           "BounharAbdelaziz/Terjman-v2-English-Morocco-Darija-Dataset-350K")
MULTILINGUAL_22K = "BounharAbdelaziz/Morocco-Darija-Translation-Dataset-Multilingual-22K"
SMALL_SETS = ("AbderrahmanSkiredj1/arabml_darija_english_parallel_dataset", "atlasia/Synthetic-Data-English-Darija")


def load_group(repos, source: str, cap: int | None = None) -> pd.DataFrame:
    """Every reachable dataset of a list, together; one that is missing or gated is skipped with a warning."""
    parts = []
    for repo in repos:
        try:
            parts.append(_parallel(_hf(repo, split="train"), source))   # their test split is TerjamaBench
        except Exception as e:                                     # noqa: BLE001
            log(f"{repo} skipped: {type(e).__name__}: {str(e)[:120]}")
    if not parts:
        raise RuntimeError("no dataset of this group could be loaded (gated ones need HF_TOKEN)")
    df = pd.concat(parts, ignore_index=True).drop_duplicates(["darija_ar", "darija_latn", "en"])
    return df.sample(cap, random_state=0) if cap and len(df) > cap else df


def load_madar(madar_dir: str | None) -> pd.DataFrame:
    """MADAR-26 (licence on request from CAMeL Lab): Rabat and Fes Darija aligned with MSA and English.
    Give the folder with the MADAR.corpus.*.tsv files via --madar-dir."""
    if not madar_dir or not Path(madar_dir).exists():
        raise FileNotFoundError("no --madar-dir given")
    frames = []
    for f in glob.glob(os.path.join(madar_dir, "**", "*.tsv"), recursive=True):
        d = pd.read_csv(f, sep="\t", dtype=str, quoting=csv.QUOTE_NONE).fillna("")
        if {"sentID.BTEC", "lang", "sent"} <= set(d.columns):
            frames.append(d[["sentID.BTEC", "lang", "sent"]])
    d = pd.concat(frames).drop_duplicates(["sentID.BTEC", "lang"])
    wide = d.pivot(index="sentID.BTEC", columns="lang", values="sent").fillna("")
    en = next((c for c in wide.columns if c.upper() in ("EN", "ENG", "ENGLISH")), None)
    out = []
    for city in [c for c in wide.columns if c.upper() in ("RAB", "FES")]:
        out.append(_frame(darija_ar=wide[city], msa=wide.get("MSA", ""), en=wide[en] if en else "",
                          source=f"madar_{city.lower()}"))
    return pd.concat(out, ignore_index=True)


def load_flores(split: str = "devtest") -> pd.DataFrame:
    """FLORES+ (gated, needs HF_TOKEN with access accepted): ary_Arab aligned with English and MSA."""
    frames = {}
    for code in ("ary_Arab", "eng_Latn", "arb_Arab"):
        d = _hf("openlanguagedata/flores_plus", code, split=split)
        frames[code] = d.set_index("id")["text"]
    df = pd.DataFrame(frames).dropna()
    return _frame(darija_ar=df["ary_Arab"], en=df["eng_Latn"], msa=df["arb_Arab"], source=f"flores_{split}")


def load_terjamabench() -> pd.DataFrame:
    """atlasia/TerjamaBench (gated): 850 culturally rich sentences, Darija (both scripts) and English."""
    df = _hf("atlasia/TerjamaBench")
    return _frame(darija_ar=df[_pick(df, "Darija")], darija_latn=df[_pick(df, "Arabizi")],
                  en=df[_pick(df, "English")], source="terjamabench")


# ------------------------------------------------------------------------------------------------ cleaning
def clean(df: pd.DataFrame, max_tokens: int = 80) -> pd.DataFrame:
    df = df.copy()
    for c in ("darija_ar", "darija_latn", "en", "msa"):
        df[c] = df[c].astype(str).map(_nfkc).str.replace(r"\s+", " ", regex=True).str.strip()
    df.loc[~df.darija_ar.str.contains(AR_CHAR), "darija_ar"] = ""        # wrong script in a column -> drop the cell
    df.loc[df.darija_latn.str.contains(AR_CHAR), "darija_latn"] = ""
    df.loc[df.en.str.contains(AR_CHAR), "en"] = ""
    df.loc[~df.msa.str.contains(AR_CHAR), "msa"] = ""
    has_src = (df.darija_ar != "") | (df.darija_latn != "")
    has_tgt = (df.en != "") | (df.msa != "")
    df = df[has_src & has_tgt]

    def ntok(s):
        return len(tokenize(s))

    src_len = np.maximum(df.darija_ar.map(ntok), df.darija_latn.map(ntok))
    en_len = df.en.map(ntok)
    ok = (src_len <= max_tokens) & (en_len <= max_tokens)
    ratio_ok = (en_len == 0) | ((en_len <= 3 * src_len + 4) & (src_len <= 3 * en_len + 4))
    same = (df.en != "") & (df.darija_latn.str.lower() == df.en.str.lower())
    df = df[ok & ratio_ok & ~same]
    key = df.darija_ar.map(normalize) + "|" + df.darija_latn.map(normalize) + "|" + df.en.str.lower() + "|" + df.msa
    return df.loc[~key.duplicated()].reset_index(drop=True)


def remove_leakage(train: pd.DataFrame, evals: list[pd.DataFrame]) -> pd.DataFrame:
    """Drop training rows whose Darija (either script) appears in an evaluation set, or whose English does
    for sentences of 4+ words. DODa-10K was built from DODa, so this matters."""
    def key(s: str) -> str:                                        # punctuation does not make a sentence new
        return " ".join(t for t in tokenize(normalize(s)) if tag(t) != "PUNCT")

    dar, eng = set(), set()
    for e in evals:
        dar |= {key(s) for s in e.darija_ar if s} | {key(s) for s in e.darija_latn if s}
        eng |= {s.lower().strip() for s in e.en if s and len(s.split()) >= 4}
    dar.discard("")                                                # rows without this script are not leaks
    bad = (train.darija_ar.map(key).isin(dar) | train.darija_latn.map(key).isin(dar)
           | train.en.str.lower().str.strip().isin(eng))
    log(f"leakage filter removed {int(bad.sum())} training rows")
    return train[~bad].reset_index(drop=True)


@dataclass
class Corpus:
    train: pd.DataFrame
    valid: pd.DataFrame
    tests: dict[str, pd.DataFrame]
    stats: dict = field(default_factory=dict)


def build_corpus(cache: Path, profile: dict, madar_dir: str | None = None, quick: bool = False) -> Corpus:
    cache.mkdir(parents=True, exist_ok=True)
    loaded, stats = {}, {}

    def attempt(name, fn):
        try:
            df = clean(fn())
            loaded[name] = df
            stats[name] = len(df)
            log(f"{name:16s} {len(df):>8d} rows")
        except Exception as e:                                     # noqa: BLE001
            stats[name] = f"skipped ({type(e).__name__})"
            log(f"{name:16s} skipped: {type(e).__name__}: {str(e)[:200]}")

    attempt("doda10k", lambda: stored("doda10k", load_doda10k))
    if "doda10k" not in loaded:
        raise SystemExit("DODa-10K could not be loaded: data/corpora/ is missing and Hugging Face is not reachable.")
    attempt("doda_human", lambda: load_doda_sentences(cache))
    if profile.get("synthetic", True) and not quick:
        attempt("doda500k_synth", lambda: stored("doda500k", lambda: load_doda500k(cache), profile["synthetic_cap"]))
    if not quick:
        attempt("arabizi_pairs", lambda: stored("arabizi_pairs", load_arabizi_pairs, profile["arabizi_cap"]))
        attempt("atlasia", lambda: stored("atlasia", load_atlasia))
        attempt("terjman_v2", lambda: load_group(TERJMAN, "terjman_v2", profile.get("terjman_cap")))
        attempt("multilingual_22k", lambda: load_group([MULTILINGUAL_22K], "multilingual_22k"))
        attempt("small_sets", lambda: load_group(SMALL_SETS, "small_sets"))
    attempt("madar", lambda: load_madar(madar_dir))

    # Gold split: DODa-10K 80/10/10, seed 42 (only rows with both targets).
    gold = loaded["doda10k"]
    gold = gold[(gold.en != "") & (gold.msa != "")].reset_index(drop=True)
    perm = np.random.RandomState(42).permutation(len(gold))
    n_tr, n_va = int(0.8 * len(gold)), int(0.1 * len(gold))
    tr_gold = gold.iloc[perm[:n_tr]]
    valid = gold.iloc[perm[n_tr:n_tr + n_va]].reset_index(drop=True)
    tests = {"doda10k": gold.iloc[perm[n_tr + n_va:]].reset_index(drop=True)}

    for name, fn in (("flores", load_flores), ("terjamabench", load_terjamabench)):
        try:
            tests[name] = clean(fn())
            log(f"test set {name}: {len(tests[name])}")
        except Exception as e:                                     # noqa: BLE001
            log(f"test set {name} skipped (gated? set HF_TOKEN): {type(e).__name__}: {str(e)[:150]}")

    others = [df for n, df in loaded.items() if n != "doda10k"]
    train = pd.concat([tr_gold, *others], ignore_index=True)
    train = train.drop_duplicates(["darija_ar", "darija_latn", "en", "msa"])     # the same row in two corpora
    train = remove_leakage(train, [valid, *tests.values()])
    if quick:
        valid, tests = valid.head(100), {k: v.head(100) for k, v in tests.items()}
    stats["train_rows"] = len(train)
    stats["train_by_source"] = train.source.value_counts().to_dict()
    log("training rows by source:", stats["train_by_source"])
    return Corpus(train=train, valid=valid, tests=tests, stats=stats)


def save_corpus(c: Corpus, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    c.train.to_parquet(out / "train.parquet")
    c.valid.to_parquet(out / "valid.parquet")
    for k, v in c.tests.items():
        v.to_parquet(out / f"test_{k}.parquet")
    (out / "stats.json").write_text(json.dumps(c.stats, indent=2, default=str))


def load_saved_corpus(out: Path) -> Corpus:
    tests = {p.stem[5:]: pd.read_parquet(p) for p in sorted(out.glob("test_*.parquet"))}
    stats = json.loads((out / "stats.json").read_text()) if (out / "stats.json").exists() else {}
    return Corpus(pd.read_parquet(out / "train.parquet"), pd.read_parquet(out / "valid.parquet"), tests, stats)
