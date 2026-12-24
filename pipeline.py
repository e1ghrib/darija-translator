#!/usr/bin/env python3
"""Darija into English/Modern Standard Arabic machine translation: the whole pipeline in one command.

    python pipeline.py all                  # prepare data, fine-tune NLLB, evaluate every system
    python pipeline.py all --profile best   # bigger model (NLLB 3.3B), needs a 48-80 GB GPU
    python pipeline.py all --llm            # also evaluate Atlas-Chat-9B (Darija LLM) as system E
    python pipeline.py all --quick          # smoke test in a few minutes

Steps can be run one by one: prepare | train | evaluate. Everything is written to outputs/.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

PROFILES = {
    "quick":    dict(base="facebook/nllb-200-distilled-600M", max_examples=4000, epochs=1, batch_size=8, grad_accum=1,
                     lr=1e-4, max_len=96, synthetic=False, synthetic_cap=0, arabizi_cap=0, s2s_epochs=1, s2s_max_pairs=3000, eval_n=60),
    "fast":     dict(base="facebook/nllb-200-distilled-600M", max_examples=400_000, epochs=2, batch_size=32,
                     grad_accum=1, lr=1e-4, max_len=128, synthetic_cap=60_000, arabizi_cap=200_000, terjman_cap=150_000, s2s_epochs=10),
    "standard": dict(base="facebook/nllb-200-1.3B", max_examples=800_000, epochs=2, batch_size=32, grad_accum=1,
                     lr=1e-4, max_len=128, synthetic_cap=100_000, arabizi_cap=250_000, terjman_cap=350_000, s2s_epochs=15,
                     optim="adafactor"),
    "best":     dict(base="facebook/nllb-200-3.3B", max_examples=1_200_000, epochs=2, batch_size=16, grad_accum=2,
                     lr=5e-5, max_len=128, synthetic_cap=150_000, arabizi_cap=400_000, terjman_cap=None, s2s_epochs=15,
                     optim="adafactor", grad_ckpt=True),
}
DEFAULTS = dict(msa_min_share=0.3, gold_upsample=2, synthetic=True, eval_n=None)


def get_profile(args) -> dict:
    p = {**DEFAULTS, **PROFILES["quick" if args.quick else args.profile]}
    if args.base:
        p["base"] = args.base
    if args.epochs:
        p["epochs"] = args.epochs
    if args.no_synthetic:
        p["synthetic"] = False
    return p


def step_prepare(args, prof, out: Path):
    from darija_mt.data import build_corpus, clone_doda, save_corpus
    from darija_mt.glossary import Glossary, save_glossary
    from darija_mt.text import Transliterator

    cache = out / "cache"
    corpus = build_corpus(cache, prof, madar_dir=args.madar_dir, quick=args.quick)
    save_corpus(corpus, out / "data")

    try:
        doda_dir = clone_doda(cache)
    except Exception as e:                                         # noqa: BLE001
        print("[prepare] DODa GitHub clone failed, lexicon not used:", e)
        doda_dir = None
    glossary = Glossary.build(doda_dir)
    glossary.add_known_words(list(corpus.train.darija_ar) + list(corpus.train.darija_latn))
    save_glossary(glossary, out / "glossary.json")

    tr = Transliterator()
    both = corpus.train[(corpus.train.darija_ar != "") & (corpus.train.darija_latn != "")]
    tr.learn_from_pairs(zip(both.darija_latn, both.darija_ar))
    for e in {id(e): e for e in glossary.index.values()}.values():
        for v in e.variants:
            if e.darija_ar and " " not in v:
                tr.add(v, e.darija_ar, 2)
    tr._rebuild()
    tr.save(out / "transliteration.json")
    print(f"[prepare] transliteration lexicon: {len(tr.best)} words | glossary: {len(glossary.index)} keys")


def _load(out: Path):
    from darija_mt.data import load_saved_corpus
    from darija_mt.glossary import load_glossary
    from darija_mt.text import Transliterator
    return (load_saved_corpus(out / "data"), load_glossary(out / "glossary.json"),
            Transliterator.load(out / "transliteration.json"))


def step_train(args, prof, out: Path):
    from darija_mt.nllb import build_examples, finetune
    corpus, glossary, _ = _load(out)
    ex = build_examples(corpus.train, glossary.training_pairs(), prof)
    t0 = time.time()
    final = finetune(prof["base"], ex, corpus.valid, out, prof)
    for f in ("glossary.json", "transliteration.json"):        # the model folder is self-contained for the app
        shutil.copy(out / f, final / f)
    (final / "training_info.json").write_text(json.dumps(
        {"base": prof["base"], "examples": len(ex), "profile": prof, "minutes": round((time.time() - t0) / 60, 1),
         "data": corpus.stats}, indent=2, default=str))
    shutil.rmtree(out / "checkpoints", ignore_errors=True)
    print(f"[train] saved {final} in {(time.time() - t0) / 60:.1f} min")


def step_evaluate(args, prof, out: Path):
    import torch
    from darija_mt.evaluate import evaluate_system, save_results
    from darija_mt.nllb import NLLBTranslator, device

    corpus, glossary, translit = _load(out)
    tests, pred_dir, rows, n = corpus.tests, out / "predictions", [], prof.get("eval_n")
    systems = set(args.systems.split(",")) if args.systems else None

    def want(name):
        return systems is None or name in systems

    def to_arabic(s):
        from darija_mt.text import script_of
        return s if script_of(s) == "arabic" else translit(s)

    if want("A_tfidf_memory"):
        from darija_mt.baselines import TranslationMemory
        tm = TranslationMemory(corpus.train)
        rows += evaluate_system("A_tfidf_memory", tm.translate, tests, pred_dir, n)
        del tm
    if want("B_seq2seq_gru") and not args.no_seq2seq:
        from darija_mt.baselines import Seq2SeqSystem
        gold = corpus.train[corpus.train.source.isin(["doda10k", "doda_human"])]
        s2s = {t: Seq2SeqSystem(gold, t, device(), epochs=prof["s2s_epochs"], max_pairs=prof.get("s2s_max_pairs", 150_000))
               for t in ("en", "msa")}
        rows += evaluate_system("B_seq2seq_gru", lambda s, t: s2s[t].translate(s), tests, pred_dir, n)
        del s2s
    if want("C_nllb_zeroshot"):
        zs = NLLBTranslator(prof["base"], beams=4, transliterate=to_arabic)
        rows += evaluate_system("C_nllb_zeroshot", zs.translate, tests, pred_dir, n)
        del zs
        torch.cuda.empty_cache()
    ft_dir = out / "nllb_finetuned"
    if ft_dir.exists():
        ft = NLLBTranslator(str(ft_dir), beams=5)
        if want("D_nllb_finetuned"):
            rows += evaluate_system("D_nllb_finetuned", ft.translate, tests, pred_dir, n)
        if want("D+_nllb_ft_glossary"):
            def ft_gloss(sents, tgt):
                return [glossary.repair(h, tgt, translit=translit)[0] for h in ft.translate(sents, tgt)]
            rows += evaluate_system("D+_nllb_ft_glossary", ft_gloss, tests, pred_dir, n)
        del ft
        torch.cuda.empty_cache()
    else:
        print("[evaluate] no fine-tuned model yet: run `python pipeline.py train` first")
    if args.llm and want("E_atlas_chat"):
        try:
            from darija_mt.llm import LLMTranslator
            llm = LLMTranslator(args.llm_model, glossary=glossary)
            rows += evaluate_system("E_atlas_chat", llm.translate, tests, pred_dir, n or 500)
            del llm
        except Exception as e:                                     # noqa: BLE001
            print("[evaluate] LLM skipped:", type(e).__name__, e)
    if want("F_combined") and ft_dir.exists():
        from darija_mt.baselines import TranslationMemory
        from darija_mt.combine import CombinedSystem
        ft = NLLBTranslator(str(ft_dir), beams=5)
        zs = NLLBTranslator(prof["base"], beams=4, transliterate=to_arabic)
        parts = [("D", lambda s, t: ft.translate(s, t, nbest=5), 3.0), ("C", zs.translate, 1.0)]
        comb = CombinedSystem(parts, memory=TranslationMemory(corpus.train), glossary=glossary, translit=translit)
        rows += evaluate_system("F_combined", comb.translate, tests, pred_dir, n)
    if rows:
        save_results(rows, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "train", "evaluate", "all"])
    ap.add_argument("--profile", default=os.environ.get("DMT_PROFILE", "standard"), choices=list(PROFILES))
    ap.add_argument("--quick", action="store_true", help="tiny smoke test")
    ap.add_argument("--base", help="override the NLLB base model")
    ap.add_argument("--epochs", type=float)
    ap.add_argument("--no-synthetic", action="store_true", help="leave out the DODa-500K synthetic sentences")
    ap.add_argument("--no-seq2seq", action="store_true", help="skip baseline B")
    ap.add_argument("--llm", action="store_true", help="also evaluate a Darija LLM (system E)")
    ap.add_argument("--llm-model", default="MBZUAI-Paris/Atlas-Chat-9B")
    ap.add_argument("--systems", help="comma list of systems to evaluate, e.g. D_nllb_finetuned,D+_nllb_ft_glossary")
    ap.add_argument("--madar-dir", help="folder with the MADAR-26 corpus (licence from CAMeL Lab), optional")
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    args = ap.parse_args()
    prof, out = get_profile(args), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("[pipeline] profile:", json.dumps(prof))
    if args.step in ("prepare", "all"):
        step_prepare(args, prof, out)
    if args.step in ("train", "all"):
        step_train(args, prof, out)
    if args.step in ("evaluate", "all"):
        step_evaluate(args, prof, out)


if __name__ == "__main__":
    main()
