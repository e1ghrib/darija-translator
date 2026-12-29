"""Fast unit tests (CPU, no downloads): python -m pytest -q"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from darija_mt.data import _frame, _parallel, clean, remove_leakage           # noqa: E402
from darija_mt.evaluate import score                               # noqa: E402
from darija_mt.glossary import Glossary, load_glossary, save_glossary  # noqa: E402
from darija_mt.nllb import build_examples                          # noqa: E402
from darija_mt.text import Transliterator, normalize, script_of, skeleton  # noqa: E402


def test_normalize():
    assert normalize("Bghiiiit  الدّار") == "bghiit الدار"
    assert normalize("إلى", fold_msa=True) == "الي"


def test_script():
    assert script_of("واش عندك الوقت") == "arabic"
    assert script_of("wach 3ndek lw9t") == "latin"


def test_skeleton_matches_spellings():
    assert skeleton("bzaaf") == skeleton("bzaf") == skeleton("bezzaf")


def test_transliterator_lexicon_and_rules():
    t = Transliterator().learn_from_pairs([("bghit nmchi ldar", "بغيت نمشي لدار")])
    assert t("bghit") == "بغيت"
    assert t("bghiit") == "بغيت"                      # spelling matcher
    assert t("3ndek")                                # rules never return empty


def test_glossary_cultural_and_repair(tmp_path):
    g = Glossary.build(None)
    kinds = {n["darija"]: n["kind"] for n in g.annotate("bghit tajine o atay")}
    assert kinds.get("tajine") == "no direct equivalent"
    fixed, rep = g.repair("I ate حريرة yesterday", "en")
    assert "harira" in fixed and rep == ["حريرة"]
    fixed, _ = g.repair("أكلت tajine مع Youssef", "msa")
    assert "طاجين" in fixed and "Youssef" in fixed      # names kept
    assert g.lookup_word("l7mam")[0] is not None       # clitic l- stripped / variant
    save_glossary(g, tmp_path / "g.json")
    g2 = load_glossary(tmp_path / "g.json")
    assert g2.lookup_word("tajine")[0].en == g.lookup_word("tajine")[0].en


def test_clean_and_leakage():
    df = _frame(darija_ar=["واش نتا مغربي؟", "", "abc"], darija_latn=["wach nta mghribi?", "kidayr", ""],
                en=["Are you Moroccan?", "kidayr", "x"], msa=["هل أنت مغربي؟", "", ""], source="t")
    c = clean(df)
    assert len(c) == 1                                # same-as-source and wrong-script rows removed
    test = c.copy()
    assert len(remove_leakage(c, [test])) == 0
    train = _frame(darija_latn=["wach nta mghribi"], en=["Moroccan?"], source="t")   # only the punctuation differs
    assert len(remove_leakage(train, [test])) == 0


def test_build_examples_mix():
    train = _frame(darija_ar=["واش نتا مغربي؟"] * 10, darija_latn=["wach nta mghribi?"] * 10,
                   en=["Are you Moroccan?"] * 10, msa=[""] * 9 + ["هل أنت مغربي؟"], source="doda10k")
    prof = dict(max_examples=1000, gold_upsample=1, msa_min_share=0.3)
    ex = build_examples(train, [{"src": "طاجين", "tgt": "tagine", "lang": "en", "source": "glossary"}], prof)
    assert set(ex.lang) == {"en", "msa"}
    assert (ex.lang == "msa").mean() >= 0.25


def test_score():
    s = score(["I want to go home"], ["I want to go home"], "en")
    assert s["chrF++"] > 99 and s["BLEU"] > 99


def test_parallel_columns_by_name_and_script():
    df = pd.DataFrame({"English": ["hello", "thanks"], "Moroccan Darija": ["السلام", "chokran"], "id": [1, 2]})
    out = _parallel(df, "x")
    assert out.darija_ar.tolist() == ["السلام", ""] and out.darija_latn.tolist() == ["", "chokran"]
    assert out.en.tolist() == ["hello", "thanks"] and set(out.msa) == {""}


def test_multilingual_columns_and_msa_only_rows():
    df = pd.DataFrame({"english": ["", "thanks"], "ary_Arab": ["شكرا بزاف", ""], "ary_Latn": ["", "chokran"],
                       "arabic": ["شكرا جزيلا", ""], "ary_tokens": [2, 1]})
    out = clean(_parallel(df, "x"))
    assert out.msa.tolist() == ["شكرا جزيلا", ""] and out.darija_latn.tolist() == ["", "chokran"]


def test_presentation_forms_are_kept():
    from darija_mt.data import _split_by_script
    ar, la = _split_by_script(pd.Series(["ﺗﺒﺎﺭﻙ ﷲ ﻋﻠﻴﻚ"]))
    out = clean(_frame(darija_ar=ar, darija_latn=la, en=["God bless you"], source="t"))
    assert out.darija_ar.tolist() == ["تبارك الله عليك"]


def test_old_results_of_removed_systems_are_dropped(tmp_path):
    from darija_mt.evaluate import save_results
    row = {"test": "doda10k", "input": "arabic", "target": "en", "n": 993, "chrF++": 58.0, "BLEU": 41.0}
    pd.DataFrame([{"system": s, **row} for s in ("C_nllb_zeroshot", "D_nllb_finetuned", "F_combined")]).to_csv(tmp_path / "results.csv")
    df = save_results([{"system": "D_nllb_finetuned", **row}], tmp_path)
    assert sorted(df.system) == ["C_nllb_zeroshot", "D_nllb_finetuned"]
