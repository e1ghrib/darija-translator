"""Evaluation (Ch. 1, 7): chrF++ (main metric, robust for morphologically rich Arabic) and BLEU with sacreBLEU,
on every available test set, both target languages, and both input scripts."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import sacrebleu

from .text import normalize

SYSTEMS = ("A_tfidf_memory", "B_seq2seq_gru", "C_nllb_zeroshot", "D_nllb_finetuned")


def score(hyps: list[str], refs: list[str], tgt: str) -> dict:
    if tgt == "msa":                                       # fold alef/ya/ta-marbuta variants before scoring MSA
        hyps = [normalize(h, fold_msa=True) for h in hyps]
        refs = [normalize(r, fold_msa=True) for r in refs]
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    return {"chrF++": round(chrf, 2), "BLEU": round(bleu, 2)}


def conditions(df: pd.DataFrame):
    """(condition name, input column) pairs available in a test set."""
    out = []
    if (df.darija_ar != "").mean() > 0.9:
        out.append(("arabic", "darija_ar"))
    if (df.darija_latn != "").mean() > 0.9:
        out.append(("latin", "darija_latn"))
    return out


def evaluate_system(name: str, translate_fn, tests: dict[str, pd.DataFrame], out_dir: Path,
                    max_n: int | None = None) -> list[dict]:
    rows = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for tname, df in tests.items():
        if max_n:
            df = df.head(max_n)
        for cond, col in conditions(df):
            for tgt in ("en", "msa"):
                sub = df[df[tgt] != ""]
                if len(sub) < 20:
                    continue
                t0 = time.time()
                hyps = translate_fn(sub[col].tolist(), tgt)
                secs = time.time() - t0
                s = score(hyps, sub[tgt].tolist(), tgt)
                rows.append({"system": name, "test": tname, "input": cond, "target": tgt, "n": len(sub), **s,
                             "sec_per_sent": round(secs / len(sub), 4)})
                print(f"[eval] {name:22s} {tname:13s} {cond:7s} -> {tgt:3s} n={len(sub):5d} "
                      f"chrF++ {s['chrF++']:6.2f} BLEU {s['BLEU']:6.2f}", flush=True)
                pd.DataFrame({"src": sub[col].tolist(), "ref": sub[tgt].tolist(), "hyp": hyps}).to_csv(
                    out_dir / f"{name}__{tname}__{cond}__{tgt}.csv", index=False)
    return rows


def save_results(rows: list[dict], out: Path):
    df = pd.DataFrame(rows)
    old = out / "results.csv"
    if old.exists():                                       # keep results of systems not re-run this time
        prev = pd.read_csv(old)
        prev = prev[prev.system.isin(SYSTEMS) & ~prev.system.isin(df.system.unique())]
        df = pd.concat([prev, df], ignore_index=True)
    df.to_csv(old, index=False)
    pivot = df.pivot_table(index="system", columns=["test", "input", "target"], values="chrF++")
    try:
        (out / "results.md").write_text(pivot.round(1).to_markdown())
    except ImportError:
        (out / "results.md").write_text(pivot.round(1).to_string())
    main = df[(df.test == "doda10k")].groupby("system")["chrF++"].mean().sort_values(ascending=False)
    (out / "leaderboard.json").write_text(json.dumps(main.round(2).to_dict(), indent=2))
    print("\n[eval] mean chrF++ on DODa-10K test (both scripts, both targets):")
    print(main.round(2).to_string())
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        d = df[df.test == "doda10k"].pivot_table(index="system", columns="target", values="chrF++").sort_values("en")
        ax = d.plot.barh(figsize=(8, 0.6 * len(d) + 1.5))
        ax.set_xlabel("chrF++ (DODa-10K test, mean of Arabic and Latin input)")
        plt.tight_layout()
        plt.savefig(out / "results.png", dpi=130)
        plt.close("all")
    except Exception as e:                                 # noqa: BLE001
        print("[eval] no plot:", e)
    return df
