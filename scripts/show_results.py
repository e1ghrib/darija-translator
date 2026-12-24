#!/usr/bin/env python3
"""Show the scores that pipeline.py wrote in outputs/results.csv, in the terminal. Standard library only.

    python scripts/show_results.py leaderboard|input|target|all [outputs/results.csv]
    python scripts/show_results.py sample outputs/predictions/<file>.csv
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

METRICS = ("chrF++", "BLEU")
MAIN_TEST = "doda10k"


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def table(header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    lines = ["  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, widths)))
             for r in [header, ["-" * w for w in widths], *rows]]
    return "\n".join(lines)


def means(rows: list[dict], *keys: str) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return {g: {m: sum(float(r[m]) for r in rs) / len(rs) for m in METRICS} for g, rs in groups.items()}


def leaderboard(rows: list[dict]) -> str:
    """Same ranking as outputs/leaderboard.json: mean chrF++ on DODa-10K, both scripts and both targets."""
    best = sorted(means([r for r in rows if r["test"] == MAIN_TEST], "system").items(), key=lambda kv: -kv[1]["chrF++"])
    body = [[f"{i}. {s}", f"{m['chrF++']:.2f}", f"{m['BLEU']:.2f}"] for i, ((s,), m) in enumerate(best, 1)]
    return "Leaderboard: mean on the DODa-10K test, both scripts and both targets\n\n" + table(["System", *METRICS], body)


def compare(rows: list[dict], key: str, a: str, b: str) -> str:
    """Two values of a column side by side, on the conditions that both have."""
    other = "target" if key == "input" else "input"
    scores = means(rows, "test", "system", other, key)
    body = []
    for t, s, o in sorted({k[:3] for k in scores}):
        x, y = scores.get((t, s, o, a)), scores.get((t, s, o, b))
        if x and y:
            body.append([s, t, o, *(f"{v[m]:.1f}" for m in METRICS for v in (x, y)), f"{x['chrF++'] - y['chrF++']:+.1f}"])
    if not body:
        return f"No system was scored with both '{a}' and '{b}'."
    header = ["System", "test", other, *(f"{m} {v}" for m in METRICS for v in (a, b)), "chrF++ gap"]
    return f"{key.capitalize()}: {a} compared with {b}\n\n" + table(header, body)


def everything(rows: list[dict]) -> str:
    keys = ["system", "test", "input", "target", "n", *METRICS]
    return table(keys, [[r[k] for k in keys] for r in sorted(rows, key=lambda r: (r["test"], r["input"], r["target"], r["system"]))])


def main(argv: list[str]):
    views = {"leaderboard": leaderboard, "all": everything,
             "input": lambda r: compare(r, "input", "arabic", "latin"), "target": lambda r: compare(r, "target", "en", "msa")}
    if not argv or argv[0] not in (*views, "sample") or (argv[0] == "sample" and len(argv) < 2):
        raise SystemExit(__doc__)
    rows = read(Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parent.parent / "outputs" / "results.csv")
    if argv[0] == "sample":
        for r in rows[:10]:
            print(f"source:      {r['src']}\nreference:   {r['ref']}\ntranslation: {r['hyp']}\n")
    else:
        print(views[argv[0]](rows))


if __name__ == "__main__":
    main(sys.argv[1:])
