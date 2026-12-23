#!/usr/bin/env python3
"""Rebuild data/corpora/ from the original sources (needs Hugging Face and GitHub access):

    python scripts/export_corpora.py

Only corpora whose licence allows redistribution are listed here. Never add the gated ones: accepting their
conditions gives access to you, not the right to publish a copy.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ["DMT_DATA"] = "hub"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from darija_mt import data as d                                    # noqa: E402

MAX_MB = 95                                                       # GitHub refuses files above 100 MB


def save(name: str, df):
    for old in d.LOCAL.glob(f"{name}*.parquet"):
        old.unlink()
    df = d.clean(df)
    n = 1
    while True:
        files = []
        for i in range(n):
            f = d.LOCAL / (f"{name}.parquet" if n == 1 else f"{name}-{i + 1}of{n}.parquet")
            df.iloc[i * len(df) // n:(i + 1) * len(df) // n].to_parquet(f, compression="zstd", compression_level=19, index=False)
            files.append(f)
        if max(f.stat().st_size for f in files) < MAX_MB * 1e6:
            break
        for f in files:
            f.unlink()
        n += 1
    print(f"[export] {name}: {len(df)} rows, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB in {n} file(s)", flush=True)


def main():
    d.LOCAL.mkdir(parents=True, exist_ok=True)
    cache = Path(os.environ.get("DMT_CACHE") or tempfile.mkdtemp())
    src, dst = d.clone_doda(cache), d.LOCAL / "doda-github"
    shutil.rmtree(dst, ignore_errors=True)
    for sub in ("sentences", "semantic categories", "syntactic categories", "x-tra"):
        for f in (src / sub).glob("*.csv"):
            (dst / sub).mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dst / sub / f.name)
    shutil.copy(src / "LICENSE", dst / "LICENSE")
    save("doda10k", d.load_doda10k())
    save("atlasia", d.load_atlasia())
    save("doda500k", d.load_doda500k(cache))
    save("arabizi_pairs", d.load_arabizi_pairs())


if __name__ == "__main__":
    main()
