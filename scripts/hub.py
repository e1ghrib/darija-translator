#!/usr/bin/env python3
"""Versions of the trained model on Hugging Face: one repository, one tag (v1, v2, ...) per training.

    python scripts/hub.py push          # upload outputs/ as the next version
    python scripts/hub.py pull [v2]     # put a version (default: the newest) in outputs/
    python scripts/hub.py list

Reads HF_TOKEN and HF_REPO (default: elghrib/darija) from the environment. Normally called by vast.sh.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
MARK = "hub_version"                                              # written once this training is on Hugging Face
# Training data can contain protected corpora: it never leaves the machine.
IGNORE = ["data/*", "cache/*", "checkpoints/*", ".cache/*", MARK]


def versions(api, repo: str) -> list[int]:
    tags = [re.fullmatch(r"v(\d+)", t.name) for t in api.list_repo_refs(repo).tags]
    return sorted(int(m.group(1)) for m in tags if m)


def repo_id(api) -> str:
    name = os.environ.get("HF_REPO") or "elghrib/darija"
    return name if "/" in name else f"{api.whoami()['name']}/{name}"


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


def model_card(version: str, out: Path) -> str:
    return f"""---
license: cc-by-nc-4.0
language: [ary, ar, en]
pipeline_tag: translation
---
# Moroccan Darija -> English / MSA, {version}

NLLB-200 fine-tuned with https://github.com/e1ghrib/nlp (profile `{read(out / 'trained_profile')}`). The model is in
`nllb_finetuned/`. Deploy this version on a GPU server with `bash vast.sh deploy {version}`.

{read(out / 'results.md')}
"""


def push(api, out: Path = OUT) -> str | None:
    if not (out / "nllb_finetuned" / "config.json").exists() or not read(out / "trained_profile"):
        raise SystemExit("[hub] no finished training in outputs/: nothing to upload")
    if read(out / MARK):
        print(f"[hub] this model is already on Hugging Face: {read(out / MARK)}")
        return None
    if read(out / "trained_profile") == "quick" and os.environ.get("HF_UPLOAD") != "force":
        print("[hub] 'quick' test model: not uploaded (HF_UPLOAD=force to upload it anyway)")
        return None
    repo = repo_id(api)
    api.create_repo(repo, private=True, exist_ok=True)
    version = f"v{max(versions(api, repo), default=0) + 1}"
    (out / "README.md").write_text(model_card(version, out), encoding="utf-8")
    print(f"[hub] uploading {repo} {version} ...", flush=True)
    commit = api.upload_folder(repo_id=repo, folder_path=str(out), ignore_patterns=IGNORE, delete_patterns=["nllb_finetuned/*", "predictions/*"],
                               commit_message=version)
    api.create_tag(repo, tag=version, revision=commit.oid)
    (out / MARK).write_text(f"{repo} {version}\n")
    print(f"[hub] uploaded: https://huggingface.co/{repo}/tree/{version}", flush=True)
    return version


def pull(api, version: str | None = None, out: Path = OUT) -> str:
    repo = repo_id(api)
    known = versions(api, repo)
    if not known:
        raise SystemExit(f"[hub] {repo} has no version yet")
    version = version or f"v{known[-1]}"
    if version not in {f"v{n}" for n in known}:
        raise SystemExit(f"[hub] {version} does not exist in {repo}. Available: {', '.join(f'v{n}' for n in known)}")
    if read(out / MARK) == f"{repo} {version}" and (out / "nllb_finetuned" / "config.json").exists():
        print(f"[hub] {version} is already in outputs/")
        return version
    new = out.with_name(out.name + "-download")
    print(f"[hub] downloading {repo} {version} ...", flush=True)
    api.snapshot_download(repo, revision=version, local_dir=str(new))
    (new / MARK).write_text(f"{repo} {version}\n")
    if out.exists():
        if (out / "nllb_finetuned").exists() and not read(out / MARK):    # a model that exists only here: keep it
            kept = out.with_name(f"{out.name}-{time.strftime('%Y%m%d-%H%M%S')}")
            out.rename(kept)
            print(f"[hub] the model that was here had not been uploaded: kept in {kept.name}/")
        else:
            shutil.rmtree(out)
    new.rename(out)
    print(f"[hub] {version} is ready in outputs/")
    return version


def main(argv: list[str]):
    from huggingface_hub import HfApi
    api = HfApi(endpoint=os.environ.get("HF_ENDPOINT"), token=os.environ.get("HF_TOKEN") or None)
    cmd = argv[0] if argv else ""
    if cmd == "push":
        push(api)
    elif cmd == "pull":
        pull(api, argv[1] if len(argv) > 1 and argv[1] else None)
    elif cmd == "list":
        repo = repo_id(api)
        print(repo, *(f"v{n}" for n in versions(api, repo)))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
