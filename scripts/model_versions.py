#!/usr/bin/env python3
"""Versions of the trained model on Hugging Face: one repository, one tag (v1, v2, ...) per training.

    python scripts/model_versions.py push          # upload outputs/ as the next version
    python scripts/model_versions.py pull [v2]     # put a version (default: the newest) in outputs/
    python scripts/model_versions.py list

Reads HF_TOKEN and HF_REPO (default: elghrib/darija-translator) from the environment. Normally called by train.sh, upload.sh and the Colab notebook.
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


def adopt_v1(api, repo: str) -> bool:
    """A model uploaded by hand has no tag: it counts as v1. True if there is such a model."""
    if versions(api, repo) or not {"nllb_finetuned/config.json", "config.json"} & set(api.list_repo_files(repo)):
        return False
    try:
        api.create_tag(repo, tag="v1", revision="main")
        print(f"[hub] the model uploaded by hand to {repo} is now v1")
    except Exception as e:                                         # noqa: BLE001  (a Read token is enough to deploy)
        print(f"[hub] the model uploaded by hand is used as v1, but could not be tagged ({type(e).__name__}: Write token needed)")
    return True


def tidy(folder: Path):
    """Same layout for a model whose folder was uploaded alone, at the root of the repository."""
    model = folder / "nllb_finetuned"
    if not (model / "config.json").exists():
        model.mkdir(exist_ok=True)
        for f in list(folder.iterdir()):
            if f.is_file() and f.name not in ("README.md", ".gitattributes"):
                f.rename(model / f.name)
    if not read(folder / "trained_profile"):
        info = read(model / "training_info.json")
        size = {"3.3B": "best", "600M": "fast"}
        (folder / "trained_profile").write_text(next((p for k, p in size.items() if k in info), "standard") + "\n")


def repo_id(api) -> str:
    name = os.environ.get("HF_REPO") or "elghrib/darija-translator"
    return name if "/" in name else f"{api.whoami()['name']}/{name}"


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


def model_card(version: str, out: Path) -> str:
    return f"""---
license: cc-by-nc-4.0
language: [ary, ar, en]
pipeline_tag: translation
---
# Moroccan Darija into English/Modern Standard Arabic, {version}

NLLB-200 fine-tuned with https://github.com/e1ghrib/darija-translator (profile `{read(out / 'trained_profile')}`). The model is in
`nllb_finetuned/`. Deploy it with the [Google Colab notebook](https://colab.research.google.com/github/e1ghrib/darija-translator/blob/main/notebooks/DarijaMT_Deploy_Colab.ipynb):
write `{version}` in `VERSION` (step 3).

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
    adopt_v1(api, repo)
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
    manual = adopt_v1(api, repo)
    known = versions(api, repo) or ([1] if manual else [])
    if not known:
        raise SystemExit(f"[hub] {repo} contains no model yet")
    version = version or f"v{known[-1]}"
    if version not in {f"v{n}" for n in known}:
        raise SystemExit(f"[hub] {version} does not exist in {repo}. Available: {', '.join(f'v{n}' for n in known)}")
    if read(out / MARK) == f"{repo} {version}" and (out / "nllb_finetuned" / "config.json").exists():
        print(f"[hub] {version} is already in outputs/")
        return version
    new = out.with_name(out.name + "-download")
    print(f"[hub] downloading {repo} {version} ...", flush=True)
    api.snapshot_download(repo, revision="main" if manual else version, local_dir=str(new), ignore_patterns=IGNORE)
    tidy(new)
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
