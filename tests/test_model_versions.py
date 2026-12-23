"""Versioned upload / download, with a fake Hugging Face API that checks the real method signatures."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import create_autospec

import pytest
from huggingface_hub import HfApi

spec = importlib.util.spec_from_file_location("model_versions", Path(__file__).resolve().parent.parent / "scripts" / "model_versions.py")
hub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hub)


@pytest.fixture
def api(monkeypatch):
    monkeypatch.delenv("HF_REPO", raising=False)
    monkeypatch.delenv("HF_UPLOAD", raising=False)
    a, tags = create_autospec(HfApi, instance=True), []
    a.whoami.return_value = {"name": "me"}
    a.list_repo_refs.side_effect = lambda repo: NS(tags=[NS(name=t) for t in tags])
    a.create_tag.side_effect = lambda repo, *, tag, revision: tags.append(tag)
    a.list_repo_files.return_value = []
    a.upload_folder.return_value = NS(oid="abc")

    def download(repo, *, revision, local_dir, ignore_patterns):
        trained(Path(local_dir), text=revision)
    a.snapshot_download.side_effect = download
    a.tags = tags
    return a


def trained(out: Path, profile="standard", text="local"):
    (out / "nllb_finetuned").mkdir(parents=True)
    (out / "nllb_finetuned" / "config.json").write_text(text)
    (out / "trained_profile").write_text(profile)
    return out


def test_versions_increase_and_same_model_is_sent_once(api, tmp_path):
    out = trained(tmp_path / "outputs")
    assert hub.push(api, out) == "v1"
    assert hub.push(api, out) is None and api.tags == ["v1"]
    (out / hub.MARK).unlink()                                      # what a new training does
    api.tags += ["v9", "note"]
    assert hub.push(api, out) == "v10"                             # numeric order, other tags ignored
    kw = api.upload_folder.call_args.kwargs
    assert "data/*" in kw["ignore_patterns"] and api.create_repo.call_args.kwargs["private"] is True


def test_quick_and_unfinished_models_are_not_uploaded(api, tmp_path):
    assert hub.push(api, trained(tmp_path / "a", "quick")) is None
    with pytest.raises(SystemExit):
        hub.push(api, tmp_path / "missing")
    assert not api.upload_folder.called


def test_failed_tag_can_be_retried(api, tmp_path):
    out, ok = trained(tmp_path / "outputs"), api.create_tag.side_effect
    api.create_tag.side_effect = OSError("network")
    with pytest.raises(OSError):
        hub.push(api, out)
    api.create_tag.side_effect = ok
    assert hub.push(api, out) == "v1"


def test_pull_latest_or_chosen_and_keep_local_only_model(api, tmp_path):
    api.tags += ["v1", "v2"]
    out = trained(tmp_path / "outputs")
    assert hub.pull(api, None, out) == "v2"
    assert (out / "nllb_finetuned" / "config.json").read_text() == "v2"
    kept = [p for p in tmp_path.iterdir() if p.name.startswith("outputs-")]
    assert len(kept) == 1 and (kept[0] / "nllb_finetuned" / "config.json").read_text() == "local"
    assert hub.pull(api, "v1", out) == "v1"
    assert len(list(tmp_path.iterdir())) == 2                      # v2 is online, so it is simply replaced
    with pytest.raises(SystemExit):
        hub.pull(api, "v7", out)


def test_model_uploaded_by_hand_is_v1(api, tmp_path):
    api.list_repo_files.return_value = ["nllb_finetuned/config.json"]
    assert hub.push(api, trained(tmp_path / "outputs")) == "v2" and api.tags == ["v1", "v2"]


def test_flat_upload_by_hand_with_a_read_token(api, tmp_path):
    api.list_repo_files.return_value = ["config.json"]
    api.create_tag.side_effect = PermissionError("read only")

    def flat(repo, *, revision, local_dir, ignore_patterns):
        assert revision == "main"
        Path(local_dir).mkdir()
        (Path(local_dir) / "config.json").write_text("flat")
        (Path(local_dir) / "training_info.json").write_text('{"base": "facebook/nllb-200-1.3B"}')
    api.snapshot_download.side_effect = flat
    out = tmp_path / "outputs"
    assert hub.pull(api, None, out) == "v1"
    assert (out / "nllb_finetuned" / "config.json").read_text() == "flat"
    assert hub.read(out / "trained_profile") == "standard"
