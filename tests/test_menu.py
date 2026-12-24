"""menu.sh, driven like a person would: the answers are typed in, and the started scripts are replaced by recorders.

No network, GPU or model. Each test works in its own copy of the scripts, with its own git repository.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
TOKEN = "hf_" + "x" * 34                                           # built here: a real-looking token is refused by the menu
RECORDER = """#!/usr/bin/env bash
{ echo "ARGS=$0 $*"; env; } > "$(dirname "$0")/recorded"
"""


@pytest.fixture
def hub():
    """A fake Hugging Face that knows one token."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            good = self.headers.get("Authorization") == f"Bearer {TOKEN}"
            body = json.dumps({"name": "me", "auth": {"accessToken": {"role": "write"}}} if good else {"error": "no"}).encode()
            self.send_response(200 if good else 401)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


class Project:
    def __init__(self, root: Path, hub: str):
        self.root, home = root / "my project", root / "home"       # any folder name works, spaces included
        home.mkdir()
        self.root.mkdir()
        for f in ("menu.sh", "train.sh", "upload.sh", ".gitignore"):
            shutil.copy(REPO / f, self.root)
        shutil.copytree(REPO / "scripts", self.root / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
        self.env = {"PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}", "HOME": str(home), "HF_ENDPOINT": hub,
                    "no_proxy": "127.0.0.1", "GIT_CONFIG_NOSYSTEM": "1", "LC_ALL": "C.UTF-8"}
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.com")
        self.git("add", "-A")
        self.git("commit", "-qm", "first")

    def git(self, *args, cwd=None) -> str:
        return subprocess.run(["git", *args], cwd=cwd or self.root, env=self.env, check=True, capture_output=True, text=True).stdout.strip()

    def menu(self, *answers, args=(), **env) -> str:
        r = subprocess.run(["bash", "menu.sh", *args], cwd=self.root, env={**self.env, **env}, input="".join(f"{a}\n" for a in answers),
                           capture_output=True, text=True, timeout=60, start_new_session=True)     # no /dev/tty
        assert r.returncode == 0, r.stdout + r.stderr
        assert "unbound variable" not in r.stderr and "command not found" not in r.stderr, r.stderr
        assert TOKEN not in r.stdout + r.stderr
        return r.stdout + r.stderr

    def record(self, *scripts):
        for s in scripts:
            (self.root / s).write_text(RECORDER)

    @property
    def recorded(self) -> dict | None:
        f = self.root / "recorded"
        for _ in range(30):                                        # some are started in the background
            if f.exists() and "\nPATH=" in f.read_text():
                return dict(line.split("=", 1) for line in f.read_text().splitlines() if "=" in line)
            time.sleep(0.1)
        return None

    def model(self, profile="standard", hub_version=""):
        out = self.root / "outputs"
        (out / "nllb_finetuned").mkdir(parents=True)
        (out / "nllb_finetuned" / "config.json").write_text("{}")
        (out / "trained_profile").write_text(profile + "\n")
        if hub_version:
            (out / "hub_version").write_text(hub_version + "\n")


@pytest.fixture
def project(tmp_path, hub):
    return Project(tmp_path, hub)


@pytest.fixture
def online(project, tmp_path):
    """The project with a GitHub remote (a local bare repository) and a colleague's clone."""
    project.git("clone", "-q", "--bare", str(project.root), str(tmp_path / "github.git"))
    project.git("remote", "add", "origin", str(tmp_path / "github.git"))
    project.git("clone", "-q", str(tmp_path / "github.git"), str(tmp_path / "colleague"))
    project.colleague = tmp_path / "colleague"
    return project


def publish(project, name, text):
    (project.colleague / name).write_text(text)
    project.git("add", "-A", cwd=project.colleague)
    project.git("-c", "user.name=C", "-c", "user.email=c@example.com", "commit", "-qm", f"change {name}", cwd=project.colleague)
    project.git("push", "-q", cwd=project.colleague)


# ------------------------------------------------------------------------------------------------ general
def test_every_menu_opens_and_comes_back(project):
    out = project.menu("abc", "99", *(x for m in (4, 5, 6, 7, 8, 9) for x in (m, 0)), 10)
    assert out.count("Please enter a number between 1 and 10.") == 2
    for name in ("MODEL EVALUATION", "MODEL CONFIGURATION", "DATASET CONFIGURATION", "HUGGING FACE",
                 "GITHUB REPOSITORY", "LOGS AND RESULTS"):
        assert f"===== {name} =====" in out
    assert "Goodbye" in out


def test_end_of_input_stops_without_starting_anything(project):
    project.record("train.sh")
    assert "End of input" in project.menu(1, 3, "n", "n", "n", 1)                 # stops at the last confirmation
    assert not (project.root / "recorded").exists()


def test_commands_without_questions(project):
    assert "bash menu.sh status" in project.menu(args=["--help"])
    assert "Model: none" in project.menu(args=["status"])
    assert "No results yet" in project.menu(args=["results"])


# ------------------------------------------------------------------------------------------------ training
@pytest.mark.parametrize("number, profile", [(1, "quick"), (2, "fast"), (3, "standard"), (4, "best")])
def test_profiles(project, number, profile):
    project.record("train.sh")
    answers = ["n", "n", "y"] if profile == "quick" else ["n", "n", "n", 1, "y"]
    project.menu(1, number, *answers, 10)
    e = project.recorded
    assert e["PROFILE"] == profile and e["HF_UPLOAD"] == "0" and e["LLM"] == "0" and e["GATED"] == "0"
    assert e["PIPELINE_ARGS"] == ("--quick" if profile == "quick" else "")
    assert "HF_TOKEN" not in e


def test_all_training_options(project, tmp_path):
    project.record("train.sh")
    (tmp_path / "madar").mkdir()
    (tmp_path / "madar" / "MADAR.corpus.Rabat.tsv").write_text("x")
    # upload, gated, Atlas; then datasets: originals from the Hub, no synthetic data, MADAR; then the token
    out = project.menu(1, 4, "y", "y", "y", 2, 2, "n", "y", tmp_path / "madar", TOKEN, "y", 10)
    e = project.recorded
    assert (e["PROFILE"], e["HF_UPLOAD"], e["LLM"], e["GATED"]) == ("best", "1", "1", "1")
    assert (e["DMT_DATA"], e["PIPELINE_ARGS"], e["MADAR_DIR"]) == ("hub", "--no-synthetic", str(tmp_path / "madar"))
    assert e["HF_TOKEN"] == TOKEN and e["HF_REPO"] == "elghrib/darija"
    assert "HF_TOKEN=(hidden)" in out
    assert TOKEN not in (project.root / ".menu.conf").read_text()


def test_upload_without_gated_data(project):
    project.record("train.sh")
    project.menu(1, 3, "y", "n", "n", 1, "y", 10, HF_TOKEN=TOKEN)
    e = project.recorded
    assert e["HF_TOKEN"] == TOKEN and e["HF_UPLOAD"] == "1" and e["GATED"] == "0"


def test_options_of_the_shell_do_not_leak_into_a_training(project):
    project.record("train.sh")
    project.menu(1, 3, "n", "n", "n", 1, "y", 10, STEPS="evaluate", HF_TOKEN=TOKEN)
    e = project.recorded
    assert not {"STEPS", "HF_TOKEN"} & set(e)


def test_no_confirmation_no_training(project):
    project.record("train.sh")
    project.model()
    project.menu(1, 3, "n", "n", "n", 1, "n", 10)
    assert not (project.root / "recorded").exists() and (project.root / "outputs").exists()


def test_summary_says_what_happens_to_the_model_that_is_here(project):
    project.model("fast")
    assert "it is moved to outputs-<date>/ first" in project.menu(1, 3, "n", "n", "n", 1, "n", 10)
    (project.root / "outputs" / "hub_version").write_text("elghrib/darija v1\n")
    assert "The new one replaces it" in project.menu(1, 3, "n", "n", "n", 1, "n", 10)


def test_wrong_token_is_refused(project):
    project.record("train.sh")
    out = project.menu(1, 3, "y", "n", "n", 1, "hf_wrong", "n", 10)
    assert "Token refused" in out and not (project.root / "recorded").exists()


def test_nothing_starts_during_a_run(project):
    project.record("train.sh")
    run = subprocess.Popen(["bash", "-c", "sleep 30; : run_steps.sh"])
    try:
        (project.root / ".run.pid").write_text(str(run.pid))
        assert "A run is in progress" in project.menu(1, 10)
        assert "A run is in progress" in project.menu(8, 7, 0, 10)
        assert "Nothing was stopped" in project.menu(9, 3, "n", 0, 10) and run.poll() is None
    finally:
        run.kill()


# ------------------------------------------------------------------------------------------------ the real scripts below the menu
def fake_python(project, tmp_path):
    """Replaces python in run_steps.sh: writes down its arguments and whether the token is there."""
    d = tmp_path / "bin"
    d.mkdir()
    (d / "python").write_text(f"""#!/usr/bin/env bash
case "$1" in
  pipeline.py|scripts/model_versions.py) echo "$* token=${{HF_TOKEN:+yes}}" >> calls ;;
  -) exec {sys.executable} "$@" ;;
esac
[ "${{2:-}}" != train ] || {{ mkdir -p outputs/nllb_finetuned; echo new > outputs/nllb_finetuned/config.json; }}
""")
    (d / "python").chmod(0o755)
    project.env["PATH"] = f"{d}:{project.env['PATH']}"


def finished(project) -> list[str]:
    """What the whole run called, once it is over."""
    log = project.root / "run.log"
    for _ in range(100):
        if log.exists() and "== finished" in log.read_text():
            return (project.root / "calls").read_text().splitlines()
        time.sleep(0.1)
    raise AssertionError(log.read_text() if log.exists() else "no log")


def calls(project, last: str) -> list[str]:
    f = project.root / "calls"
    for _ in range(100):
        if f.exists() and last in f.read_text():
            return f.read_text().splitlines()
        time.sleep(0.1)
    raise AssertionError((f.read_text() if f.exists() else "") + (project.root / "run.log").read_text())


def test_training_reaches_the_pipeline(project, tmp_path):
    fake_python(project, tmp_path)
    project.menu(1, 2, "n", "n", "y", 1, "y", 10, HF_TOKEN=TOKEN)          # Atlas-Chat gets the token, the data does not
    assert finished(project) == ["pipeline.py prepare --profile fast --llm token=", "pipeline.py train --profile fast --llm token=yes",
                                     "pipeline.py evaluate --profile fast --llm token=yes"]
    assert (project.root / "outputs" / "trained_profile").read_text() == "fast\n"


def test_evaluation_runs_only_the_evaluation(project, tmp_path):
    fake_python(project, tmp_path)
    project.model("fast", "elghrib/darija v1")
    project.menu(4, 3, "D d+ F", "y", 0, 10)
    args = "--profile fast --systems D_nllb_finetuned,D+_nllb_ft_glossary,F_combined token="
    assert calls(project, "evaluate") == [f"pipeline.py prepare {args}", f"pipeline.py evaluate {args}"]
    assert (project.root / "outputs" / "hub_version").exists()       # the trained model is still the same


def test_evaluation_with_atlas_chat(project, tmp_path):
    fake_python(project, tmp_path)
    project.model()
    (project.root / "outputs" / "data").mkdir()
    (project.root / "outputs" / "data" / "train.parquet").write_text("")
    project.menu(4, 2, "y", 0, 10)
    assert calls(project, "evaluate") == ["pipeline.py evaluate --profile standard --systems A_tfidf_memory,B_seq2seq_gru,C_nllb_zeroshot,"
                                          "D_nllb_finetuned,D+_nllb_ft_glossary,F_combined,E_atlas_chat --llm token="]


# ------------------------------------------------------------------------------------------------ deployment, Hugging Face
def test_deployment_is_the_colab_notebook(project):
    link = "https://colab.research.google.com/github/e1ghrib/darija-translator/blob/main/notebooks/DarijaMT_Deploy_Colab.ipynb"
    project.record("train.sh", "upload.sh")
    out = project.menu(2, 7, 6, 0, 10, HF_TOKEN=TOKEN)              # main menu, then the Hugging Face menu
    assert out.count(link) == 2 and (REPO / "notebooks" / link.rsplit("/", 1)[1]).exists()
    assert not (project.root / "recorded").exists()                # nothing is started on this machine


def test_upload(project):
    project.record("upload.sh")
    assert "nothing to upload" in project.menu(3, 10)
    project.model("standard", "elghrib/darija v1")
    assert "already on Hugging Face" in project.menu(3, 10)
    (project.root / "outputs" / "hub_version").unlink()
    project.menu(7, 3, "me/other", 0, 3, TOKEN, "y", 10)
    assert project.recorded["HF_TOKEN"] == TOKEN and project.recorded["HF_REPO"] == "me/other"


def test_token_is_checked_and_never_shown(project):
    out = project.menu(7, 1, TOKEN, 2, 7, 2, 0, 10)
    assert "Connected to Hugging Face as me (token type: write)" in out and "Token forgotten" in out and "No token entered" in out
    (project.root / "run.log").write_text(f"error with {TOKEN}\n")
    assert "hf_***" in project.menu(9, 1, 2, 0, 10)


def test_settings_are_read_as_text(project):
    (project.root / ".menu.conf").write_text("PROFILE=$(touch hacked)\nBEAMS=7\nREPO=me/other\nHF_TOKEN=x\n")
    out = project.menu(7, 0, 10)
    assert "Destination repository   : me/other" in out and "'PROFILE' ignored" in out and "'BEAMS' ignored" not in out
    assert not (project.root / "hacked").exists()


# ------------------------------------------------------------------------------------------------ results
def test_results(project):
    project.model()
    rows = ["system,test,input,target,n,chrF++,BLEU,sec_per_sent"]
    for s, base in (("C_nllb_zeroshot", 40), ("D_nllb_finetuned", 55)):
        rows += [f"{s},doda10k,{i},{t},993,{base + a + b},{base - 20},0.1" for i, a in (("arabic", 1), ("latin", 0)) for t, b in (("en", 2), ("msa", 0))]
    (project.root / "outputs" / "results.csv").write_text("\n".join(rows) + "\n")
    out = project.menu(4, 4, 5, 6, 0, 10)
    assert "1. D_nllb_finetuned   56.50  35.00" in " ".join(out.split("Leaderboard:")[1].splitlines())
    assert "arabic compared with latin" in out and "+1.0" in out
    assert "en compared with msa" in out and "+2.0" in out


# ------------------------------------------------------------------------------------------------ GitHub
def test_commit_refuses_secrets_models_and_protected_data(project):
    files = {"note.txt": "hello", "secret.py": f"t = '{TOKEN}'", "model.safetensors": "x", "MADAR.corpus.Fes.tsv": "x", "a [b]*.txt": "ok", "ملاحظة.md": "ok"}
    for name, text in files.items():
        (project.root / name).write_text(text)
    project.model()
    out = project.menu(8, 4, "all", "add notes", "y", 0, 10)
    committed = project.git("-c", "core.quotepath=off", "show", "--name-only", "--format=").splitlines()
    assert sorted(committed) == sorted(["note.txt", "a [b]*.txt", "ملاحظة.md"])
    assert out.count("NOT COMMITTED") == 3 and all((project.root / f).exists() for f in files)


def test_commit_of_some_files_and_cancel(project):
    for f in ("a.txt", "b.txt"):
        (project.root / f).write_text(f)
    project.git("add", "b.txt")
    before = project.git("status", "--porcelain")
    project.menu(8, 4, "1", "message", "n", 0, 10)
    project.menu(8, 4, "1", "", 0, 10)
    assert project.git("status", "--porcelain") == before and project.git("rev-list", "--count", "HEAD") == "1"
    project.menu(8, 4, "1", "message", "y", 0, 10)
    assert project.git("show", "--name-only", "--format=") == "a.txt" and (project.root / "b.txt").exists()


def test_backup_contains_new_files_and_changes_nothing(project):
    (project.root / "new.txt").write_text("new")
    (project.root / "train.sh").write_text("changed")
    before = project.git("status", "--porcelain")
    project.menu(8, 3, "y", 0, 10)
    branch = project.git("branch", "--list", "backup/*", "--format=%(refname:short)")
    assert project.git("show", f"{branch}:new.txt") == "new" and project.git("show", f"{branch}:train.sh") == "changed"
    assert project.git("status", "--porcelain") == before and project.git("branch", "--show-current") == "main"


def test_push_only_after_confirmation(online):
    (online.root / "a.txt").write_text("a")
    online.git("add", "-A")
    online.git("commit", "-qm", "a")
    online.menu(8, 5, "n", 0, 10)
    assert online.git("ls-remote", "origin", "main")[:40] != online.git("rev-parse", "HEAD")
    online.menu(8, 5, "y", 0, 10)
    assert online.git("ls-remote", "origin", "main")[:40] == online.git("rev-parse", "HEAD")
    assert "Nothing to push" in online.menu(8, 5, 0, 10)


def test_push_never_forces(online):
    publish(online, "theirs.txt", "x")
    online.git("commit", "-q", "--allow-empty", "-m", "mine")
    assert "run 'git pull' first" in online.menu(8, 5, "y", 0, 10)


def test_push_refuses_a_token_removed_by_a_later_commit(online):
    (online.root / "secret.txt").write_text(TOKEN)
    online.git("add", "-A")
    online.git("commit", "-qm", "oops")
    online.git("rm", "-q", "secret.txt")
    online.git("commit", "-qm", "removed")
    remote = online.git("ls-remote", "origin", "main")
    assert "BLOCKED: secret.txt" in online.menu(8, 5, "y", 0, 10)
    assert online.git("ls-remote", "origin", "main") == remote


def test_branches_and_stash(online):
    online.menu(8, 8, "bad..name", 8, "work", "y", 0, 10)
    assert online.git("branch", "--show-current") == "work"
    (online.root / "wip.txt").write_text("wip")
    online.menu(8, 7, 1, "y", 1, 10)                                # to main, with the changes put aside
    assert online.git("branch", "--show-current") == "main" and not (online.root / "wip.txt").exists()
    online.menu(8, 10, 1, "y", "y", 0, 10)
    assert (online.root / "wip.txt").read_text() == "wip" and online.git("stash", "list") == ""


def test_remote_status_hides_a_password_in_the_address(online):
    assert "0 commit(s) to push, 0 commit(s) to pull" in online.menu(8, 9, 0, 10)
    online.git("remote", "set-url", "origin", "https://user:password@127.0.0.1:1/x.git")
    assert "password" not in online.menu(8, 9, 0, 10)


# ------------------------------------------------------------------------------------------------ train.sh and upload.sh, without the menu
def run_script(project, *args, cwd=None, check=True, **env):
    return subprocess.run(["bash", str(project.root / args[0]), *args[1:]], cwd=cwd or project.root, check=check, capture_output=True, text=True,
                          env={**project.env, "HF_UPLOAD": "0", **env}, timeout=60, start_new_session=True)


def test_train_sh_uses_the_code_that_is_here(online, tmp_path):
    """From any folder, without contacting GitHub: updating is the "git pull" of the person."""
    fake_python(online, tmp_path)
    publish(online, "news.txt", "x")
    (online.root / "mine.txt").write_text("mine")
    head = online.git("rev-parse", "HEAD")
    run_script(online, "train.sh", cwd=tmp_path)
    assert finished(online) == [f"pipeline.py {s} --profile standard token=" for s in ("prepare", "train", "evaluate")]
    assert online.git("rev-parse", "HEAD") == head and not (online.root / "news.txt").exists() and (online.root / "mine.txt").exists()


@pytest.mark.parametrize("profile, hub_version, copies", [("standard", "", 1), ("standard", "elghrib/darija v1", 0), ("quick", "", 0)])
def test_train_sh_always_trains_and_loses_no_model(project, tmp_path, profile, hub_version, copies):
    fake_python(project, tmp_path)
    project.model(profile, hub_version)
    (project.root / "outputs" / "results.md").write_text("old scores")
    (project.root / "outputs" / "glossary.json").write_text("prepared for the new training")
    run_script(project, "train.sh")
    assert "pipeline.py train --profile standard token=" in finished(project)
    out = project.root / "outputs"
    assert (out / "nllb_finetuned" / "config.json").read_text() == "new\n" and (out / "glossary.json").exists()
    assert not (out / "hub_version").exists() and not (out / "results.md").exists()
    kept = list(project.root.glob("outputs-*"))
    assert len(kept) == copies
    for k in kept:
        assert (k / "nllb_finetuned" / "config.json").read_text() == "{}" and (k / "results.md").read_text() == "old scores"
        assert (k / "trained_profile").read_text() == "standard\n"


def test_train_sh_leaves_a_run_in_progress_alone(project):
    run = subprocess.Popen(["bash", "-c", "sleep 30; : run_steps.sh"], start_new_session=True)
    try:
        (project.root / ".run.pid").write_text(str(run.pid))
        assert "déjà en cours" in run_script(project, "train.sh").stdout and run.poll() is None
        run_script(project, "train.sh", "stop")
        assert run.wait(10) != 0
    finally:
        run.kill()


@pytest.mark.parametrize("args", [("train.sh", "update"), ("train.sh", "link"), ("upload.sh", "logs")])
def test_removed_commands_are_refused(project, args):
    r = run_script(project, *args, check=False)
    assert r.returncode != 0 and "argument inconnu" in r.stderr and not (project.root / "run.log").exists()
