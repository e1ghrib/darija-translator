"""train.sh and upload.sh, used like a person would: in a terminal, with the answers typed in. No network, GPU or model."""
import json
import os
import pty
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
TOKEN, READ_TOKEN = "hf_" + "x" * 34, "hf_" + "r" * 34
STEPS = ("prepare", "train", "evaluate")


@pytest.fixture
def hub():
    """A fake Hugging Face that knows a Write token and a Read token."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            role = {f"Bearer {TOKEN}": "write", f"Bearer {READ_TOKEN}": "read"}.get(self.headers.get("Authorization"))
            self.answer(200 if role else 401, {"name": "me", "auth": {"accessToken": {"role": role}}} if role else {})

        def do_POST(self):                                         # create the repository: it already exists
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.answer(409, {})

        def answer(self, code, body):
            self.send_response(code)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *args):
            pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


class Project:
    def __init__(self, tmp: Path, hub: str):
        self.root, bin_ = tmp / "my project", tmp / "bin"          # any folder name works, spaces included
        self.root.mkdir()
        bin_.mkdir()
        for f in ("train.sh", "upload.sh"):
            shutil.copy(REPO / f, self.root)
        shutil.copytree(REPO / "scripts", self.root / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
        # Replaces python in run_steps.sh: writes down its arguments, the data options and whether the token is there.
        (bin_ / "python").write_text("""#!/usr/bin/env bash
case "$1" in
  pipeline.py|scripts/model_versions.py) echo "$* | data=$DMT_DATA token=${HF_TOKEN:+yes}" | tr -s ' ' >> calls ;;
esac
[ "${2:-}" != train ] || { mkdir -p outputs/nllb_finetuned; echo new > outputs/nllb_finetuned/config.json; }
""")
        (bin_ / "python").chmod(0o755)
        self.env = {"PATH": f"{bin_}:{Path(sys.executable).parent}:{os.environ['PATH']}", "HOME": str(tmp), "HF_ENDPOINT": hub,
                    "no_proxy": "127.0.0.1", "LC_ALL": "C.UTF-8", "TERM": "dumb"}

    def script(self, *args, cwd=None, check=True, **env):
        """Without a terminal."""
        return subprocess.run(["bash", str(self.root / args[0]), *args[1:]], cwd=cwd or self.root, env={**self.env, **env}, check=check,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, start_new_session=True)

    def terminal(self, *answers, **env) -> str:
        """In a real terminal: each answer is typed when a question is displayed."""
        pid, fd = pty.fork()
        if pid == 0:
            os.chdir(self.root)
            os.execvpe("bash", ["bash", "train.sh"], {**self.env, **env})
        shown, seen, todo, limit = b"", 0, list(answers), time.time() + 30
        try:
            while time.time() < limit:
                try:
                    data = os.read(fd, 4096)
                except OSError:                                    # the script has ended
                    break
                if not data:
                    break
                shown += data
                if shown[seen:].endswith(b"]: ") or b"without a token.\r\n" in shown[seen:]:
                    assert todo, f"unexpected question: {shown[seen:].decode()}"
                    seen = len(shown)
                    os.write(fd, f"{todo.pop(0)}\n".encode())
            else:
                raise AssertionError("still running: " + shown.decode())
        finally:
            os.close(fd)
            os.waitpid(pid, 0)
        assert not todo, f"answers never asked for: {todo}\n{shown.decode()}"
        assert b"unbound variable" not in shown and b"command not found" not in shown and TOKEN.encode() not in shown
        return shown.decode().replace("\r\n", "\n")

    def finished(self) -> list[str]:
        """What the whole run called, once it is over."""
        log = self.root / "run.log"
        for _ in range(100):
            if log.exists() and "== finished" in log.read_text():
                return (self.root / "calls").read_text().splitlines()
            time.sleep(0.1)
        raise AssertionError(log.read_text() if log.exists() else "no log")

    @property
    def started(self) -> bool:
        return (self.root / "run.log").exists()

    def model(self, profile="standard", hub_version=""):
        out = self.root / "outputs"
        (out / "nllb_finetuned").mkdir(parents=True)
        (out / "nllb_finetuned" / "config.json").write_text("{}")
        (out / "trained_profile").write_text(profile + "\n")
        if hub_version:
            (out / "hub_version").write_text(hub_version + "\n")


@pytest.fixture
def project(tmp_path, hub):
    (tmp_path / "madar").mkdir()
    (tmp_path / "madar" / "MADAR.corpus.Rabat.tsv").write_text("x")
    (tmp_path / "project").mkdir()
    return Project(tmp_path / "project", hub)


def pipeline(args, data="local", tokens=("yes",) * 3):
    return [f"pipeline.py {s} --profile {args} | data={data} token={t}" for s, t in zip(STEPS, tokens)]


# ------------------------------------------------------------------------------------------------ in a terminal
def test_enter_everywhere_is_the_standard_training(project):
    out = project.terminal("", "", "", "", "", TOKEN, "")          # profile, upload, gated, Atlas, datasets, token, start
    assert project.finished() == [*pipeline("standard"), "scripts/model_versions.py push | data=local token=yes"]
    assert "== finished" in out                                    # the live log is shown and ends with the run


def test_all_options(project, tmp_path):
    out = project.terminal(4, "y", "y", "y", "y", "y", "n", "y", tmp_path / "madar", TOKEN, "y")
    args = f"best --no-synthetic --llm --madar-dir {tmp_path / 'madar'}"
    assert project.finished()[:3] == pipeline(args, "hub")
    assert "Synthetic data:  No" in out and "Main corpora:    downloaded originals" in out


def test_quick_uses_tiny_data_and_asks_less(project):
    project.terminal(1, "", "", "y")                               # profile, upload, Atlas, start: no token
    assert project.finished() == pipeline("quick --quick", tokens=("", "", ""))


def test_no_upload_and_gated_data_needs_only_a_read_token(project):
    project.terminal(3, "n", "y", "n", "n", READ_TOKEN, "y")
    assert project.finished() == pipeline("standard")              # and nothing is uploaded


def test_upload_without_gated_data(project):
    project.terminal(2, "y", "n", "n", "n", TOKEN, "y")
    assert project.finished()[:3] == pipeline("fast", tokens=("", "yes", "yes"))


def test_without_a_token_nothing_is_uploaded(project):
    out = project.terminal(3, "y", "y", "n", "n", "", "y")
    assert "Upload:          No" in out and "Gated datasets:  No" in out
    assert project.finished() == pipeline("standard", tokens=("", "", ""))


def test_wrong_answers_are_asked_again(project):
    out = project.terminal("9", "abc", 3, "maybe", "y", "n", "n", "n", "hf_wrong", READ_TOKEN, TOKEN, "n")
    assert out.count("between 1 and 4") == 2 and "Please answer y or n" in out
    assert "Token refused" in out and "must be Write" in out
    assert "nothing was started" in out and not project.started


def test_given_options_are_not_asked(project):
    project.terminal("n", "y", PROFILE="fast", HF_UPLOAD="0", GATED="0", LLM="0")       # datasets, start
    assert project.finished() == pipeline("fast", tokens=("", "", ""))


def test_summary_says_what_happens_to_the_model_that_is_here(project):
    options = dict(PROFILE="fast", HF_UPLOAD="0", GATED="0", LLM="0", DMT_DATA="local")
    project.model()
    assert "moved to outputs-<date>/ first" in project.terminal("n", **options)
    (project.root / "outputs" / "hub_version").write_text("elghrib/darija-translator v1\n")
    assert "it is on Hugging Face (elghrib/darija-translator v1)" in project.terminal("n", **options)
    assert not project.started and (project.root / "outputs" / "nllb_finetuned").exists()


# ------------------------------------------------------------------------------------------------ without a terminal
def test_without_a_terminal_nothing_is_asked(project, tmp_path):
    project.script("train.sh", cwd=tmp_path, STEPS="evaluate")     # from any folder; no token, so no upload
    assert project.finished() == pipeline("standard", tokens=("", "", ""))


def test_variables_without_a_terminal(project):
    r = project.script("train.sh", PROFILE="best", LLM="1", GATED="0", DMT_DATA="hub", HF_TOKEN=TOKEN)
    assert project.finished() == [*pipeline("best --llm", "hub", ("", "yes", "yes")), "scripts/model_versions.py push | data=hub token=yes"]
    assert TOKEN not in r.stdout + r.stderr + (project.root / "run.log").read_text()


@pytest.mark.parametrize("env", [{"PROFILE": "big"}, {"HF_TOKEN": "hf_wrong"}])
def test_bad_variables_start_nothing(project, env):
    r = project.script("train.sh", check=False, **env)
    assert r.returncode != 0 and "ERROR" in r.stderr and not project.started


@pytest.mark.parametrize("profile, hub_version, copies", [("standard", "", 1), ("standard", "elghrib/darija-translator v1", 0), ("quick", "", 0)])
def test_always_trains_and_loses_no_model(project, profile, hub_version, copies):
    project.model(profile, hub_version)
    (project.root / "outputs" / "results.md").write_text("old scores")
    (project.root / "outputs" / "glossary.json").write_text("prepared for the new training")
    project.script("train.sh")
    assert len(project.finished()) == 3
    out = project.root / "outputs"
    assert (out / "nllb_finetuned" / "config.json").read_text() == "new\n" and (out / "glossary.json").exists()
    assert not (out / "hub_version").exists() and not (out / "results.md").exists()
    kept = list(project.root.glob("outputs-*"))
    assert len(kept) == copies
    for k in kept:
        assert (k / "nllb_finetuned" / "config.json").read_text() == "{}" and (k / "results.md").read_text() == "old scores"
        assert (k / "trained_profile").read_text() == "standard\n"


def test_a_run_in_progress_is_left_alone(project):
    run = subprocess.Popen(["bash", "-c", "sleep 30; : run_steps.sh"], start_new_session=True)
    try:
        (project.root / ".run.pid").write_text(str(run.pid))
        assert "already in progress" in project.script("train.sh").stdout
        assert "already in progress" in project.terminal()
        assert "already in progress" in project.script("upload.sh", HF_TOKEN=TOKEN).stdout and run.poll() is None
        project.script("train.sh", "stop")
        assert run.wait(10) != 0
    finally:
        run.kill()


def test_upload_sh(project):
    assert project.script("upload.sh", check=False).returncode != 0                     # no token
    project.script("upload.sh", HF_TOKEN=TOKEN)
    assert (project.root / "calls").read_text() == "scripts/model_versions.py push | data= token=yes\n"


@pytest.mark.parametrize("args", [("train.sh", "update"), ("upload.sh", "logs")])
def test_unknown_arguments_are_refused(project, args):
    r = project.script(*args, check=False)
    assert r.returncode != 0 and "unknown argument" in r.stderr and not project.started
