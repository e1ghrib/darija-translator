#!/usr/bin/env bash
# Shared by train.sh and upload.sh: asks for the Hugging Face token, starts the run. Works on the code of this
# folder and never changes it. Not meant to be run directly. Options (put them before "bash"):
#   HF_TOKEN=...  HF_REPO=elghrib/darija-translator  and those of scripts/run_steps.sh

set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG="$DIR/run.log"
PID_FILE="$DIR/.run.pid"

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

run_pid() {                      # PID of run_steps.sh if it is still running
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  [ -n "$pid" ] && ps -o args= -p "$pid" 2>/dev/null | grep "run_steps.sh" >/dev/null && echo "$pid"
}

stop_all() {                     # everything run_steps.sh started is in the same process group
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  # app_gradio: demo started by an older version of train.sh, which still holds the GPU
  if [ -n "$pid" ] && ps -eo pgid=,args= | awk -v g="$pid" '$1 == g' | grep -E "run_steps|pipeline.py|app_gradio" >/dev/null; then
    kill -TERM -- "-$pid" 2>/dev/null || true
    sleep 3
    kill -KILL -- "-$pid" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
}

json() { python3 -c "import json,sys; d=json.load(sys.stdin); print($1)" 2>/dev/null || true; }

hf_api() {                       # the token goes through standard input: it does not appear in the process list
  local path="$1"; shift
  printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" \
    | curl -sS --max-time 30 -K - "$@" "${HF_ENDPOINT:-https://huggingface.co}$path"
}

check_token() {                  # check_token write|read. Sets HF_REPO. Codes: 0 good, 1 refused, 2 cannot write
  local me user role code org="" name
  me="$(hf_api /api/whoami-v2 2>/dev/null || true)"
  user="$(printf '%s' "$me" | json 'd["name"]')"
  [ -n "$user" ] || return 1
  role="$(printf '%s' "$me" | json 'd["auth"]["accessToken"]["role"]')"
  name="${HF_REPO:-elghrib/darija-translator}"
  case "$name" in */*) ;; *) name="$user/$name" ;; esac
  export HF_REPO="$name"
  [ "$1" = write ] || return 0
  [ "$role" = "read" ] && return 2
  # Creating the repository now proves the write access before hours of training (409: it already exists).
  [ "${name%%/*}" = "$user" ] || org=", \"organization\": \"${name%%/*}\""
  code="$(hf_api /api/repos/create -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' \
    -d "{\"name\": \"${name#*/}\", \"private\": true$org}" 2>/dev/null || true)"
  case "$code" in 200|201|409) return 0 ;; *) return 2 ;; esac
}

ask_token() {                    # ask_token write|read. Without a valid token: HF_UPLOAD=0
  local status tty=0
  { : < /dev/tty; } 2>/dev/null && tty=1
  while true; do
    if [ -z "${HF_TOKEN:-}" ] && [ "$tty" = 1 ]; then
      say "Hugging Face token (type ${1^}): https://huggingface.co/settings/tokens"
      echo "Paste it and press Enter. Nothing is displayed, this is normal. Enter alone: continue without a token."
      read -rs HF_TOKEN < /dev/tty || true
      HF_TOKEN="$(printf '%s' "${HF_TOKEN:-}" | tr -cd 'A-Za-z0-9_-')"
    fi
    if [ -z "${HF_TOKEN:-}" ]; then
      unset HF_TOKEN
      export HF_UPLOAD=0
      echo "No token: no upload to Hugging Face, and no gated datasets."
      return
    fi
    export HF_TOKEN
    status=0; check_token "$1" || status=$?
    if [ "$status" = 0 ]; then echo "Token accepted."; return; fi
    if [ "$status" = 1 ]; then echo "Token refused, or Hugging Face does not answer."
    else echo "This token cannot write to $HF_REPO: the type must be Write."; fi
    [ "$tty" = 1 ] || die "fix HF_TOKEN, or run again with HF_UPLOAD=0 to train without uploading."
    HF_TOKEN=""
  done
}

need_idle() {                    # nothing is changed under a run in progress
  [ -n "$(run_pid || true)" ] || return 0
  say "A run is already in progress: nothing was changed"
  echo "Follow it: bash train.sh logs"
  echo "Stop it:   bash train.sh stop"
  return 1
}

follow() {                       # ends by itself with the run
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [ -n "$pid" ]; then tail -n "$1" --pid="$pid" -f "$LOG"; else tail -n "$1" "$LOG"; fi
}

launch() {                       # starts run_steps.sh in the background, with the options already exported
  stop_all
  say "Started (log: $LOG)"
  cd "$DIR"
  : > "$LOG"
  setsid nohup bash scripts/run_steps.sh >> "$LOG" 2>&1 </dev/null &
  echo $! > "$PID_FILE"
}
