#!/usr/bin/env bash
# Terminal helpers of menu.sh: questions, menus, and the way the project's scripts are started.
# Every question puts its answer in ANSWER. At the end of the input (no terminal), the menu stops without doing anything.

ANSWER=""

leave() { echo; echo "Goodbye."; exit 0; }
clear_screen() { if [ -t 1 ]; then clear 2>/dev/null || true; fi; }
title() { printf '\n========== %s ==========\n\n' "$1"; }
warn() { printf 'WARNING: %s\n' "$*"; }
fail() { printf 'ERROR: %s\n' "$*"; return 1; }

read_answer() {                  # $1 = text shown before the cursor
  printf '%s' "$1"
  if ! IFS= read -r ANSWER && [ -z "$ANSWER" ]; then
    printf '\nEnd of input: nothing more is done.\n'
    exit 0
  fi
  [ -t 0 ] || echo
  ANSWER="${ANSWER%$'\r'}"
  ANSWER="${ANSWER#"${ANSWER%%[![:space:]]*}"}"
  ANSWER="${ANSWER%"${ANSWER##*[![:space:]]}"}"
}

ask() {                          # ask "Question" [default]
  read_answer "$1${2:+ [$2]}: "
  ANSWER="${ANSWER:-${2:-}}"
}

confirm() {                      # confirm "Question" [y|n]: true for yes. Without a default, Enter means no.
  local default="${2:-n}" hint="y/N"
  [ "$default" = y ] && hint="Y/n"
  while true; do
    read_answer "$1 [$hint]: "
    case "${ANSWER:-$default}" in
      [yY]|[yY][eE][sS]) return 0 ;;
      [nN]|[nN][oO]) return 1 ;;
      *) echo "Please answer y or n." ;;
    esac
  done
}

choose() {                       # choose MIN MAX [default]
  while true; do
    ask "Choose an option" "${3:-}"
    if [[ "$ANSWER" =~ ^[0-9]{1,4}$ ]] && ((10#$ANSWER >= $1 && 10#$ANSWER <= $2)); then
      ANSWER=$((10#$ANSWER))
      return
    fi
    echo "Please enter a number between $1 and $2."
  done
}

menu() {                         # menu "TITLE" "first option" "second option" ...: 0 goes back
  local i=1 item
  title "$1"; shift
  for item in "$@"; do printf '%2d. %s\n' "$i" "$item"; i=$((i + 1)); done
  printf ' 0. Back\n\n'
  choose 0 $#
}

pause() { if [ -t 0 ]; then echo; read_answer "Press Enter to continue..."; fi; }
yes_no() { if [ "$1" = 1 ]; then echo Yes; else echo No; fi; }
hide_secrets() { sed -u -E 's/hf_[A-Za-z0-9]{8,}/hf_***/g'; }

# ---------------------------------------------------------------------------- starting the project's scripts
# RUN_ENV holds the options (NAME=value) chosen in the menus; PASS_TOKEN=1 also gives the Hugging Face token.
RUN_ENV=()
PASS_TOKEN=0

show_command() {                 # the same thing without the menu
  local kv out=""
  for kv in "${RUN_ENV[@]}"; do
    [ -n "${kv#*=}" ] && out+="${kv%%=*}=$(printf '%q' "${kv#*=}") "
  done
  [ "$PASS_TOKEN" = 1 ] && out+="HF_TOKEN=(hidden) "
  echo "Equivalent command: $out$*"
}

in_project() {                   # runs "$@" with the options; the token goes through the environment, never the arguments
  (
    cd "$ROOT" || exit 1
    unset DEPLOY STEPS RESTART
    for kv in "${RUN_ENV[@]}"; do export "${kv?}"; done
    if [ "$PASS_TOKEN" = 1 ]; then export HF_TOKEN; else unset HF_TOKEN; fi
    "$@"
  ) </dev/null
}

# VAST_FETCHED=1: use the code that is here. Without it train.sh first replaces it with the main branch of GitHub;
# in the menu, updating is a separate choice (Update Project). The pipe keeps train.sh from following the log forever.
run_script() { in_project env VAST_FETCHED=1 bash "$@" 2>&1 | cat; }

start_steps() {                  # start_steps "prepare evaluate": only these steps, in the background
  RUN_ENV+=("STEPS=$1")
  in_project launch
}

need_idle() {                    # nothing is changed under a run in progress
  [ -z "$(run_pid)" ] && return 0
  echo "A run is in progress. Follow it in 'Logs and Results', or stop it in 'Demo Management'."
  return 1
}

after_launch() {
  if [ -z "$(run_pid)" ]; then
    sleep 1
    if [ -z "$(run_pid)" ]; then
      echo; echo "The run is not active any more. End of the log:"; tail -n 15 "$LOG" 2>/dev/null | hide_secrets
      return
    fi
  fi
  echo; echo "Running in the background: it continues if you close the menu or the terminal."
  if [ -t 1 ] && confirm "Follow the log now?" y; then follow_log "$LOG"; fi
}

follow_log() {
  [ -s "$1" ] || { echo "No log yet: $1"; return; }
  if [ -t 1 ]; then
    echo "Ctrl+C goes back to the menu; the run continues."
    trap ':' INT
    tail -n 50 -f "$1" | hide_secrets
    trap - INT
    echo
  else
    tail -n 50 "$1" | hide_secrets
  fi
}
