#!/usr/bin/env bash
# Train the model: asks a few questions, prepares the data, trains, evaluates, then uploads the model to Hugging Face
# (v1, then v2 at the next training...). Uses the code of this folder as it is:
#
#   git pull && bash train.sh
#
# Enter accepts the answer in brackets. A question is skipped when its option is already given before "bash":
#   PROFILE=quick|fast|standard|best  HF_UPLOAD=0|1  GATED=0|1  LLM=0|1  DMT_DATA=local|hub  MADAR_DIR=/path  (see README.md)
# Without a terminal nothing is asked: these options and the default answers are used.
#
# Also: bash train.sh logs (follow the run) | stop (stop it)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/scripts/common.sh"

# ---------------------------------------------------------------------------- questions: the answer is in ANSWER
ask() {                          # ask "Question" default
  printf '%s [%s]: ' "$1" "$2"
  IFS= read -r ANSWER || { echo; echo "Cancelled: nothing was started."; exit 1; }
  ANSWER="${ANSWER:-$2}"
}

confirm() {                      # confirm "Question" y|n
  while true; do
    ask "$1 (y/n)" "$2"
    case "$ANSWER" in [yY]|[yY][eE][sS]) return 0 ;; [nN]|[nN][oO]) return 1 ;; *) echo "Please answer y or n." ;; esac
  done
}

yes_no() { if [ "$1" = 0 ]; then echo No; else echo Yes; fi; }

ask_profile() {
  echo; echo "Training profile:"
  echo "  1. quick     smoke test on tiny data (any GPU, ~5 min)"
  echo "  2. fast      NLLB 600M (16 GB GPU, ~1 h)"
  echo "  3. standard  NLLB 1.3B (24 GB GPU, ~3-5 h)"
  echo "  4. best      NLLB 3.3B (48-80 GB GPU, ~8-12 h)"
  while true; do
    ask "Choose 1 to 4" 3
    case "$ANSWER" in
      1) PROFILE=quick ;; 2) PROFILE=fast ;; 3) PROFILE=standard ;; 4) PROFILE=best ;;
      *) echo "Please enter a number between 1 and 4."; continue ;;
    esac
    return
  done
}

ask_datasets() {
  if confirm "Download the original corpora instead of using the copies in data/corpora/?" n; then DMT_DATA=hub; fi
  if ! confirm "Include the synthetic DODa-500K sentences?" y; then PIPELINE_ARGS=--no-synthetic; fi
  if confirm "Use the MADAR corpus? (given on request by CAMeL Lab)" n; then
    ask "Folder that contains the MADAR.corpus.*.tsv files" none
    ANSWER="${ANSWER/#\~/$HOME}"
    if [[ "$ANSWER" =~ [[:space:]] ]]; then echo "The path contains spaces, which is not supported: MADAR is not used."
    elif [ -z "$(find -L "$ANSWER" -name '*.tsv' -print -quit 2>/dev/null)" ]; then echo "No .tsv file there: MADAR is not used."
    else MADAR_DIR="$(cd "$ANSWER" && pwd)"; fi
  fi
}

ask_options() {
  [ -n "${PROFILE:-}" ] || ask_profile
  echo
  if [ -z "${HF_UPLOAD:-}" ]; then
    if [ "$PROFILE" = quick ]; then      # "force": a test model is normally not uploaded
      if confirm "Upload this test model to Hugging Face?" n; then HF_UPLOAD=force; else HF_UPLOAD=0; fi
    elif confirm "Upload the model to Hugging Face?" y; then HF_UPLOAD=1; else HF_UPLOAD=0; fi
  fi
  if [ "$PROFILE" != quick ] && [ -z "${GATED:-}" ]; then
    if confirm "Use the gated datasets? (needs a token, see README.md)" y; then GATED=1; else GATED=0; fi
  fi
  if [ -z "${LLM:-}" ]; then
    if confirm "Also evaluate Atlas-Chat-9B? (+20 GB of GPU memory, ~20 min)" n; then LLM=1; else LLM=0; fi
  fi
  if [ "$PROFILE" != quick ] && [ -z "${DMT_DATA:-}${MADAR_DIR:-}${PIPELINE_ARGS:-}" ]; then
    if confirm "Change the other datasets? (default: copies in data/corpora/, synthetic sentences, no MADAR)" n; then ask_datasets; fi
  fi
}

# ---------------------------------------------------------------------------- summary
check_machine() {                # warnings only
  local need=0 disk=80 have free
  case "$PROFILE" in fast) need=16 ;; standard) need=24 ;; best) need=48 disk=100 ;; quick) disk=15 ;; esac
  if ! command -v nvidia-smi >/dev/null; then
    echo "WARNING: no NVIDIA GPU detected on this machine: the training would be extremely slow."
  else
    have="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -n 1 || true)"
    if [[ "$have" =~ ^[0-9]+$ ]] && ((have < need * 950)); then     # a "24 GB" card reports a little less
      echo "WARNING: this profile needs about $need GB of GPU memory, this GPU has $((have / 1024)) GB."
    fi
  fi
  free="$(df -Pk "$DIR" | awk 'NR==2 {print int($4 / 1048576)}')"
  if ((free < disk)); then echo "WARNING: $free GB of free disk; about $disk GB are recommended on a new machine."; fi
}

summary() {
  local out="$DIR/outputs" trained
  say "Summary"
  echo "Profile:         $PROFILE"
  if [ "$HF_UPLOAD" = 0 ]; then echo "Upload:          No"
  else echo "Upload:          https://huggingface.co/${HF_REPO:-elghrib/darija-translator}, as the next version"; fi
  echo "Atlas-Chat-9B:   $(yes_no "$LLM")"
  if [ "$PROFILE" = quick ]; then echo "Datasets:        tiny sample"
  else
    echo "Main corpora:    $(if [ "$DMT_DATA" = hub ]; then echo "downloaded originals"; else echo "copies in data/corpora/"; fi)"
    echo "Gated datasets:  $(yes_no "$GATED")"
    echo "Synthetic data:  $(case "${PIPELINE_ARGS:-}" in *--no-synthetic*) echo No ;; *) echo Yes ;; esac)"
    echo "MADAR:           ${MADAR_DIR:-No}"
  fi
  if [ -f "$out/nllb_finetuned/config.json" ]; then
    trained="$(cat "$out/trained_profile" 2>/dev/null || true)"
    if [ -s "$out/hub_version" ]; then echo "Model here now:  replaced, it is on Hugging Face ($(cat "$out/hub_version"))"
    elif [ "$trained" = quick ]; then echo "Model here now:  replaced, it is a quick test model"
    else echo "Model here now:  never uploaded, so it is moved to outputs-<date>/ first"; fi
  fi
  check_machine
}

# ---------------------------------------------------------------------------- the command
train() {
  local interactive=0
  if [ -t 0 ] && [ -t 1 ]; then interactive=1; fi
  if [ "$interactive" = 1 ]; then ask_options; fi
  PROFILE="${PROFILE:-standard}" HF_UPLOAD="${HF_UPLOAD:-1}" GATED="${GATED:-1}" LLM="${LLM:-0}" DMT_DATA="${DMT_DATA:-local}"
  case "$PROFILE" in quick|fast|standard|best) ;; *) die "unknown PROFILE: $PROFILE (possible: quick, fast, standard, best)" ;; esac
  if [ "$PROFILE" = quick ]; then GATED=0 PIPELINE_ARGS="--quick ${PIPELINE_ARGS:-}"; fi      # the other corpora are not even downloaded

  if [ "$HF_UPLOAD" != 0 ]; then ask_token write
  elif [ "$interactive" = 1 ] && [ "$GATED" = 1 ]; then ask_token read; fi
  if [ -z "${HF_TOKEN:-}" ]; then GATED=0; fi
  unset STEPS                    # an option of run_steps.sh alone: here the whole training runs
  export PROFILE HF_UPLOAD GATED LLM DMT_DATA MADAR_DIR="${MADAR_DIR:-}" PIPELINE_ARGS="${PIPELINE_ARGS:-}"

  summary
  if [ "$interactive" = 1 ]; then
    echo
    confirm "Start the training now?" y || { echo "Cancelled: nothing was started."; return; }
  fi
  launch
  echo "It continues if you close the terminal. Follow it again: bash train.sh logs"
  if [ "$interactive" = 1 ]; then
    echo "Live log (Ctrl+C stops the display, not the training)"
    follow +1
  fi
}

main() {
  case "${1:-}" in
    "") if need_idle; then train; fi ;;
    logs) [ -f "$LOG" ] || die "no run yet"; follow 50 ;;
    stop) stop_all; echo "Stopped." ;;
    *) die "unknown argument: $1 (possible: logs, stop)" ;;
  esac
}

main "$@"; exit
