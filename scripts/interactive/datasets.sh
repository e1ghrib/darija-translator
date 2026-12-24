#!/usr/bin/env bash
# Which corpora the training uses. Each choice is an option that already exists:
#   DMT_DATA=hub, GATED=0 (run without the token), MADAR_DIR=..., pipeline.py --no-synthetic

data_args() {                    # options of pipeline.py; $1 = profile
  if [ "$1" = quick ]; then echo "--quick"         # tiny data: the other corpora are not even downloaded
  elif [ "$S_SYNTHETIC" != 1 ]; then echo "--no-synthetic"; fi
}

data_env() {                     # adds the dataset choices to RUN_ENV; $1 = profile, $2 = other options of pipeline.py
  local args gated="$S_GATED"
  args="$(data_args "$1")"
  [ "$1" = quick ] && gated=0
  RUN_ENV+=("DMT_DATA=$S_DATA" "GATED=$gated" "MADAR_DIR=$S_MADAR" "PIPELINE_ARGS=$args${args:+${2:+ }}${2:-}")
}

data_text() {
  if [ "$S_DATA" = hub ]; then echo "  main corpora : originals downloaded from Hugging Face / GitHub"
  else echo "  main corpora : copies stored in data/corpora/"; fi
  echo "  other public : downloaded when reachable (atlasia combined, arabml)"
  echo "  gated        : $(yes_no "$S_GATED")$([ "$S_GATED" = 1 ] && [ -z "${HF_TOKEN:-}" ] && echo " (no token entered yet: they would be skipped)")"
  echo "  synthetic    : $(yes_no "$S_SYNTHETIC") (DODa-500K)"
  echo "  MADAR        : ${S_MADAR:-No}"
}

choose_madar() {
  echo "MADAR-26 is given on request by CAMeL Lab. Folder that contains the MADAR.corpus.*.tsv files:"
  ask "Path (none: do not use MADAR)" "${S_MADAR:-none}"
  if [ "$ANSWER" = none ]; then S_MADAR=""; echo "MADAR is not used."; return; fi
  ANSWER="${ANSWER/#\~/$HOME}"
  if [ ! -d "$ANSWER" ]; then echo "This folder does not exist: unchanged."
  elif [ -z "$(find -L "$ANSWER" -name '*.tsv' -print -quit 2>/dev/null)" ]; then echo "No .tsv file in this folder: unchanged."
  else
    ANSWER="$(cd "$ANSWER" && pwd)"
    set_setting MADAR "$ANSWER" || echo "The path contains spaces, which the training script does not accept: rename the folder."
  fi
}

customise_data() {
  printf '\n1. Local: copies stored in data/corpora/ (default)\n2. Hugging Face: download the originals\n\n'
  choose 1 2 "$([ "$S_DATA" = hub ] && echo 2 || echo 1)"
  if [ "$ANSWER" = 2 ]; then S_DATA=hub; else S_DATA=local; fi
  if confirm "Include the synthetic DODa-500K sentences?" "$([ "$S_SYNTHETIC" = 1 ] && echo y || echo n)"; then S_SYNTHETIC=1; else S_SYNTHETIC=0; fi
  if confirm "Use the optional MADAR corpus?" "$([ -n "$S_MADAR" ] && echo y || echo n)"; then choose_madar; else S_MADAR=""; fi
}

prepare_data() {
  title "DATASET PREPARATION AND CLEANING"
  need_idle || return
  choose_profile; local profile="$ANSWER"
  [ -n "$profile" ] || return
  RUN_ENV=("PROFILE=$profile" "LLM=0") PASS_TOKEN=0
  data_env "$profile"
  [ "$S_GATED" = 1 ] && [ -n "${HF_TOKEN:-}" ] && PASS_TOKEN=1
  echo; echo "Datasets:"; data_text
  echo
  echo "This installs the Python packages, downloads the datasets that are not stored here (up to several GB), then"
  echo "cleans, de-duplicates and splits them. It replaces outputs/data/ and the glossary; the trained model is not touched."
  echo "A training prepares its data by itself: this is only useful to look at the data, or before an evaluation."
  [ -z "$(demo_pids)" ] || echo "The demo that is online will be stopped."
  show_command STEPS=prepare bash scripts/run_steps.sh
  confirm "Start the download and preparation?" || { echo "Cancelled."; return; }
  start_steps prepare
  after_launch
}

show_data() {
  title "DATASETS ON THIS MACHINE"
  echo "Stored in the repository (data/corpora/):"
  du -sh "$ROOT"/data/corpora/*.parquet "$ROOT"/data/corpora/doda-github 2>/dev/null | sed "s#$ROOT/data/corpora/##; s/^/  /"
  echo
  if [ ! -f "$ROOT/outputs/data/stats.json" ]; then echo "No prepared data yet."; return; fi
  echo "Prepared data (outputs/data/), rows after cleaning:"
  "$PY" - "$ROOT/outputs/data/stats.json" <<'PYTHON'
import json, sys
stats = json.load(open(sys.argv[1], encoding="utf-8"))
for name, value in stats.items():
    if name != "train_by_source":
        print(f"  {name:18s} {value}")
print("Training rows by source:")
for name, value in stats.get("train_by_source", {}).items():
    print(f"  {name:18s} {value}")
PYTHON
}

gated_help() {
  echo "The gated datasets need a token, and their conditions accepted once with the same account on:"
  echo "  training:   https://huggingface.co/datasets/BounharAbdelaziz/Terjman-v2-English-Darija-Dataset-580K"
  echo "              https://huggingface.co/datasets/BounharAbdelaziz/Terjman-v2-English-Morocco-Darija-Dataset-350K"
  echo "              https://huggingface.co/datasets/BounharAbdelaziz/Morocco-Darija-Translation-Dataset-Multilingual-22K"
  echo "              https://huggingface.co/datasets/atlasia/Synthetic-Data-English-Darija"
  echo "  evaluation: https://huggingface.co/datasets/openlanguagedata/flores_plus"
  echo "              https://huggingface.co/datasets/atlasia/TerjamaBench"
  echo "One that cannot be read is skipped with a warning in the log."
}

dataset_menu() {
  while true; do
    clear_screen
    menu "DATASET CONFIGURATION" \
      "Use the local datasets (data/corpora/)         $([ "$S_DATA" = local ] && echo "<- selected")" \
      "Download the originals from Hugging Face       $([ "$S_DATA" = hub ] && echo "<- selected")" \
      "Gated datasets             : $(yes_no "$S_GATED")" \
      "Optional MADAR dataset     : ${S_MADAR:-No}" \
      "Synthetic data (DODa-500K) : $(yes_no "$S_SYNTHETIC")" \
      "Prepare and clean the datasets now" \
      "Show the datasets on this machine"
    case "$ANSWER" in
      0) return ;;
      1) S_DATA=local; echo "Selected. The other public datasets are still downloaded when they are reachable." ;;
      2) S_DATA=hub; echo "Selected. The download starts with the next training or preparation." ;;
      3) S_GATED=$((1 - S_GATED)); echo "Gated datasets: $(yes_no "$S_GATED")"; [ "$S_GATED" = 1 ] && gated_help ;;
      4) choose_madar ;;
      5) S_SYNTHETIC=$((1 - S_SYNTHETIC)); echo "Synthetic data: $(yes_no "$S_SYNTHETIC")" ;;
      6) prepare_data ;;
      7) show_data ;;
    esac
    save_settings
    pause
  done
}
