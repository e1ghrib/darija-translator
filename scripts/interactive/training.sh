#!/usr/bin/env bash
# Training: turns the answers into the options of train.sh.

check_machine() {                # check_machine PROFILE: warnings only
  local need=0 disk=80 have free
  case "$1" in fast) need=16 ;; standard) need=24 ;; best) need=48 disk=100 ;; quick) disk=15 ;; esac
  if ! command -v nvidia-smi >/dev/null; then
    warn "no NVIDIA GPU detected on this machine: the training would be extremely slow."
  else
    have="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -n 1)"
    if [[ "$have" =~ ^[0-9]+$ ]] && ((have < need * 950)); then     # a "24 GB" card reports a little less
      warn "this profile needs about $need GB of GPU memory, this GPU has $((have / 1024)) GB."
    fi
  fi
  free="$(df -Pk "$ROOT" | awk 'NR==2 {print int($4 / 1048576)}')"
  ((free >= disk)) || warn "$free GB of free disk; about $disk GB are recommended on a new machine."
}

backup_model() {                 # moved, not copied: instant, and no extra disk space
  local kept
  kept="outputs-$(date +%Y%m%d-%H%M%S)"
  mv "$ROOT/outputs" "$ROOT/$kept" || { fail "the backup failed"; return; }
  echo "The current model and its scores are kept in $kept/"
}

train_model() {
  clear_screen
  title "TRAINING CONFIGURATION"
  need_idle || return
  local profile current retrain=0 trains=1 upload=0 llm=0 backup=0
  choose_profile; profile="$ANSWER"
  [ -n "$profile" ] || return
  echo

  current="$(trained_profile)"
  if has_model && [ -n "$current" ]; then
    echo "A trained model is already here: $(model_text)."
    if [ "$current" = "$profile" ]; then
      if confirm "Retrain existing model?"; then retrain=1; else trains=0; fi
    else
      confirm "Train a new '$profile' model in its place?" || { echo "Cancelled: the model is kept."; return; }
      retrain=1
    fi
  elif confirm "Retrain existing model? (there is no finished model here: it is trained in both cases)"; then retrain=1; fi

  if [ "$profile" = quick ]; then
    if confirm "Upload model to Hugging Face? (a test model is normally not uploaded)"; then upload=force; fi
  elif confirm "Upload model to Hugging Face?" "$([ "$S_UPLOAD" = 1 ] && echo y || echo n)"; then upload=1; fi

  if [ "$trains" = 1 ]; then
    if [ "$profile" = quick ]; then echo "The smoke test uses its own tiny dataset: no dataset question."
    else
      if confirm "Use gated datasets? (training data, and the FLORES+ / TerjamaBench tests)" "$([ "$S_GATED" = 1 ] && echo y || echo n)"; then S_GATED=1; else S_GATED=0; fi
    fi
    if confirm "Enable Atlas-Chat-9B evaluation? (+20 GB of GPU memory, ~20 min)" "$([ "$S_LLM" = 1 ] && echo y || echo n)"; then llm=1; fi
    if [ "$profile" != quick ]; then
      printf '\nTraining dataset configuration:\n'; data_text
      printf '\n1. Use this configuration\n2. Change it\n\n'
      choose 1 2 1
      [ "$ANSWER" = 1 ] || customise_data
    fi
  else echo "The model is kept: it is evaluated if its scores are missing, uploaded if asked, and the demo starts."; fi

  # The token: compulsory to upload, otherwise the gated datasets are skipped without it.
  if [ "$upload" != 0 ] && [ "$trains" = 0 ] && [ -n "$(hub_version)" ]; then upload=0; echo "Already uploaded: $(hub_version)."; fi
  if [ "$upload" != 0 ] && ! need_token "to upload (type Write)"; then
    confirm "Continue without uploading?" || { echo "Cancelled."; return; }
    upload=0
  fi
  if [ "$trains" = 1 ] && [ "$profile" != quick ] && [ "$S_GATED" = 1 ] && ! need_token "for the gated datasets"; then
    confirm "Continue without the gated datasets?" || { echo "Cancelled."; return; }
    S_GATED=0
  fi

  RUN_ENV=("PROFILE=$profile" "RETRAIN=$retrain" "SKIP_TRAIN=0" "HF_UPLOAD=$upload" "HF_REPO=$S_REPO" "LLM=$llm" "SERVE=$S_SERVE")
  PASS_TOKEN=0
  data_env "$profile"
  demo_env
  if [ -n "${HF_TOKEN:-}" ] && { [ "$upload" != 0 ] || [ "$llm" = 1 ] || { [ "$S_GATED" = 1 ] && [ "$profile" != quick ]; }; }; then PASS_TOKEN=1; fi

  title "SUMMARY"
  echo "Profile:       $(profile_text "$profile")"
  echo "Training:      $([ "$trains" = 1 ] && echo Yes || echo "No, the existing model is kept")"
  echo "Upload:        $([ "$upload" = 0 ] && echo No || echo "https://huggingface.co/$S_REPO, as the next version")"
  if [ "$trains" = 1 ]; then
    echo "Atlas-Chat-9B: $(yes_no "$llm")"
    if [ "$profile" = quick ]; then echo "Datasets:      tiny sample"; else echo "Datasets:"; data_text; fi
  fi
  echo "Demo:          $(serve_text "$S_SERVE"), started at the end$([ -n "$(demo_pids)" ] && echo " (the one online now is stopped)")"
  echo
  [ "$trains" = 1 ] && check_machine "$profile"
  show_command bash train.sh
  echo
  if [ "$trains" = 1 ] && has_model; then
    warn "the training replaces the model in outputs/.$([ -z "$(hub_version)" ] && echo " It has never been uploaded: without a copy it is lost.")"
    if confirm "Keep a copy of the current model first?" y; then backup=1; fi
  fi
  confirm "$([ "$trains" = 1 ] && echo "Start the training now?" || echo "Start now?")" || { echo "Cancelled: nothing was started."; return; }

  if [ "$trains" = 1 ] && [ "$profile" != quick ]; then     # proposed again next time
    S_PROFILE="$profile" S_UPLOAD="$upload" S_LLM="$llm"
    save_settings
  fi
  if [ "$backup" = 1 ]; then backup_model || return; fi
  if run_script train.sh; then after_launch; else fail "the training was not started, see above."; fi
}
