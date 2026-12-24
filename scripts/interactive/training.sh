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

train_model() {
  clear_screen
  title "TRAINING CONFIGURATION"
  need_idle || return
  local profile upload=0 llm=0
  choose_profile; profile="$ANSWER"
  [ -n "$profile" ] || return
  echo

  if [ "$profile" = quick ]; then
    if confirm "Upload model to Hugging Face? (a test model is normally not uploaded)"; then upload=force; fi
  elif confirm "Upload model to Hugging Face?" "$([ "$S_UPLOAD" = 1 ] && echo y || echo n)"; then upload=1; fi

  if [ "$profile" = quick ]; then echo "The smoke test uses its own tiny dataset: no dataset question."
  elif confirm "Use gated datasets? (training data, and the FLORES+ / TerjamaBench tests)" "$([ "$S_GATED" = 1 ] && echo y || echo n)"; then S_GATED=1
  else S_GATED=0; fi
  if confirm "Enable Atlas-Chat-9B evaluation? (+20 GB of GPU memory, ~20 min)" "$([ "$S_LLM" = 1 ] && echo y || echo n)"; then llm=1; fi
  if [ "$profile" != quick ]; then
    printf '\nTraining dataset configuration:\n'; data_text
    printf '\n1. Use this configuration\n2. Change it\n\n'
    choose 1 2 1
    [ "$ANSWER" = 1 ] || customise_data
  fi

  # The token: compulsory to upload, otherwise the gated datasets are skipped without it.
  if [ "$upload" != 0 ] && ! need_token "to upload (type Write)"; then
    confirm "Continue without uploading?" || { echo "Cancelled."; return; }
    upload=0
  fi
  if [ "$profile" != quick ] && [ "$S_GATED" = 1 ] && ! need_token "for the gated datasets"; then
    confirm "Continue without the gated datasets?" || { echo "Cancelled."; return; }
    S_GATED=0
  fi

  RUN_ENV=("PROFILE=$profile" "HF_UPLOAD=$upload" "HF_REPO=$S_REPO" "LLM=$llm")
  PASS_TOKEN=0
  data_env "$profile"
  if [ -n "${HF_TOKEN:-}" ] && { [ "$upload" != 0 ] || [ "$llm" = 1 ] || { [ "$S_GATED" = 1 ] && [ "$profile" != quick ]; }; }; then PASS_TOKEN=1; fi

  title "SUMMARY"
  echo "Profile:       $(profile_text "$profile")"
  echo "Upload:        $([ "$upload" = 0 ] && echo No || echo "https://huggingface.co/$S_REPO, as the next version")"
  echo "Atlas-Chat-9B: $(yes_no "$llm")"
  if [ "$profile" = quick ]; then echo "Datasets:      tiny sample"; else echo "Datasets:"; data_text; fi
  if has_model; then
    echo "Model here:    $(model_text). $([ -n "$(hub_version)" ] || [ "$(trained_profile)" = quick ] \
      && echo "The new one replaces it." || echo "Never uploaded: it is moved to outputs-<date>/ first.")"
  fi
  echo
  check_machine "$profile"
  show_command bash train.sh
  echo
  confirm "Start the training now?" || { echo "Cancelled: nothing was started."; return; }

  if [ "$profile" != quick ]; then                          # proposed again next time
    S_PROFILE="$profile" S_UPLOAD="$upload" S_LLM="$llm"
    save_settings
  fi
  if run_script train.sh; then after_launch; else fail "the training was not started, see above."; fi
}
