#!/usr/bin/env bash
# Hugging Face: token (memory only), destination repository, versions, upload.

VERSIONS=()

enter_token() {
  local typed=""
  echo "Create a token on https://huggingface.co/settings/tokens (Write to upload, Read is enough to list the versions)."
  echo "Paste it and press Enter. Nothing is displayed, this is normal. Enter alone: cancel."
  IFS= read -rs typed || [ -n "$typed" ] || { echo "No token entered."; return 1; }
  echo
  typed="$(printf '%s' "$typed" | tr -cd 'A-Za-z0-9_-')"
  [ -n "$typed" ] || { echo "No token entered."; return 1; }
  HF_TOKEN="$typed"
  if check_auth; then echo "It stays in memory until you leave the menu, and is not written anywhere."; return 0; fi
  HF_TOKEN=""
  return 1
}

check_auth() {
  local me user role
  [ -n "${HF_TOKEN:-}" ] || { echo "No token entered."; return 1; }
  me="$(hf_api /api/whoami-v2 2>/dev/null || true)"
  user="$(printf '%s' "$me" | json 'd["name"]')"
  if [ -z "$user" ]; then echo "Token refused, or Hugging Face does not answer."; return 1; fi
  role="$(printf '%s' "$me" | json 'd["auth"]["accessToken"]["role"]')"
  echo "Connected to Hugging Face as $user (token type: ${role:-unknown})."
  [ "$role" = read ] && echo "This token can download, not upload."
  return 0
}

need_token() {                   # need_token "reason"
  [ -n "${HF_TOKEN:-}" ] && return 0
  echo; echo "A Hugging Face token is needed $1."
  enter_token
}

choose_repo() {
  echo "Current repository: https://huggingface.co/$S_REPO"
  ask "Repository, as user/name" "$S_REPO"
  if set_setting REPO "$ANSWER"; then
    save_settings
    echo "Repository: https://huggingface.co/$S_REPO (created as private by the first upload if it does not exist)"
  else echo "Not a valid name (expected user/name): unchanged."; fi
}

need_hub_package() {
  [ -n "$PY" ] || { fail "Python is not installed."; return; }
  "$PY" -c 'import huggingface_hub' 2>/dev/null && return 0
  confirm "The Python package huggingface_hub is missing. Install it now?" y || return 1
  "$PY" -m pip install -q 'huggingface_hub>=0.34' || fail "the installation failed"
}

load_versions() {                # fills VERSIONS, oldest first
  local out
  VERSIONS=()
  need_token "to read the repository" && need_hub_package || return 1
  RUN_ENV=("HF_REPO=$S_REPO") PASS_TOKEN=1
  if ! out="$(in_project "$PY" scripts/model_versions.py list 2>&1)"; then
    fail "the versions could not be read: $(printf '%s' "$out" | tail -n 1 | hide_secrets)"
    return 1
  fi
  mapfile -t VERSIONS < <(printf '%s\n' "$out" | tail -n 1 | tr ' ' '\n' | grep -E '^v[0-9]+$')
}

list_versions() {
  local v here
  load_versions || return
  here="$(hub_version)"
  echo; echo "Versions in https://huggingface.co/$S_REPO:"
  [ "${#VERSIONS[@]}" -gt 0 ] || echo "  none yet (a model uploaded by hand, without a tag, is used as v1 when it is deployed)"
  for v in "${VERSIONS[@]}"; do
    echo "  $v$([ "$here" = "$S_REPO $v" ] && echo "   <- on this machine")"
  done
}

upload_model() {
  title "UPLOAD TRAINED MODEL"
  need_idle || return
  local profile force=""
  profile="$(trained_profile)"
  if ! has_model || [ -z "$profile" ]; then echo "No finished training on this machine: nothing to upload."; return; fi
  if [ -n "$(hub_version)" ]; then echo "This model is already on Hugging Face: $(hub_version)."; return; fi
  if [ "$profile" = quick ]; then
    confirm "This is a 'quick' test model, normally not uploaded. Upload it anyway?" || return
    force=force
  fi
  need_token "to upload (type Write)" && need_hub_package || return
  RUN_ENV=("HF_REPO=$S_REPO" "HF_UPLOAD=$force") PASS_TOKEN=1
  echo
  echo "Model:       profile $profile, $(du -sh "$MODEL_DIR" | cut -f1)"
  echo "Destination: https://huggingface.co/$S_REPO, as the next version (existing versions stay available)"
  echo "The training data is not uploaded."
  show_command bash upload.sh
  confirm "Upload now?" || { echo "Cancelled."; return; }
  run_script upload.sh || fail "the upload did not finish. The model is still in outputs/."
}

huggingface_menu() {
  while true; do
    clear_screen
    menu "HUGGING FACE" \
      "Enter a token            : $([ -n "${HF_TOKEN:-}" ] && echo "entered (hidden)" || echo "not entered")" \
      "Check authentication" \
      "Destination repository   : $S_REPO" \
      "Upload the trained model" \
      "List available versions" \
      "Deploy a version on Google Colab" \
      "Forget the token"
    case "$ANSWER" in
      0) return ;;
      1) enter_token ;;
      2) check_auth ;;
      3) choose_repo ;;
      4) upload_model ;;
      5) list_versions ;;
      6) deploy_on_colab ;;
      7) HF_TOKEN=""; echo "Token forgotten." ;;
    esac
    pause
  done
}
