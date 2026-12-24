#!/usr/bin/env bash
# Deployment of a version stored on Hugging Face, and the demo of the model already here.

demo_env() {                     # adds the options of the demo to RUN_ENV
  RUN_ENV+=("DARIJA_MT_BEAMS=$S_BEAMS")
  if [ "$S_ENGINE" = llm ]; then RUN_ENV+=("DARIJA_MT_ENGINE=llm"); fi
}

deploy_version() {               # deploy_version [latest]: without an argument, asks which version
  title "DEPLOY A MODEL FROM HUGGING FACE"
  need_idle || return
  local version="${1:-}" i=1 v
  need_token "to download the model (Read is enough)" || return
  if [ -z "$version" ]; then
    if load_versions && [ "${#VERSIONS[@]}" -gt 0 ]; then
      echo; echo "Versions in https://huggingface.co/$S_REPO:"
      for v in "${VERSIONS[@]}"; do echo "$i. $v"; i=$((i + 1)); done
      printf '0. Back\n\n'
      choose 0 "${#VERSIONS[@]}" "${#VERSIONS[@]}"
      [ "$ANSWER" != 0 ] || return
      version="${VERSIONS[$((ANSWER - 1))]}"
    else
      ask "No list of versions. Version to try (v1, v2..., Enter: cancel)"
      [[ "$ANSWER" =~ ^v[0-9]+$ ]] || { echo "Cancelled."; return; }
      version="$ANSWER"
    fi
  fi
  choose_serve; save_settings
  RUN_ENV=("SERVE=$S_SERVE" "HF_REPO=$S_REPO") PASS_TOKEN=1
  demo_env
  echo
  echo "Version:    $version of https://huggingface.co/$S_REPO"
  echo "Interface:  $(serve_text "$S_SERVE"), with a public link"
  if has_model; then
    if [ -n "$(hub_version)" ]; then
      echo "Model here: $(hub_version). If the version differs, outputs/ is replaced (this model stays on Hugging Face;"
      echo "            the prepared data and scores that exist only in outputs/ are removed)."
    else echo "Model here: never uploaded. It is kept in outputs-<date>/."; fi
  fi
  [ -z "$(demo_pids)" ] || echo "The demo online now is stopped first."
  if [ "$version" = latest ]; then set --; else set -- "$version"; fi
  show_command bash deploy.sh "$@"
  confirm "Download (several GB) and start the demo?" || { echo "Cancelled."; return; }
  if run_script deploy.sh "$@"; then after_launch; else fail "the deployment was not started, see above."; fi
}

start_local_demo() {
  title "START THE DEMO"
  need_idle || return
  if ! has_model && [ "$S_ENGINE" = nllb ]; then
    echo "No trained model on this machine. The demo would use the original NLLB 600M (lower quality, 2.5 GB download)."
    echo "To use your trained model, choose 'Deploy' instead."
    confirm "Start with NLLB 600M anyway?" || return
  fi
  choose_serve; save_settings
  RUN_ENV=("SKIP_TRAIN=1" "SERVE=$S_SERVE" "HF_UPLOAD=0") PASS_TOKEN=0
  demo_env
  if [ "$S_ENGINE" = llm ] && [ -n "${HF_TOKEN:-}" ]; then PASS_TOKEN=1; fi
  echo; echo "The demo gets a public link: anyone who has it can use the translator."
  [ -z "$(demo_pids)" ] || echo "The demo online now is replaced."
  show_command bash train.sh
  confirm "Start the demo?" y || { echo "Cancelled."; return; }
  if run_script train.sh; then after_launch; else fail "the demo was not started, see above."; fi
}

demo_link() {
  local link
  link="$(grep -hoE 'https://[a-z0-9-]+\.(gradio\.live|trycloudflare\.com)' "$LOG" 2>/dev/null | grep -v '//api\.' | tail -n 1)"
  if [ -z "$(demo_pids)" ]; then echo "The demo is not running$([ -n "$(run_pid)" ] && echo " yet: a run is in progress")."
  elif [ -n "$link" ]; then echo "Public link: $link"
  else echo "The demo is starting: no public link yet. Try again in a minute, or read the log."; fi
}

demo_state() {
  echo "Run:  $(run_text)"
  demo_link
  local port
  for port in 7860 8000; do
    if curl -s -o /dev/null --max-time 3 "http://localhost:$port/"; then echo "Port $port answers on this machine."; fi
  done
}

stop_demo() {
  if [ -n "$(run_pid)" ]; then
    warn "a run is in progress ($(run_text)). Stopping now interrupts it, training included."
    confirm "Interrupt it?" || { echo "Nothing was stopped."; return; }
  elif [ -z "$(demo_pids)" ]; then echo "No demo is running."; return
  else confirm "Stop the demo? The public link will no longer work." y || return; fi
  RUN_ENV=() PASS_TOKEN=0
  run_script train.sh stop
  if [ -n "$(demo_pids)" ]; then
    echo "A demo started outside this menu is still running (process $(demo_pids | tr '\n' ' '))."
    if confirm "Stop it too?"; then demo_pids | xargs -r kill; fi
  fi
}

show_app_log() { echo "--- app.log"; tail -n 40 "$ROOT/app.log" 2>/dev/null | hide_secrets | grep . || echo "No demo log yet."; }

deployment_menu() {
  while true; do
    clear_screen
    menu "DEPLOYMENT" \
      "Deploy the latest version from Hugging Face" \
      "Deploy a chosen version (v1, v2, v3...)" \
      "Interface                : $(serve_text "$S_SERVE")" \
      "Start the demo with the model already here" \
      "Show the public link" \
      "Stop the demo" \
      "Follow the log"
    case "$ANSWER" in
      0) return ;;
      1) deploy_version latest ;;
      2) deploy_version ;;
      3) choose_serve; save_settings ;;
      4) start_local_demo ;;
      5) demo_link ;;
      6) stop_demo ;;
      7) follow_log "$LOG" ;;
    esac
    pause
  done
}

demo_menu() {
  while true; do
    clear_screen
    menu "DEMO MANAGEMENT" \
      "Start or restart the demo" \
      "Status" \
      "Show the public link" \
      "Stop the demo or the run in progress" \
      "Show the demo log"
    case "$ANSWER" in
      0) return ;;
      1) start_local_demo ;;
      2) demo_state ;;
      3) demo_link ;;
      4) stop_demo ;;
      5) show_app_log ;;
    esac
    pause
  done
}
