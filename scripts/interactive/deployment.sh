#!/usr/bin/env bash
# Deployment on Google Colab, and the demo of the model already here (the one train.sh starts).

demo_env() {                     # adds the options of the demo to RUN_ENV
  RUN_ENV+=("DARIJA_MT_BEAMS=$S_BEAMS")
  if [ "$S_ENGINE" = llm ]; then RUN_ENV+=("DARIJA_MT_ENGINE=llm"); fi
}

COLAB_URL="https://colab.research.google.com/github/e1ghrib/nlp/blob/main/notebooks/DarijaMT_Deploy_Colab.ipynb"

deploy_on_colab() {              # nothing runs here: the notebook does the work
  title "DEPLOY ON GOOGLE COLAB"
  echo "The demo is deployed with a notebook on Google Colab (free GPU, no training). Open it in your browser:"
  echo
  echo "  $COLAB_URL"
  echo
  echo "1. Runtime > Change runtime type > T4 GPU, then Save."
  echo "2. Runtime > Run all."
  echo "3. Paste a Hugging Face token when step 2 asks (Read is enough)."
  echo "4. The public link appears under step 5. Keep the Colab tab open: the link stops with the session."
  echo
  echo "Step 2 has the repository (HF_REPO; chosen in this menu: $S_REPO)."
  echo "Step 3 uses the newest version. For another one, write it in VERSION, for example v1."
}

start_local_demo() {
  title "START THE DEMO"
  need_idle || return
  if ! has_model && [ "$S_ENGINE" = nllb ]; then
    echo "No trained model on this machine. The demo would use the original NLLB 600M (lower quality, 2.5 GB download)."
    echo "To use a model saved on Hugging Face, choose 'Deploy on Google Colab' in the main menu instead."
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
