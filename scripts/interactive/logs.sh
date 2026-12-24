#!/usr/bin/env bash
# Logs, results and the state of the machine. Tokens that a tool would have printed are masked.

stop_run() {
  [ -n "$(run_pid)" ] || { echo "Nothing is running."; return; }
  warn "a run is in progress ($(run_text)). Stopping now interrupts it, training included."
  confirm "Interrupt it?" || { echo "Nothing was stopped."; return; }
  RUN_ENV=() PASS_TOKEN=0
  run_script train.sh stop
}

logs_menu() {
  while true; do
    clear_screen
    menu "LOGS AND RESULTS" \
      "Follow the log of the run (training, evaluation)" \
      "Errors and warnings of the run" \
      "Stop the run in progress" \
      "Results of the last evaluation" \
      "Plots, CSV files and predictions" \
      "Model on this machine" \
      "Machine: GPU, disk, status"
    case "$ANSWER" in
      0) return ;;
      1) follow_log "$LOG" ;;
      2) grep -nEi 'error|warning|traceback|skipped|failed|out of memory' "$LOG" 2>/dev/null | tail -n 40 | hide_secrets | grep . || echo "Nothing found in the log." ;;
      3) stop_run ;;
      4) results all ;;
      5) show_files ;;
      6) show_model ;;
      7) echo; show_status ;;
    esac
    pause
  done
}
