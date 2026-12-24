#!/usr/bin/env bash
# Interactive control panel of the project: training, deployment, Hugging Face, evaluation, datasets, demo, GitHub.
#
#   bash menu.sh             the menu
#   bash menu.sh status      model, run and demo status (no question asked, usable in scripts)
#   bash menu.sh results     scores of the last evaluation (same)
#   bash menu.sh --help
#
# The menu only collects choices: the work is done by train.sh, deploy.sh, upload.sh, scripts/run_steps.sh and
# pipeline.py, which keep working on their own. For scripts without a terminal, use those directly (see README.md).
{ set +x; } 2>/dev/null                           # "bash -x menu.sh" would print the Hugging Face token
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WORKSPACE NLP_DIR="$ROOT"                  # train.sh and the others work in this folder, wherever it is
WORKSPACE="$(dirname "$ROOT")"
# shellcheck source=scripts/common.sh
source "$ROOT/scripts/common.sh"                  # run_pid, launch, hf_api, json, DIR, LOG...
set +e                                            # common.sh sets -e; a failed action must bring back to the menu
export -n HF_TOKEN 2>/dev/null                    # kept in memory, given only to the commands that need it

# shellcheck source=scripts/interactive/ui.sh
source "$ROOT/scripts/interactive/ui.sh"
# shellcheck source=scripts/interactive/settings.sh
source "$ROOT/scripts/interactive/settings.sh"
# shellcheck source=scripts/interactive/huggingface.sh
source "$ROOT/scripts/interactive/huggingface.sh"
# shellcheck source=scripts/interactive/datasets.sh
source "$ROOT/scripts/interactive/datasets.sh"
# shellcheck source=scripts/interactive/training.sh
source "$ROOT/scripts/interactive/training.sh"
# shellcheck source=scripts/interactive/deployment.sh
source "$ROOT/scripts/interactive/deployment.sh"
# shellcheck source=scripts/interactive/evaluation.sh
source "$ROOT/scripts/interactive/evaluation.sh"
# shellcheck source=scripts/interactive/github.sh
source "$ROOT/scripts/interactive/github.sh"
# shellcheck source=scripts/interactive/logs.sh
source "$ROOT/scripts/interactive/logs.sh"

main_menu() {
  while true; do
    clear_screen
    echo "=========================================="
    echo "       DARIJA MT - NLP PROJECT"
    echo "       Moroccan Darija Translator"
    echo "=========================================="
    echo
    status_line
    echo
    echo " 1. Train Model"
    echo " 2. Deploy Existing Model"
    echo " 3. Upload Trained Model"
    echo " 4. Evaluate Models"
    echo " 5. Model Configuration"
    echo " 6. Dataset Configuration"
    echo " 7. Hugging Face Configuration"
    echo " 8. Demo Management"
    echo " 9. GitHub Repository Management"
    echo "10. Logs and Results"
    echo "11. Update Project"
    echo "12. Exit"
    echo
    choose 1 12
    case "$ANSWER" in
      1) train_model; pause ;;
      2) deployment_menu ;;
      3) upload_model; pause ;;
      4) evaluation_menu ;;
      5) model_menu ;;
      6) dataset_menu ;;
      7) huggingface_menu ;;
      8) demo_menu ;;
      9) github_menu ;;
      10) logs_menu ;;
      11) update_project; pause ;;
      12) leave ;;
    esac
  done
}

# Everything is read before anything runs, so an update of this file cannot disturb the menu that is open.
start() {
  cd "$ROOT" || exit 1
  load_settings
  case "${1:-}" in
    "") main_menu ;;
    status) show_status ;;
    results) results all ;;
    -h|--help) sed -n '2,10s/^# \{0,1\}//p' "$ROOT/menu.sh" ;;
    *) echo "Unknown argument: $1 (possible: status, results, --help)" >&2; exit 2 ;;
  esac
}

start "$@"; exit
