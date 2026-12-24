#!/usr/bin/env bash
# Evaluation with "pipeline.py evaluate" (chrF++ and BLEU), and the results already in outputs/.

results() {                      # results leaderboard | input | target | all
  if [ ! -f "$ROOT/outputs/results.csv" ]; then echo "No results yet: run an evaluation first."; return; fi
  "$PY" "$ROOT/scripts/show_results.py" "$1" "$ROOT/outputs/results.csv"
}

run_evaluation() {               # run_evaluation SYSTEMS [1 = with Atlas-Chat]
  need_idle || return
  local systems="$1" llm="${2:-0}" profile steps=evaluate
  profile="$(trained_profile)"; profile="${profile:-$S_PROFILE}"
  if ! has_model && [[ "$systems" == *D* || "$systems" == *F_* ]]; then
    echo "No trained model here: systems D, D+ and F will be skipped. Train a model first to score them, or download one: python scripts/model_versions.py pull"
    confirm "Continue with the others?" || return
  fi
  RUN_ENV=("PROFILE=$profile" "LLM=$llm") PASS_TOKEN=0
  data_env "$profile" "--systems $systems"
  if [ ! -f "$ROOT/outputs/data/train.parquet" ]; then
    steps="prepare evaluate"
    echo; echo "The test data is not on this machine (it is never uploaded with a model): it is prepared first."
    echo "Datasets:"; data_text
  fi
  if [ -n "${HF_TOKEN:-}" ] && { [ "$llm" = 1 ] || { [ "$steps" != evaluate ] && [ "$S_GATED" = 1 ]; }; }; then PASS_TOKEN=1; fi
  echo
  echo "Systems: ${systems//,/, }"
  echo "Profile: $profile. Results of the systems not chosen are kept."
  [[ "$systems" == *B_* ]] && echo "System B is trained from scratch each time, which takes a while."
  [ "$llm" = 1 ] && echo "Atlas-Chat-9B needs ~20 GB of GPU memory and a ~20 GB download the first time."
  command -v nvidia-smi >/dev/null || warn "no NVIDIA GPU detected: this will be extremely slow."
  [ -z "$(demo_pids)" ] || echo "The demo is stopped to free the GPU. Start it again afterwards in 'Demo Management'."
  show_command "STEPS=\"$steps\"" bash scripts/run_steps.sh
  confirm "Start the evaluation?" || { echo "Cancelled."; return; }
  start_steps "$steps"
  after_launch
}

choose_systems() {
  local letter list=""
  echo "A   TF-IDF translation memory        D   NLLB fine-tuned"
  echo "B   Seq2Seq GRU                      D+  D + glossary repair"
  echo "C   NLLB zero-shot                   F   Combination"
  echo "E   Atlas-Chat-9B (optional LLM)"
  ask "Systems to evaluate, separated by spaces" "D D+"
  local llm=0
  for letter in ${ANSWER//,/ }; do
    case "$letter" in
      [aA]) list+=",A_tfidf_memory" ;;
      [bB]) list+=",B_seq2seq_gru" ;;
      [cC]) list+=",C_nllb_zeroshot" ;;
      [dD]) list+=",D_nllb_finetuned" ;;
      [dD]+) list+=",D+_nllb_ft_glossary" ;;
      [eE]) list+=",E_atlas_chat"; llm=1 ;;
      [fF]) list+=",F_combined" ;;
      *) echo "Unknown system: $letter"; return ;;
    esac
  done
  run_evaluation "${list#,}" "$llm"
}

show_files() {
  local png="$ROOT/outputs/results.png" f n=0
  if [ -f "$png" ]; then
    echo "Plot: $png"
    if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && command -v xdg-open >/dev/null; then
      if confirm "Open it?" y; then xdg-open "$png" >/dev/null 2>&1 & fi
    else echo "      (no screen here: open it from the JupyterLab file browser, or download it)"; fi
  else echo "No plot yet."; fi
  [ -f "$ROOT/outputs/results.csv" ] && echo "Scores: $ROOT/outputs/results.csv"
  for f in "$ROOT"/outputs/predictions/*.csv; do
    [ -f "$f" ] || continue
    [ "$n" = 0 ] && echo "Predictions (source, reference, translation):"
    n=$((n + 1)); printf '%3d. %s\n' "$n" "$(basename "$f" .csv)"
  done
  [ "$n" -gt 0 ] || { echo "No predictions yet."; return; }
  echo; echo "Show the first lines of one of them (0: none)"
  choose 0 "$n" 0
  [ "$ANSWER" = 0 ] && return
  n="$ANSWER"
  for f in "$ROOT"/outputs/predictions/*.csv; do
    n=$((n - 1)); [ "$n" = 0 ] && "$PY" "$ROOT/scripts/show_results.py" sample "$f"
  done
}

ALL_SYSTEMS="A_tfidf_memory,B_seq2seq_gru,C_nllb_zeroshot,D_nllb_finetuned,D+_nllb_ft_glossary,F_combined"

evaluation_menu() {
  while true; do
    clear_screen
    menu "MODEL EVALUATION" \
      "Evaluate all systems (A, B, C, D, D+, F)" \
      "Evaluate all systems and Atlas-Chat-9B (E)" \
      "Evaluate chosen systems (BLEU and chrF++)" \
      "Leaderboard" \
      "Compare Arabic-script and Latin-script input" \
      "Compare English and MSA output" \
      "All scores (BLEU and chrF++)" \
      "Plots, CSV files and predictions"
    case "$ANSWER" in
      0) return ;;
      1) run_evaluation "$ALL_SYSTEMS" ;;
      2) run_evaluation "$ALL_SYSTEMS,E_atlas_chat" 1 ;;
      3) choose_systems ;;
      4) results leaderboard ;;
      5) results input ;;
      6) results target ;;
      7) results all ;;
      8) show_files ;;
    esac
    pause
  done
}
