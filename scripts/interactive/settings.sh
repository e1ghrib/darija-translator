#!/usr/bin/env bash
# Choices kept between two openings of the menu, in .menu.conf (ignored by git). The Hugging Face token is never in it.

CONF="$ROOT/.menu.conf"
PY="$(command -v python || command -v python3 || true)"       # the same Python as run_steps.sh
MODEL_DIR="$ROOT/outputs/nllb_finetuned"

default_settings() {
  S_PROFILE=standard S_SERVE=gradio S_LLM=0 S_UPLOAD=1 S_REPO=elghrib/darija
  S_DATA=local S_GATED=1 S_SYNTHETIC=1 S_MADAR=""
  S_ENGINE=nllb S_BEAMS=5
}

valid_repo() { [[ "$1" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]]; }

set_setting() {                  # set_setting NAME value: false if the value is not acceptable
  case "$1" in
    PROFILE) [[ "$2" =~ ^(quick|fast|standard|best)$ ]] ;;
    SERVE) [[ "$2" =~ ^(gradio|api)$ ]] ;;
    DATA) [[ "$2" =~ ^(local|hub)$ ]] ;;
    ENGINE) [[ "$2" =~ ^(nllb|llm)$ ]] ;;
    LLM|UPLOAD|GATED|SYNTHETIC) [[ "$2" =~ ^[01]$ ]] ;;
    BEAMS) [[ "$2" =~ ^([1-9]|1[0-9]|20)$ ]] ;;
    REPO) valid_repo "$2" ;;
    MADAR) [[ ! "$2" =~ [[:space:]] ]] ;;          # run_steps.sh cannot pass a path with spaces
    *) false ;;
  esac && printf -v "S_$1" '%s' "$2"
}

load_settings() {                # read as text, never executed
  local name value
  default_settings
  if [ -f "$CONF" ]; then
    while IFS='=' read -r name value; do
      [ -z "$name" ] || set_setting "$name" "$value" || warn ".menu.conf: '$name' ignored, not a valid setting"
    done < "$CONF"
  fi
  # A repository or MADAR folder already given in the environment wins, as with train.sh.
  if valid_repo "${HF_REPO:-}"; then S_REPO="$HF_REPO"; fi
  if [ -n "${MADAR_DIR:-}" ]; then set_setting MADAR "$MADAR_DIR" || warn "MADAR_DIR ignored: its path contains spaces"; fi
}

save_settings() {
  local name var
  for name in PROFILE SERVE LLM UPLOAD REPO DATA GATED SYNTHETIC MADAR ENGINE BEAMS; do
    var="S_$name"; printf '%s=%s\n' "$name" "${!var}"
  done > "$CONF" || fail "$CONF could not be written"
}

profile_text() {
  case "$1" in
    quick) echo "Quick    - Smoke test on tiny data (any GPU, ~5 min)" ;;
    fast) echo "Fast     - NLLB 600M (16 GB GPU, ~1 h)" ;;
    standard) echo "Standard - NLLB 1.3B (24 GB GPU, ~3-5 h)" ;;
    best) echo "Best     - NLLB 3.3B (48-80 GB GPU, ~8-12 h)" ;;
  esac
}

serve_text() { if [ "$1" = api ]; then echo "FastAPI + Cloudflare link"; else echo "Gradio"; fi; }

choose_profile() {               # answer in ANSWER, empty for "back"
  local default=3
  case "$S_PROFILE" in quick) default=1 ;; fast) default=2 ;; best) default=4 ;; esac
  printf 'Select Training Profile:\n\n'
  echo "1. $(profile_text quick)"
  echo "2. $(profile_text fast)"
  echo "3. $(profile_text standard)"
  echo "4. $(profile_text best)"
  printf '0. Back\n\n'
  choose 0 4 "$default"
  case "$ANSWER" in 1) ANSWER=quick ;; 2) ANSWER=fast ;; 3) ANSWER=standard ;; 4) ANSWER=best ;; *) ANSWER="" ;; esac
}

choose_serve() {
  local default=1
  [ "$S_SERVE" = api ] && default=2
  printf '\nDemo interface:\n1. Gradio (public gradio.live link)\n2. FastAPI (web page + API, public Cloudflare link)\n\n'
  choose 1 2 "$default"
  if [ "$ANSWER" = 2 ]; then S_SERVE=api; else S_SERVE=gradio; fi
}

# ---------------------------------------------------------------------------- the model on this machine
has_model() { [ -f "$MODEL_DIR/config.json" ]; }
trained_profile() { cat "$ROOT/outputs/trained_profile" 2>/dev/null || true; }
hub_version() { cat "$ROOT/outputs/hub_version" 2>/dev/null || true; }

model_text() {
  local online
  if ! has_model; then echo "none"; return; fi
  online="$(hub_version)"
  echo "${online:-not uploaded}, profile $(trained_profile | grep . || echo unknown)"
}

demo_pids() { pgrep -f '(^|/)python[0-9.]* app_(gradio|api)\.py' 2>/dev/null; }

run_text() {
  if [ -n "$(run_pid)" ]; then
    echo "in progress: $(grep -E '^== ' "$LOG" 2>/dev/null | tail -n 1 | sed 's/^== //' | hide_secrets)"
  elif [ -n "$(demo_pids)" ]; then echo "demo online"
  else echo "nothing running"; fi
}

status_line() {
  echo "Model: $(model_text)"
  echo "Run:   $(run_text)"
  echo "Token: $([ -n "${HF_TOKEN:-}" ] && echo "entered (hidden)" || echo "not entered")"
}

show_status() {
  status_line
  echo "Code:  $(git -C "$ROOT" log -1 --format='%h %s' 2>/dev/null || echo "not a git repository")"
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/GPU:   /'
  else echo "GPU:   none detected"; fi
  echo "Disk:  $(df -Ph "$ROOT" | awk 'NR==2 {print $4}') free"
}

show_model() {
  title "MODEL ON THIS MACHINE"
  echo "Model: $(model_text)"
  if has_model; then
    [ -n "$PY" ] && [ -f "$MODEL_DIR/training_info.json" ] && "$PY" - "$MODEL_DIR/training_info.json" <<'PYTHON'
import json, sys
info = json.load(open(sys.argv[1], encoding="utf-8"))
print("Base model:       ", info.get("base", "?"))
print("Training examples:", info.get("examples", "?"))
print("Training minutes: ", info.get("minutes", "?"))
PYTHON
    echo "Size on disk:      $(du -sh "$MODEL_DIR" | cut -f1)"
  fi
  local d
  for d in "$ROOT"/outputs-*/; do [ -d "$d" ] && echo "Kept copy:         $(basename "$d")/"; done
}

model_menu() {
  while true; do
    clear_screen
    menu "MODEL CONFIGURATION" \
      "Default training profile   : $S_PROFILE" \
      "Demo interface             : $(serve_text "$S_SERVE")" \
      "Demo engine                : $([ "$S_ENGINE" = llm ] && echo "Atlas-Chat-9B" || echo "NLLB")" \
      "Demo beam size             : $S_BEAMS" \
      "Show the model on this machine" \
      "Back to the default settings"
    case "$ANSWER" in
      0) return ;;
      1) echo; choose_profile; [ -n "$ANSWER" ] && S_PROFILE="$ANSWER" ;;
      2) choose_serve ;;
      3) printf '\n1. NLLB: the fine-tuned model of this project\n2. Atlas-Chat-9B: Darija LLM, ~20 GB of GPU memory\n\n'
         choose 1 2 1
         if [ "$ANSWER" = 2 ]; then S_ENGINE=llm; else S_ENGINE=nllb; fi ;;
      4) ask "Beam size, 1 (fast) to 20" "$S_BEAMS"
         set_setting BEAMS "$ANSWER" || { echo "Not a number between 1 and 20: unchanged."; pause; } ;;
      5) show_model; pause ;;
      6) if confirm "Reset every setting of the menu, datasets and repository included?"; then default_settings; fi ;;
    esac
    save_settings
  done
}
