#!/usr/bin/env bash
# Shared by train.sh, upload.sh and menu.sh: asks for the Hugging Face token, starts the run. Works on the code of this
# folder and never changes it. Not meant to be run directly. Options (put them before "bash"):
#   HF_TOKEN=...  HF_REPO=elghrib/darija  and those of scripts/run_steps.sh

set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG="$DIR/run.log"
PID_FILE="$DIR/.run.pid"

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nERREUR : %s\n' "$*" >&2; exit 1; }

run_pid() {                      # PID de run_steps.sh s'il tourne encore
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  [ -n "$pid" ] && ps -o args= -p "$pid" 2>/dev/null | grep "run_steps.sh" >/dev/null && echo "$pid"
}

stop_all() {                     # tout ce que run_steps.sh a lancé est dans le même groupe de processus
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  # app_gradio : démo lancée par une ancienne version de train.sh, qui occupe encore le GPU
  if [ -n "$pid" ] && ps -eo pgid=,args= | awk -v g="$pid" '$1 == g' | grep -E "run_steps|pipeline.py|app_gradio" >/dev/null; then
    kill -TERM -- "-$pid" 2>/dev/null || true
    sleep 3
    kill -KILL -- "-$pid" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
}

json() { python3 -c "import json,sys; d=json.load(sys.stdin); print($1)" 2>/dev/null || true; }

hf_api() {                       # le token passe par l'entrée standard : il n'apparaît pas dans la liste des processus
  local path="$1"; shift
  printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" \
    | curl -sS --max-time 30 -K - "$@" "${HF_ENDPOINT:-https://huggingface.co}$path"
}

check_token() {                  # définit HF_REPO. Codes : 0 bon, 1 refusé, 2 pas de droit d'écriture
  local me user role code org="" name
  me="$(hf_api /api/whoami-v2 2>/dev/null || true)"
  user="$(printf '%s' "$me" | json 'd["name"]')"
  [ -n "$user" ] || return 1
  role="$(printf '%s' "$me" | json 'd["auth"]["accessToken"]["role"]')"
  name="${HF_REPO:-elghrib/darija}"
  case "$name" in */*) ;; *) name="$user/$name" ;; esac
  export HF_REPO="$name"
  [ "$role" = "read" ] && return 2
  # Créer le dépôt maintenant prouve le droit d'écriture avant des heures de calcul (409 : il existe déjà).
  [ "${name%%/*}" = "$user" ] || org=", \"organization\": \"${name%%/*}\""
  code="$(hf_api /api/repos/create -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' \
    -d "{\"name\": \"${name#*/}\", \"private\": true$org}" 2>/dev/null || true)"
  case "$code" in 200|201|409) return 0 ;; *) return 2 ;; esac
}

ask_token() {                    # sans token valable : HF_UPLOAD=0
  local status tty=0
  { : < /dev/tty; } 2>/dev/null && tty=1
  while true; do
    if [ -z "${HF_TOKEN:-}" ] && [ "$tty" = 1 ]; then
      say "Token Hugging Face (type Write) : https://huggingface.co/settings/tokens"
      echo "Collez-le puis appuyez sur Entrée. Rien ne s'affiche, c'est normal. Entrée seule : continuer sans token."
      read -rs HF_TOKEN < /dev/tty || true
      HF_TOKEN="$(printf '%s' "${HF_TOKEN:-}" | tr -cd 'A-Za-z0-9_-')"
    fi
    if [ -z "${HF_TOKEN:-}" ]; then
      unset HF_TOKEN
      export HF_UPLOAD=0
      echo "Pas de token : le modèle ne sera pas envoyé sur Hugging Face."
      return
    fi
    export HF_TOKEN
    status=0; check_token || status=$?
    if [ "$status" = 0 ]; then
      echo "Token accepté. Dépôt du modèle : https://huggingface.co/$HF_REPO"
      return
    fi
    if [ "$status" = 1 ]; then echo "Token refusé, ou Hugging Face ne répond pas."
    else echo "Ce token ne permet pas d'écrire dans le dépôt : il faut le type Write."; fi
    [ "$tty" = 1 ] || die "corrigez HF_TOKEN, ou relancez avec HF_UPLOAD=0 pour ne pas envoyer le modèle."
    HF_TOKEN=""
  done
}

follow() {                       # s'arrête tout seul à la fin de l'exécution
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [ -n "$pid" ]; then tail -n "$1" --pid="$pid" -f "$LOG"; else tail -n "$1" "$LOG"; fi
}

launch() {                       # démarre run_steps.sh en arrière-plan, avec les options déjà exportées
  stop_all
  say "Lancement (journal : $LOG)"
  cd "$DIR"
  : > "$LOG"
  setsid nohup bash scripts/run_steps.sh >> "$LOG" 2>&1 </dev/null &
  echo $! > "$PID_FILE"
}

main() {                         # $1 = train | upload, puis les arguments de la personne
  local cmd="$1"
  shift
  case "$cmd ${1:-}" in
    "train "|"upload ") ;;
    "train logs") [ -f "$LOG" ] || die "aucune exécution pour l'instant"; follow 50; return ;;
    "train stop") stop_all; echo "Arrêté."; return ;;
    train*) die "argument inconnu : $1 (possibles : logs, stop)" ;;
    *) die "argument inconnu : $1" ;;
  esac

  if [ -n "$(run_pid || true)" ]; then
    say "Une exécution est déjà en cours : rien n'a été modifié"
    echo "Suivre : bash train.sh logs"
    echo "Arrêter : bash train.sh stop"
    return
  fi

  if [ "$cmd" = "upload" ]; then
    ask_token
    [ -n "${HF_TOKEN:-}" ] || die "l'envoi a besoin d'un token de type Write."
    cd "$DIR"
    "$(command -v python || command -v python3)" scripts/model_versions.py push      # le même Python que run_steps.sh
    return
  fi

  if [ "${HF_UPLOAD:-1}" != "0" ]; then ask_token; fi
  launch
  if [ -t 1 ]; then
    echo "Suivi en direct (Ctrl+C arrête l'affichage, pas le calcul)"
    follow +1
  fi
}
