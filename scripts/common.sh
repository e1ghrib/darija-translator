#!/usr/bin/env bash
# Shared by train.sh and upload.sh: gets or updates the code, asks for the Hugging Face token, starts the run.
# Not meant to be run directly. Options (put them before "bash"):
#   WORKSPACE=/workspace  BRANCH=main  HF_TOKEN=...  HF_REPO=elghrib/darija  RESTART=1  and those of scripts/run_steps.sh

set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/e1ghrib/darija-translator.git}"
BRANCH="${BRANCH:-main}"
if [ -z "${WORKSPACE:-}" ]; then
  if [ -d /workspace ]; then WORKSPACE=/workspace; else WORKSPACE="$HOME"; fi
fi

project_dir() {                  # the folder of the project
  local new="$WORKSPACE/darija-translator" old="$WORKSPACE/nlp"
  if [ -n "${NLP_DIR:-}" ]; then echo "$NLP_DIR"            # set by menu.sh, which works in the folder it is started from
  elif [ "${VAST_FETCHED:-0}" = "1" ] && [ -n "${here:-}" ]; then (cd "$here" && pwd)      # second part of a run: same folder
  # The repository was called "nlp" before: an older installation keeps its folder, where its trained model is,
  # unless the new folder has already been used for a run.
  elif [ -f "$old/train.sh" ] && [ ! -e "$new/outputs" ] && [ ! -e "$new/run.log" ]; then echo "$old"
  else echo "$new"; fi
}
DIR="$(project_dir)"
LOG="$DIR/run.log"
PID_FILE="$DIR/.run.pid"

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nERREUR : %s\n' "$*" >&2; exit 1; }

run_pid() {                      # PID de run_steps.sh s'il tourne encore
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  [ -n "$pid" ] && ps -o args= -p "$pid" 2>/dev/null | grep "run_steps.sh" >/dev/null && echo "$pid"
}

stop_all() {                     # entraînement et démo : tout est dans le même groupe de processus
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  # app_api et cloudflared : ancienne démo, peut-être encore en marche après une mise à jour
  if [ -n "$pid" ] && ps -eo pgid=,args= | awk -v g="$pid" '$1 == g' | grep -E "run_steps|pipeline.py|app_gradio|app_api|cloudflared" >/dev/null; then
    kill -TERM -- "-$pid" 2>/dev/null || true
    sleep 3
    kill -KILL -- "-$pid" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
}

update_remote() {                # update_remote FOLDER: an older installation still has the previous address of the repository
  local url
  url="$(git -C "$1" remote get-url origin 2>/dev/null || true)"
  case "$url" in
    *github.com[:/]e1ghrib/nlp|*github.com[:/]e1ghrib/nlp.git)
      git -C "$1" remote set-url origin "${url/e1ghrib\/nlp/e1ghrib/darija-translator}" ;;
  esac
}

fetch_code() {
  if ! command -v git >/dev/null; then
    say "Installation de git"
    apt-get update -qq && apt-get install -y -qq git
  fi
  mkdir -p "$WORKSPACE"

  if [ ! -d "$DIR/.git" ]; then
    [ ! -e "$DIR" ] || [ -z "$(ls -A "$DIR")" ] || die "$DIR existe mais n'est pas un dépôt git. Renommez-le, puis relancez."
    say "Première installation dans $DIR"
    git clone -q --branch "$BRANCH" "$REPO_URL" "$DIR"
    echo "Version : $(git -C "$DIR" log -1 --format='%h %s')"
    return
  fi

  say "Recherche de mises à jour dans $DIR"
  update_remote "$DIR"
  git -C "$DIR" fetch -q origin "+refs/heads/$BRANCH:refs/remotes/origin/$BRANCH"
  local old new
  old="$(git -C "$DIR" rev-parse HEAD)"
  new="$(git -C "$DIR" rev-parse "origin/$BRANCH")"
  if [ "$old" = "$new" ]; then
    echo "Déjà à jour : $(git -C "$DIR" log -1 --format='%h %s')"
    return
  fi

  # Rien n'est perdu : fichiers modifiés sur l'instance -> stash ; commits locaux -> branche de sauvegarde.
  # outputs/ (modèle, scores) est ignoré par git et n'est jamais touché.
  local tag="vast-$(date +%Y%m%d-%H%M%S)"
  if [ -n "$(git -C "$DIR" status --porcelain)" ]; then
    git -C "$DIR" -c user.name=vast -c user.email=vast@localhost stash push -q -u -m "$tag"
    echo "Vos modifications locales sont mises de côté. Pour les reprendre : git -C $DIR stash pop"
  fi
  if ! git -C "$DIR" merge-base --is-ancestor "$old" "$new"; then
    git -C "$DIR" branch "$tag" "$old"
    echo "Vos commits locaux sont gardés dans la branche $tag"
  fi
  git -C "$DIR" checkout -q -B "$BRANCH" "origin/$BRANCH"
  echo "Mis à jour : ${old:0:7} -> ${new:0:7}"
  git -C "$DIR" log --oneline -n 10 "$old..$new"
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

needs_token() {                  # inutile si le modèle présent est déjà en ligne et qu'aucun entraînement n'est demandé
  [ "${HF_UPLOAD:-1}" != "0" ] || return 1
  [ "${SKIP_TRAIN:-0}" != "1" ] || return 1
  [ "${RETRAIN:-0}" = "1" ] || [ -n "${PROFILE:-}" ] || [ ! -s "$DIR/outputs/hub_version" ]
}

follow() {
  if [ -t 1 ]; then
    echo "Suivi en direct (Ctrl+C arrête l'affichage, pas le calcul)"
    tail -n +1 -f "$LOG"
  fi
}

show_link() {
  grep -hoE "https://[a-z0-9-]+\.gradio\.live" "$LOG" 2>/dev/null | tail -1 | grep . \
    || echo "Pas encore de lien : la démo démarre à la fin de l'exécution. Suivi : bash $DIR/train.sh logs"
}

launch() {                       # démarre run_steps.sh en arrière-plan, avec les options déjà exportées
  stop_all                       # libère le GPU occupé par l'ancienne démo
  say "Lancement (journal : $LOG)"
  cd "$DIR"
  : > "$LOG"
  setsid nohup bash scripts/run_steps.sh >> "$LOG" 2>&1 </dev/null &
  echo $! > "$PID_FILE"
}

main() {                         # $1 = train | upload, puis les arguments de la personne
  local cmd="$1" script="$DIR/$1.sh"
  shift
  case "${1:-}" in
    logs|link|stop|update) cmd="$1" ;;
    "") ;;
    *) die "argument inconnu : $1 (possibles : logs, link, stop, update)" ;;
  esac
  case "$cmd" in
    logs) [ -f "$LOG" ] || die "aucune exécution pour l'instant"; tail -n 50 -f "$LOG"; return ;;
    link) show_link; return ;;
    stop) stop_all; echo "Arrêté."; return ;;
  esac

  # Le code n'est jamais changé pendant un entraînement : Python charge des fichiers en cours de route.
  if [ -n "$(run_pid || true)" ]; then
    if [ "${RESTART:-0}" != "1" ]; then
      say "Une exécution est déjà en cours : rien n'a été modifié"
      echo "Suivre : bash $script logs"
      echo "L'interrompre et repartir avec le nouveau code : RESTART=1 bash $script"
      return
    fi
    say "Arrêt de l'exécution en cours"
    stop_all
  fi

  if [ "${VAST_FETCHED:-0}" != "1" ]; then
    fetch_code
    [ "$cmd" = "update" ] && return
    # La suite est faite par la version de ce script qui vient d'être récupérée.
    VAST_FETCHED=1 WORKSPACE="$WORKSPACE" exec bash "$script" "$@" </dev/null
  fi

  case "$cmd" in
    upload)
      ask_token
      [ -n "${HF_TOKEN:-}" ] || die "l'envoi a besoin d'un token de type Write."
      cd "$DIR"
      "$(command -v python || command -v python3)" scripts/model_versions.py push      # le même Python que run_steps.sh
      return ;;
    train)
      if needs_token; then ask_token; fi ;;
  esac

  launch
  echo "Lien de la démo, à la fin : bash $script link"
  follow
}

