#!/usr/bin/env bash
# Traducteur darija sur Vast.ai : un seul script pour la première installation ET les mises à jour.
#
#   curl -fsSL https://raw.githubusercontent.com/e1ghrib/nlp/main/vast.sh | bash
#
# Première fois : télécharge le code, demande le token Hugging Face, installe, entraîne, évalue, envoie le modèle
# sur Hugging Face (v1, puis v2 au prochain entraînement...), puis lance la démo.
# Fois suivantes : récupère les modifications de GitHub et relance la démo, sans refaire l'entraînement.
#
#   bash vast.sh            télécharger ou mettre à jour, puis exécuter
#   bash vast.sh update     télécharger ou mettre à jour seulement
#   bash vast.sh upload     envoyer sur Hugging Face le modèle déjà entraîné
#   bash vast.sh deploy v2  lancer la démo avec une version enregistrée, sans entraînement (sans numéro : la dernière)
#   bash vast.sh logs       suivre l'exécution (Ctrl+C arrête l'affichage, pas le calcul)
#   bash vast.sh link       afficher le lien public de la démo
#   bash vast.sh stop       arrêter l'entraînement et la démo
#
# Options, à placer avant "bash" :
#   PROFILE=quick|fast|standard|best   taille du modèle (défaut : standard)
#   RETRAIN=1    refaire l'entraînement même si un modèle existe
#   RESTART=1    interrompre une exécution en cours et repartir avec le nouveau code
#   HF_REPO=elghrib/darija   nom du dépôt Hugging Face | HF_UPLOAD=0   ne pas envoyer le modèle
#   HF_TOKEN=...   évite la question du token | SERVE=api | LLM=1 : voir README.md
#   BRANCH=main | WORKSPACE=/workspace

set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/e1ghrib/nlp.git}"
BRANCH="${BRANCH:-main}"
if [ -z "${WORKSPACE:-}" ]; then
  if [ -d /workspace ]; then WORKSPACE=/workspace; else WORKSPACE="$HOME"; fi
fi
DIR="$WORKSPACE/nlp"
LOG="$DIR/run.log"
PID_FILE="$DIR/.run.pid"

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nERREUR : %s\n' "$*" >&2; exit 1; }

run_pid() {                      # PID de run_vast.sh s'il tourne encore
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  [ -n "$pid" ] && ps -o args= -p "$pid" 2>/dev/null | grep -q "run_vast.sh" && echo "$pid"
}

stop_all() {                     # entraînement et démo : tout est dans le même groupe de processus
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [ -n "$pid" ] && ps -eo pgid=,args= | awk -v g="$pid" '$1 == g' | grep -qE "run_vast|pipeline.py|app_gradio|app_api|cloudflared"; then
    kill -TERM -- "-$pid" 2>/dev/null || true
    sleep 3
    kill -KILL -- "-$pid" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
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

  say "Recherche de mises à jour"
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

check_token() {                  # $1 = write | read ; définit HF_REPO. Codes : 0 bon, 1 refusé, 2 pas de droit d'écriture
  local me user role code org="" name
  me="$(hf_api /api/whoami-v2 2>/dev/null || true)"
  user="$(printf '%s' "$me" | json 'd["name"]')"
  [ -n "$user" ] || return 1
  role="$(printf '%s' "$me" | json 'd["auth"]["accessToken"]["role"]')"
  name="${HF_REPO:-elghrib/darija}"
  case "$name" in */*) ;; *) name="$user/$name" ;; esac
  export HF_REPO="$name"
  [ "$1" = "read" ] && return 0
  [ "$role" = "read" ] && return 2
  # Créer le dépôt maintenant prouve le droit d'écriture avant des heures de calcul (409 : il existe déjà).
  [ "${name%%/*}" = "$user" ] || org=", \"organization\": \"${name%%/*}\""
  code="$(hf_api /api/repos/create -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' \
    -d "{\"name\": \"${name#*/}\", \"private\": true$org}" 2>/dev/null || true)"
  case "$code" in 200|201|409) return 0 ;; *) return 2 ;; esac
}

ask_token() {                    # $1 = write | read. Sans token valable : HF_UPLOAD=0
  local need="$1" status kind=Write tty=0
  [ "$need" = "read" ] && kind=Read
  { : < /dev/tty; } 2>/dev/null && tty=1
  while true; do
    if [ -z "${HF_TOKEN:-}" ] && [ "$tty" = 1 ]; then
      say "Token Hugging Face (type $kind) : https://huggingface.co/settings/tokens"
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
    status=0; check_token "$need" || status=$?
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
  grep -hoE "https://[a-z0-9-]+\.(gradio\.live|trycloudflare\.com)" "$LOG" 2>/dev/null | grep -v "//api\." | tail -1 | grep . \
    || echo "Pas encore de lien : la démo démarre à la fin de l'exécution. Suivi : bash $DIR/vast.sh logs"
}

main() {
  local cmd="${1:-run}"
  case "$cmd" in
    logs) [ -f "$LOG" ] || die "aucune exécution pour l'instant"; tail -n 50 -f "$LOG"; return ;;
    link) show_link; return ;;
    stop) stop_all; echo "Arrêté."; return ;;
    run|update|upload|deploy) ;;
    *) die "commande inconnue : $cmd (run, update, upload, deploy, logs, link, stop)" ;;
  esac

  # Le code n'est jamais changé pendant un entraînement : Python charge des fichiers en cours de route.
  if [ -n "$(run_pid || true)" ]; then
    if [ "${RESTART:-0}" != "1" ]; then
      say "Une exécution est déjà en cours : rien n'a été modifié"
      echo "Suivre : bash $DIR/vast.sh logs"
      echo "L'interrompre et repartir avec le nouveau code : RESTART=1 bash $DIR/vast.sh"
      return
    fi
    say "Arrêt de l'exécution en cours"
    stop_all
  fi

  if [ "${VAST_FETCHED:-0}" != "1" ]; then
    fetch_code
    [ "$cmd" = "update" ] && return
    # La suite est faite par la version de ce script qui vient d'être récupérée.
    VAST_FETCHED=1 WORKSPACE="$WORKSPACE" exec bash "$DIR/vast.sh" "$@" </dev/null
  fi

  case "$cmd" in
    upload)
      ask_token write
      [ -n "${HF_TOKEN:-}" ] || die "l'envoi a besoin d'un token de type Write."
      cd "$DIR"
      "$(command -v python || command -v python3)" scripts/hub.py push      # le même Python que run_vast.sh
      return ;;
    deploy)
      ask_token read
      [ -n "${HF_TOKEN:-}" ] || die "le dépôt du modèle est privé : un token est nécessaire."
      export DEPLOY="${2:-latest}" ;;
    run)
      if needs_token; then ask_token write; fi ;;
  esac

  stop_all                       # libère le GPU occupé par l'ancienne démo
  say "Lancement (journal : $LOG)"
  cd "$DIR"
  : > "$LOG"
  setsid nohup bash run_vast.sh >> "$LOG" 2>&1 </dev/null &
  echo $! > "$PID_FILE"
  echo "Lien de la démo, à la fin : bash $DIR/vast.sh link"
  follow
}

main "$@"; exit
