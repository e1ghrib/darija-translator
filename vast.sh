#!/usr/bin/env bash
# Traducteur darija sur Vast.ai : un seul script pour la première installation ET les mises à jour.
#
#   curl -fsSL https://raw.githubusercontent.com/e1ghrib/nlp/main/vast.sh | bash
#
# Première fois : télécharge le code, installe, entraîne, évalue, puis lance la démo.
# Fois suivantes : récupère les modifications de GitHub et relance la démo, sans refaire l'entraînement.
#
#   bash vast.sh            télécharger ou mettre à jour, puis exécuter
#   bash vast.sh update     télécharger ou mettre à jour seulement
#   bash vast.sh logs       suivre l'exécution (Ctrl+C arrête l'affichage, pas le calcul)
#   bash vast.sh link       afficher le lien public de la démo
#   bash vast.sh stop       arrêter l'entraînement et la démo
#
# Options, à placer avant "bash" :
#   PROFILE=quick|fast|standard|best   taille du modèle (défaut : standard)
#   RETRAIN=1    refaire l'entraînement même si un modèle existe
#   RESTART=1    interrompre une exécution en cours et repartir avec le nouveau code
#   HF_TOKEN=hf_...   corpus protégés | SERVE=api | LLM=1 : voir README.md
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
    run|update) ;;
    *) die "commande inconnue : $cmd (run, update, logs, link, stop)" ;;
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
    VAST_FETCHED=1 WORKSPACE="$WORKSPACE" exec bash "$DIR/vast.sh" "$cmd" </dev/null
  fi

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
