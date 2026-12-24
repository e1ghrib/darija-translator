#!/usr/bin/env bash
# Entraîner le modèle : prépare les données, entraîne, évalue, puis envoie le modèle sur Hugging Face
# (v1, puis v2 au prochain entraînement...). Utilise le code de ce dossier, tel qu'il est :
#
#   git pull && bash train.sh
#
# Options, à placer avant "bash" : PROFILE=quick|fast|standard|best  HF_UPLOAD=0  (voir README.md)
#
# Aussi : bash train.sh logs (suivre) | stop (arrêter)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/scripts/common.sh"
main train "$@"; exit
