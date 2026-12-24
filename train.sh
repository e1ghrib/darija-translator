#!/usr/bin/env bash
# Entraîner le modèle sur Vast.ai : télécharge ou met à jour le code, entraîne, évalue, envoie le modèle sur Hugging Face
# (v1, puis v2 au prochain entraînement...) et lance la démo.
#
#   curl -fsSL https://raw.githubusercontent.com/e1ghrib/darija-translator/main/train.sh | bash
#
# Un modèle déjà entraîné est gardé : RETRAIN=1 pour refaire l'entraînement.
# Options, à placer avant "bash" : PROFILE=quick|fast|standard|best  RETRAIN=1  RESTART=1  HF_UPLOAD=0  (voir README.md)
#
# Aussi : bash train.sh logs (suivre) | link (lien de la démo) | stop (tout arrêter) | update (mettre à jour le code)
set -euo pipefail
here="$(dirname "${BASH_SOURCE[0]:-}")"
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "$here/scripts/common.sh" ]; then
  code="$(cat "$here/scripts/common.sh")"
else                             # lancé par "curl ... | bash" : le reste du code n'est pas encore là
  code="$(curl -fsSL "${RAW_URL:-https://raw.githubusercontent.com/e1ghrib/darija-translator/${BRANCH:-main}}/scripts/common.sh")"
fi
eval "$code"; main train "$@"; exit
