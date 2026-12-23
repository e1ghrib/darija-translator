#!/usr/bin/env bash
# Lancer la démo avec un modèle enregistré sur Hugging Face, sans entraînement.
#
#   curl -fsSL https://raw.githubusercontent.com/e1ghrib/nlp/main/deploy.sh | bash              la dernière version
#   curl -fsSL https://raw.githubusercontent.com/e1ghrib/nlp/main/deploy.sh | bash -s v1        une version choisie
#
# Aussi : bash deploy.sh logs (suivre) | link (lien de la démo) | stop (tout arrêter) | update (mettre à jour le code)
set -euo pipefail
here="$(dirname "${BASH_SOURCE[0]:-}")"
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "$here/scripts/common.sh" ]; then
  code="$(cat "$here/scripts/common.sh")"
else                             # lancé par "curl ... | bash" : le reste du code n'est pas encore là
  code="$(curl -fsSL "${RAW_URL:-https://raw.githubusercontent.com/e1ghrib/nlp/${BRANCH:-main}}/scripts/common.sh")"
fi
eval "$code"; main deploy "$@"; exit
