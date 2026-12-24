#!/usr/bin/env bash
# Envoyer sur Hugging Face le modèle déjà entraîné sur cette machine, comme nouvelle version. train.sh le fait déjà
# tout seul : ce script sert si l'envoi a échoué ou a été refusé.
#
#   curl -fsSL https://raw.githubusercontent.com/e1ghrib/darija-translator/main/upload.sh | bash
#
# Aussi : bash upload.sh logs (suivre) | link (lien de la démo) | stop (tout arrêter) | update (mettre à jour le code)
set -euo pipefail
here="$(dirname "${BASH_SOURCE[0]:-}")"
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "$here/scripts/common.sh" ]; then
  code="$(cat "$here/scripts/common.sh")"
else                             # lancé par "curl ... | bash" : le reste du code n'est pas encore là
  code="$(curl -fsSL "${RAW_URL:-https://raw.githubusercontent.com/e1ghrib/darija-translator/${BRANCH:-main}}/scripts/common.sh")"
fi
eval "$code"; main upload "$@"; exit
