#!/usr/bin/env bash
# Envoyer sur Hugging Face le modèle déjà entraîné sur cette machine, comme nouvelle version. train.sh le fait déjà
# tout seul : ce script sert si l'envoi a échoué ou a été refusé.
#
#   bash upload.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/scripts/common.sh"
main upload "$@"; exit
