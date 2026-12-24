#!/usr/bin/env bash
# Upload the model already trained on this machine to Hugging Face, as a new version. train.sh already does it:
# this script is for an upload that failed or was refused.
#
#   bash upload.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/scripts/common.sh"

main() {
  [ $# = 0 ] || die "unknown argument: $1"
  need_idle || return 0
  ask_token write
  [ -n "${HF_TOKEN:-}" ] || die "the upload needs a token of type Write."
  cd "$DIR"
  "$(command -v python || command -v python3)" scripts/model_versions.py push      # the same Python as run_steps.sh
}

main "$@"; exit
