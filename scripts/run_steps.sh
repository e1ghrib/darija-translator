#!/usr/bin/env bash
# Install, prepare data, fine-tune, evaluate, then upload the model to Hugging Face. Normally started by train.sh.
# A trained model that was never uploaded is moved to outputs-<date>/ before the new one takes its place.
#   PROFILE=quick|fast|standard|best   LLM=1   MADAR_DIR=/path
#   HF_TOKEN=...  HF_REPO=user/name  HF_UPLOAD=0   upload of the trained model (scripts/model_versions.py)
#   STEPS="prepare evaluate"           run only these pipeline steps: no upload. "evaluate" alone scores the model again
#   GATED=0                            prepare the data without the token, so without the gated datasets
#   PIPELINE_ARGS="--no-seq2seq"       extra options for pipeline.py
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=outputs/nllb_finetuned
MARK=outputs/trained_profile                  # written once training has finished
export HF_HOME="${HF_HOME:-$(dirname "$PWD")/hf_cache}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

# Python 3 is "python" in the Vast PyTorch templates, sometimes only "python3" elsewhere.
command -v python >/dev/null || python() { python3 "$@"; }

echo "== install"
python -m pip install -q -r requirements.txt
python -c "import torch; print('GPU:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

keep_model() {                   # a "quick" test model is not worth keeping, an uploaded one is on Hugging Face
  local kept f
  if [ ! -f "$MODEL/config.json" ] || [ -s outputs/hub_version ] || [ "$(cat "$MARK" 2>/dev/null)" = "quick" ]; then return 0; fi
  kept="outputs-$(date +%Y%m%d-%H%M%S)"
  mkdir "$kept"
  for f in "$MODEL" "$MARK" outputs/results.* outputs/leaderboard.json outputs/predictions; do
    if [ -e "$f" ]; then mv "$f" "$kept/"; fi
  done
  echo "== the previous model was never uploaded: kept in $kept/"
}

# An evaluation alone uses the profile of the model that is here.
PROFILE="${PROFILE:-${STEPS:+$(cat "$MARK" 2>/dev/null || true)}}"; PROFILE="${PROFILE:-standard}"
steps="${STEPS:-prepare train evaluate}"

EXTRA="${PIPELINE_ARGS:-}"
[ "${LLM:-0}" = "1" ] && EXTRA="$EXTRA --llm"
[ -n "${MADAR_DIR:-}" ] && EXTRA="$EXTRA --madar-dir $MADAR_DIR"
for step in $steps; do
  echo "== $step (profile $PROFILE)"
  if [ "$step" = "train" ]; then keep_model; rm -f "$MARK" outputs/results.md outputs/hub_version; fi
  # shellcheck disable=SC2086
  if [ "$step" = "evaluate" ]; then            # hours of training are not lost because of the scores
    python pipeline.py "$step" --profile "$PROFILE" $EXTRA || echo "== WARNING: the evaluation failed, see above"
  elif [ "$step" = "prepare" ] && [ "${GATED:-1}" = "0" ]; then
    ( unset HF_TOKEN; export HF_HUB_DISABLE_IMPLICIT_TOKEN=1; python pipeline.py "$step" --profile "$PROFILE" $EXTRA )
  else
    python pipeline.py "$step" --profile "$PROFILE" $EXTRA
  fi
  [ "$step" = "train" ] && echo "$PROFILE" > "$MARK"
done
[ -f outputs/results.md ] && { echo "== results"; cat outputs/results.md; }
if [ -n "${STEPS:-}" ]; then echo "== finished: $STEPS"; exit 0; fi

if [ "${HF_UPLOAD:-1}" != "0" ] && [ -n "${HF_TOKEN:-}" ]; then
  echo "== upload to Hugging Face"
  python scripts/model_versions.py push || echo "== WARNING: upload failed, the model is still in outputs/. Retry: bash upload.sh"
fi
echo "== finished"
