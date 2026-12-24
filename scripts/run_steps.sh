#!/usr/bin/env bash
# Install, prepare data, fine-tune, evaluate, upload the model to Hugging Face, then start the demo. Normally started by train.sh or deploy.sh,
# which also download / update the code. A model that is already trained is kept unless RETRAIN=1 or another PROFILE is asked.
#   PROFILE=quick|fast|standard|best   SERVE=gradio|api   LLM=1   RETRAIN=1   SKIP_TRAIN=1   MADAR_DIR=/path
#   HF_TOKEN=...  HF_REPO=user/name  HF_UPLOAD=0   upload of the trained model (scripts/model_versions.py)
#   DEPLOY=v2|latest                   download that version instead of training
#   STEPS="prepare evaluate"           run only these pipeline steps: no upload, no demo (used by menu.sh)
#   GATED=0                            prepare the data without the token, so without the gated datasets
#   PIPELINE_ARGS="--no-seq2seq"       extra options for pipeline.py
set -euo pipefail
cd "$(dirname "$0")/.."
SERVE="${SERVE:-gradio}"
MODEL=outputs/nllb_finetuned
MARK=outputs/trained_profile                  # written once training has finished
export HF_HOME="${HF_HOME:-$(dirname "$PWD")/hf_cache}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

# Python 3 is "python" in the Vast PyTorch templates, sometimes only "python3" elsewhere.
command -v python >/dev/null || python() { python3 "$@"; }

echo "== install"
python -m pip install -q -r requirements.txt
python -c "import torch; print('GPU:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

if [ -n "${DEPLOY:-}" ]; then
  echo "== download the model ($DEPLOY)"
  version="$DEPLOY"; [ "$version" = "latest" ] && version=""
  python scripts/model_versions.py pull $version
  SKIP_TRAIN=1
fi

done_profile="$(cat "$MARK" 2>/dev/null || true)"
steps="prepare train evaluate"
if [ "${SKIP_TRAIN:-0}" = "1" ]; then
  steps=""
elif [ "${RETRAIN:-0}" != "1" ] && [ -f "$MODEL/config.json" ] && [ -n "$done_profile" ]; then
  # No PROFILE given: keep whatever was trained, except the "quick" smoke test.
  wanted="${PROFILE:-$done_profile}"
  [ -z "${PROFILE:-}" ] && [ "$done_profile" = "quick" ] && wanted=standard
  if [ "$wanted" = "$done_profile" ]; then
    PROFILE="$done_profile"
    echo "== model '$done_profile' already trained: kept (RETRAIN=1 to train again)"
    steps=""
    [ -f outputs/results.md ] || steps="evaluate"
  fi
fi
PROFILE="${PROFILE:-${STEPS:+$done_profile}}"; PROFILE="${PROFILE:-standard}"
steps="${STEPS:-$steps}"

EXTRA="${PIPELINE_ARGS:-}"
[ "${LLM:-0}" = "1" ] && EXTRA="$EXTRA --llm"
[ -n "${MADAR_DIR:-}" ] && EXTRA="$EXTRA --madar-dir $MADAR_DIR"
for step in $steps; do
  echo "== $step (profile $PROFILE)"
  [ "$step" = "train" ] && rm -f "$MARK" outputs/results.md outputs/hub_version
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

if [ "${HF_UPLOAD:-1}" != "0" ] && [ -n "${HF_TOKEN:-}" ] && [ "${SKIP_TRAIN:-0}" != "1" ]; then
  echo "== upload to Hugging Face"
  python scripts/model_versions.py push || echo "== WARNING: upload failed, the model is still in outputs/. Retry: bash upload.sh"
fi
# The public demo does not need the token when it serves the local model.
if [ -f "$MODEL/config.json" ] && [ -z "${DARIJA_MT_MODEL:-}${DARIJA_MT_ENGINE:-}" ]; then unset HF_TOKEN; fi

echo "== demo ($SERVE)"
bash scripts/start_demo.sh "$SERVE"
