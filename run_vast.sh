#!/usr/bin/env bash
# Install, prepare data, fine-tune, evaluate, then start the demo. Normally started by vast.sh, which also
# downloads / updates the code. A model that is already trained is kept unless RETRAIN=1 or another PROFILE is asked.
#   PROFILE=quick|fast|standard|best   SERVE=gradio|api   LLM=1   RETRAIN=1   SKIP_TRAIN=1   MADAR_DIR=/path
#   PIPELINE_ARGS="--no-seq2seq"       extra options for pipeline.py
set -euo pipefail
cd "$(dirname "$0")"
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
PROFILE="${PROFILE:-standard}"

EXTRA="${PIPELINE_ARGS:-}"
[ "${LLM:-0}" = "1" ] && EXTRA="$EXTRA --llm"
[ -n "${MADAR_DIR:-}" ] && EXTRA="$EXTRA --madar-dir $MADAR_DIR"
for step in $steps; do
  echo "== $step (profile $PROFILE)"
  [ "$step" = "train" ] && rm -f "$MARK" outputs/results.md
  # shellcheck disable=SC2086
  python pipeline.py "$step" --profile "$PROFILE" $EXTRA
  [ "$step" = "train" ] && echo "$PROFILE" > "$MARK"
done
[ -f outputs/results.md ] && { echo "== results"; cat outputs/results.md; }

echo "== demo ($SERVE)"
bash scripts/serve.sh "$SERVE"
