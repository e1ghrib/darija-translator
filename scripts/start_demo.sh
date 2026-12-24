#!/usr/bin/env bash
# Start the Gradio demo on port 7860, with a public https://xxxx.gradio.live link. Usage: bash scripts/start_demo.sh
set -euo pipefail
cd "$(dirname "$0")/.."
pkill -f app_gradio.py 2>/dev/null || true
DARIJA_MT_SHARE=1 nohup python app_gradio.py > app.log 2>&1 &
APP=$!
echo "Starting Gradio... (log: app.log)"
for i in $(seq 1 60); do
  if grep -q "gradio.live" app.log 2>/dev/null; then grep -o "https://[a-z0-9-]*\.gradio\.live" app.log | tail -1; exit 0; fi
  if grep -qi "could not create share link\|share link.*fail" app.log 2>/dev/null; then
    echo "Gradio could not create the public link (see app.log). The demo still runs on port 7860 (Vast: IP Port Info)."
    echo "To try the link again: bash scripts/start_demo.sh"; exit 0; fi
  kill -0 $APP 2>/dev/null || { echo "The demo stopped with an error:"; tail -20 app.log; exit 1; }
  sleep 5
done
echo "No gradio.live link after 5 minutes: check app.log. To try again: bash scripts/start_demo.sh"
