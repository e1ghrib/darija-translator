#!/usr/bin/env bash
# Start the demo. Usage: bash scripts/start_demo.sh [gradio|api]
#   gradio : Gradio app with a public https://xxxx.gradio.live link (port 7860)
#   api    : FastAPI page on port 8000 + a free Cloudflare quick tunnel (https://xxxx.trycloudflare.com)
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-gradio}"
pkill -f app_gradio.py 2>/dev/null || true
pkill -f app_api.py 2>/dev/null || true
if [ "$MODE" = "gradio" ]; then
  DARIJA_MT_SHARE=1 nohup python app_gradio.py > app.log 2>&1 &
  APP=$!
  echo "Starting Gradio... (log: app.log)"
  for i in $(seq 1 60); do
    if grep -q "gradio.live" app.log 2>/dev/null; then grep -o "https://[a-z0-9-]*\.gradio\.live" app.log | tail -1; exit 0; fi
    if grep -qi "could not create share link\|share link.*fail" app.log 2>/dev/null; then
      echo "Gradio share link not available: switching to FastAPI + Cloudflare tunnel."; exec bash "$0" api; fi
    kill -0 $APP 2>/dev/null || { echo "The demo stopped with an error:"; tail -20 app.log; exit 1; }
    sleep 5
  done
  echo "No gradio.live link after 5 minutes: check app.log, or run: bash scripts/start_demo.sh api"
else
  nohup python app_api.py > app.log 2>&1 &
  APP=$!
  echo "Starting FastAPI on port 8000... (log: app.log)"
  until curl -s localhost:8000/api/health >/dev/null 2>&1; do
    kill -0 $APP 2>/dev/null || { echo "The demo stopped with an error:"; tail -20 app.log; exit 1; }
    sleep 3
  done
  if ! command -v cloudflared >/dev/null; then
    curl -sL -o /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
    chmod +x /usr/local/bin/cloudflared
  fi
  pkill -f "cloudflared tunnel" 2>/dev/null || true
  nohup cloudflared tunnel --url http://localhost:8000 > tunnel.log 2>&1 &
  for i in $(seq 1 30); do
    URL=$(grep -o "https://[a-z0-9-]*\.trycloudflare\.com" tunnel.log | grep -v "//api\." | head -1 || true)
    [ -n "$URL" ] && { echo "Public link: $URL"; exit 0; }
    sleep 2
  done
  echo "Tunnel did not start (see tunnel.log). The page is still on port 8000 (Vast: IP Port Info)."
fi
