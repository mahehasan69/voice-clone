#!/usr/bin/env bash
# =====================================================================
#  Voice cloning — F5-TTS (zero-shot) with a web UI.
#  Runs on a host venv with PyTorch cu128 (Blackwell / sm_120 compatible),
#  exposes the F5-TTS Gradio studio via a Cloudflare quick tunnel.
#  Upload a ~15-30s clip of your voice -> type text -> hear it in your voice.
#  Idempotent.
# =====================================================================
set -euo pipefail
WS="${WORKSPACE:-$HOME/workspace}"
VENV="$WS/f5tts-venv"
PORT=7861

sudo apt-get update -qq 2>/dev/null || true
sudo apt-get install -y -qq git ffmpeg python3-venv 2>/dev/null || true

# venv + torch cu128 (Blackwell-compatible)
[ -d "$VENV" ] || python3 -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -c "import torch" 2>/dev/null || pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# F5-TTS
python -c "import f5_tts" 2>/dev/null || pip install -q f5-tts

# launch the Gradio voice-clone studio
fuser -k ${PORT}/tcp 2>/dev/null || true; sleep 2
setsid nohup f5-tts_infer-gradio --host 0.0.0.0 --port $PORT > "$WS/f5tts.log" 2>&1 < /dev/null &
echo "[*] F5-TTS starting on :$PORT ..."

# public URL via Cloudflare quick tunnel
CF="$(command -v cloudflared || echo "$HOME/cloudflared")"
if [ ! -x "$CF" ]; then
  curl -sL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o "$HOME/cloudflared"
  chmod +x "$HOME/cloudflared"; CF="$HOME/cloudflared"
fi
pkill -f "cloudflared tunnel --url http://localhost:$PORT" 2>/dev/null || true
setsid nohup "$CF" tunnel --url http://localhost:$PORT --no-autoupdate > "$WS/f5tts-tunnel.log" 2>&1 < /dev/null &
for i in $(seq 1 30); do
  U=$(grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" "$WS/f5tts-tunnel.log" | head -1)
  [ -n "$U" ] && { echo "PUBLIC URL: $U"; break; }
  sleep 3
done
echo "[+] Done. Upload a ~15-30s clip of your voice in the UI, type text, generate."
