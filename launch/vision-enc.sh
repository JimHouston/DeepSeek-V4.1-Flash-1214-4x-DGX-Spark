#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1214 Vision Encoder Sidecar (127.0.0.1 TCP, --idle-unload-s 30).
# Zero text-path overhead: idles at 0 MB VRAM after 30 s and uses ~0.95 GiB only while encoding images.
# Supports both Docker (VISION_IMAGE) and native Python (torch + pillow + safetensors).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="${ENV_FILE:-$ROOT/launch/.env}"
[[ -f "$ENV_FILE" ]] && source "$ENV_FILE"

TOKENIZER="${TOKENIZER:-$HOME/deepseek-1214/data/ckpt-official/tokenizer.json}"
CKPT_DIR="${CKPT_DIR:-$(dirname "$TOKENIZER")}"
VISION_PORT="${VISION_PORT:-18950}"
VISION_IDLE_UNLOAD_S="${VISION_IDLE_UNLOAD_S:-30}"
VISION_PRELOAD="${VISION_PRELOAD:-0}"
VISION_MODE="${VISION_MODE:-auto}" # auto | docker | python
VISION_IMAGE="${VISION_IMAGE:-nvcr.io/nvidia/pytorch:25.09-py3}"
VISION_PYTHON="${VISION_PYTHON:-python3}"

if (echo >/dev/tcp/127.0.0.1/"$VISION_PORT") >/dev/null 2>&1; then
  echo "dsgx10-vision already listening on 127.0.0.1:$VISION_PORT"
  exit 0
fi

if [[ ! -f "$CKPT_DIR/model.safetensors.index.json" ]]; then
  echo "ERROR: Missing $CKPT_DIR/model.safetensors.index.json (point CKPT_DIR to a full HF checkpoint or run ./scripts/extract_vision_safetensors.py --out \"$CKPT_DIR\")." >&2
  exit 1
fi

use_docker=0
if [[ "$VISION_MODE" == "docker" ]]; then
  use_docker=1
elif [[ "$VISION_MODE" == "auto" ]]; then
  if command -v docker >/dev/null 2>&1 && docker image inspect "$VISION_IMAGE" >/dev/null 2>&1; then
    use_docker=1
  fi
fi

if [[ "$use_docker" == "1" ]]; then
  if docker ps --format '{{.Names}}' | grep -qx dsgx10-vision; then
    echo "dsgx10-vision container already running"
  else
    docker rm -f dsgx10-vision >/dev/null 2>&1 || true
    docker run -d --name dsgx10-vision --restart unless-stopped --gpus all --net=host --memory=6g \
      -e VISION_PRELOAD="$VISION_PRELOAD" -e PYTHONUNBUFFERED=1 \
      -v "$CKPT_DIR:/model:ro" \
      -v "$ROOT/tools/vision:/app:ro" \
      --entrypoint python3 \
      "$VISION_IMAGE" \
      /app/vision_encoder.py --host 127.0.0.1 --port "$VISION_PORT" --model /model --idle-unload-s "$VISION_IDLE_UNLOAD_S"
  fi
else
  mkdir -p "$HOME/.cache/dsgb10"
  PID_FILE="$HOME/.cache/dsgb10/vision-enc.pid"
  LOG_FILE="$HOME/.cache/dsgb10/vision-enc.log"
  VISION_PRELOAD="$VISION_PRELOAD" PYTHONUNBUFFERED=1 \
    nohup "$VISION_PYTHON" "$ROOT/tools/vision/vision_encoder.py" \
      --host 127.0.0.1 --port "$VISION_PORT" --model "$CKPT_DIR" --idle-unload-s "$VISION_IDLE_UNLOAD_S" \
      >"$LOG_FILE" 2>&1 &
  echo $! > "$PID_FILE"
fi

for _ in $(seq 1 90); do
  if (echo >/dev/tcp/127.0.0.1/"$VISION_PORT") >/dev/null 2>&1; then
    echo "dsgx10-vision ready on 127.0.0.1:$VISION_PORT (idle-unload=${VISION_IDLE_UNLOAD_S}s)"
    exit 0
  fi
  if [[ "$use_docker" == "1" ]] && ! docker ps --format '{{.Names}}' | grep -qx dsgx10-vision; then
    docker logs dsgx10-vision 2>&1 | tail -n 40 >&2
    exit 1
  fi
  sleep 1
done

echo "ERROR: Timed out waiting for dsgx10-vision on 127.0.0.1:$VISION_PORT" >&2
exit 1
