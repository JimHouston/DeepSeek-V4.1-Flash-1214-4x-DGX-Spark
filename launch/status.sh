#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="${ENV_FILE:-$ROOT/launch/.env}"
[[ -f "$ENV_FILE" ]] && source "$ENV_FILE"
export FLEET="${FLEET_CONF:-${FLEET:-$ROOT/fleet/homelab.conf}}"
exec "$ROOT/engine/server/service.sh" status "$@"
