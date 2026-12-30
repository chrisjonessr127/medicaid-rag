#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"

MODE="local"
DETACH="false"
for arg in "$@"; do
  case "$arg" in
    --detach) DETACH="true" ;;
    --lan|--tunnel|--quick-tunnel|local) MODE="$arg" ;;
    *)
      echo "Unknown option: $arg (expected: local, --lan, --tunnel, --quick-tunnel, --detach)" >&2
      exit 1
      ;;
  esac
done

# Load .env safely (without echoing secrets)
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

# Auto-detect Ollama on localhost or WSL2 default gateway if unset
if [[ -z "${OLLAMA_HOST:-}" ]]; then
  GW="$(ip route show | awk '/default/ {print $3}')"
  if curl -sf --max-time 1.5 "http://127.0.0.1:11434/api/tags" >/dev/null 2>&1; then
    export OLLAMA_HOST="http://127.0.0.1:11434"
  else
    export OLLAMA_HOST="http://${GW}:11434"
  fi
fi

# Validate passcode for any non-local mode
if [[ "$MODE" == "--lan" || "$MODE" == "--tunnel" || "$MODE" == "--quick-tunnel" ]]; then
  if [[ -z "${APP_ACCESS_PASSCODE:-}" || "${APP_ACCESS_PASSCODE}" == "CHANGE_ME" ]]; then
    echo "ERROR: Refusing to expose UI without a strong APP_ACCESS_PASSCODE in .env." >&2
    exit 1
  fi
  export REQUIRE_AUTH="true"
else
  export REQUIRE_AUTH="${REQUIRE_AUTH_LOCAL:-false}"
fi

echo "[1/3] Starting PostgreSQL + pgvector container (127.0.0.1:${POSTGRES_PORT:-5432})..."
if command -v podman-compose >/dev/null 2>&1; then
  COMPOSE_CMD="podman-compose"
  EXEC_CMD="podman"
elif docker compose version >/dev/null 2>&1; then
  COMPOSE_CMD="docker compose"
  EXEC_CMD="docker"
else
  echo "ERROR: Install podman-compose or docker compose." >&2
  exit 1
fi
$COMPOSE_CMD up -d

for _ in $(seq 1 20); do
  if $EXEC_CMD exec medicaid-pgvector pg_isready -U "${POSTGRES_USER:-admin}" -d "${POSTGRES_DB:-medicaid}" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

pkill -f "streamlit run chat_ui.py" >/dev/null 2>&1 || true
pkill -f "cloudflared tunnel" >/dev/null 2>&1 || true

BIND_ADDR="localhost"
if [[ "$MODE" == "--lan" ]]; then
  BIND_ADDR="0.0.0.0"
elif [[ "$MODE" == "--tunnel" || "$MODE" == "--quick-tunnel" ]]; then
  BIND_ADDR="127.0.0.1"
fi

echo "[2/3] Starting Streamlit on ${BIND_ADDR}:8501 (REQUIRE_AUTH=${REQUIRE_AUTH})..."
# shellcheck disable=SC1091
if [[ -f .venv/bin/activate ]]; then
  source .venv/bin/activate
elif [[ -f venv/bin/activate ]]; then
  source venv/bin/activate
else
  echo "ERROR: Create a Python venv (.venv or venv) and install requirements.txt." >&2
  exit 1
fi
nohup streamlit run chat_ui.py \
  --server.address "${BIND_ADDR}" \
  --server.port 8501 \
  --server.headless true \
  --browser.gatherUsageStats false \
  > streamlit.log 2>&1 < /dev/null &
STREAMLIT_PID=$!
echo "$STREAMLIT_PID" > streamlit.pid

HEALTH_OK=0
for _ in $(seq 1 25); do
  if curl -sf "http://127.0.0.1:8501/_stcore/health" >/dev/null 2>&1; then
    HEALTH_OK=1
    break
  fi
  sleep 1
done

if [[ "$HEALTH_OK" -ne 1 ]]; then
  echo "ERROR: Streamlit failed healthcheck. Check streamlit.log." >&2
  cat streamlit.log >&2 || true
  exit 1
fi

if [[ "$MODE" == "--tunnel" ]]; then
  if [[ -z "${CLOUDFLARE_TUNNEL_TOKEN:-}" ]]; then
    echo "ERROR: CLOUDFLARE_TUNNEL_TOKEN is not set in .env." >&2
    exit 1
  fi
  echo "[3/3] Starting named Cloudflare Zero Trust Tunnel (passcode gate ON)..."
  exec cloudflared tunnel run --token "${CLOUDFLARE_TUNNEL_TOKEN}"
elif [[ "$MODE" == "--quick-tunnel" ]]; then
  echo "[3/3] Starting temporary Cloudflare Quick Tunnel (passcode gate ENFORCED)..."
  echo "WARNING: Temporary URL is public; keep APP_ACCESS_PASSCODE private."
  exec cloudflared tunnel --url http://127.0.0.1:8501
else
  echo "[3/3] Air-gapped local mode LIVE (no public tunnel opened)."
  echo "Open in Windows browser: http://localhost:8501  (or http://127.0.0.1:8501)"
  echo "OLLAMA_HOST=${OLLAMA_HOST}"
  if [[ "$DETACH" == "true" ]]; then
    echo "Running detached (PID ${STREAMLIT_PID})."
    exit 0
  fi
  echo "Keep this window/process open while using the assistant. Press Ctrl+C to stop."
  trap 'kill "$STREAMLIT_PID" 2>/dev/null || true; rm -f streamlit.pid' INT TERM
  wait "$STREAMLIT_PID"
fi
