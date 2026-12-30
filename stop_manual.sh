#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"

echo "Stopping cloudflared, Streamlit, and PostgreSQL..."
pkill -f "cloudflared tunnel" >/dev/null 2>&1 || true
if [[ -f streamlit.pid ]]; then
  kill "$(cat streamlit.pid)" >/dev/null 2>&1 || true
  rm -f streamlit.pid
fi
pkill -f "streamlit run chat_ui.py" >/dev/null 2>&1 || true
if command -v podman-compose >/dev/null 2>&1; then
  podman-compose stop >/dev/null 2>&1 || true
elif docker compose version >/dev/null 2>&1; then
  docker compose stop >/dev/null 2>&1 || true
fi
echo "All Medicaid RAG services stopped."
