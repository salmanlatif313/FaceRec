#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

exec python3 -m uvicorn camera_ai.web:app --host 0.0.0.0 --port "${PORT:-8088}"
