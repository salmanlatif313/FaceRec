#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="$(python3 "$ROOT/scripts/write_deepstream_config.py")"

echo "using config: $CONFIG"
echo "starting DeepStream. Stop with Ctrl+C."
deepstream-app -c "$CONFIG"
