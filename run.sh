#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-"uv run python"}
APP=${SPINDLE_APP:-cotood-spindle}
export PYTHONUTF8=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1

need_server() {
  : "${TINKER_BASE_URL:?set TINKER_BASE_URL to the URL printed by ./run.sh deploy}"
  : "${TINKER_API_KEY:?set TINKER_API_KEY to the key stored in the spindle-api Modal secret}"
}

case "${1:-}" in
  deploy) $PY -m spindle.deployment_cli deploy --app "$APP" spindle_config.py ;;
  smoke)  need_server; $PY repro.py --smoke --run-name smoke ;;
  full)   need_server; $PY repro.py --run-name full ;;
  eval)   need_server; $PY repro.py --run-name full --eval-only ;;
  stop)   $PY -m spindle.deployment_cli stop --app "$APP" ;;
  *) echo "usage: ./run.sh deploy|smoke|full|eval|stop" >&2; exit 2 ;;
esac
