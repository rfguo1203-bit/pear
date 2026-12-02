#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
WORK_DIR=${WORK_DIR:?Set WORK_DIR to the PEAR work directory}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
export PYTHONPATH=$ROOT:$ROOT/3rdparty/verl/src${PYTHONPATH:+:$PYTHONPATH}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
bash "$ROOT/3rdparty/verl/scripts/checkout_verl.sh" --check
exec "$VERL_ENV/bin/python" -m pear.sft.export_lora "$@"
