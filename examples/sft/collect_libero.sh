#!/usr/bin/env bash
# Fixed-weight teacher rollout and capture of successful LIBERO trajectories.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
export WORK_DIR=${WORK_DIR:?Set WORK_DIR to the shared PEAR work directory}
export RUN=${RUN:?Set RUN to a new shared collection directory}
export EPISODES=${EPISODES:?Provide the collection episode JSON}
export MODEL=${MODEL:-$WORK_DIR/models/Qwen3.8-27B-PEAR-LIBERO_only}
export MODEL_FILE=$ROOT/examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh
export PEAR_SFT_CAPTURE_DIR=$RUN/trajectories
export EVAL_STEP=${EVAL_STEP:-0}
export SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-4}
export SPECULATIVE_TOKENS=0
export MAX_RESPONSE=${MAX_RESPONSE:-96000}
TEACHER_EFFORT=${TEACHER_EFFORT:-xhigh}
if [[ -e $RUN ]]; then
  echo "Choose a new RUN directory for each collection: $RUN" >&2
  exit 1
fi
if [[ ! -f $MODEL/config.json ]]; then
  echo "Teacher checkpoint not found: $MODEL" >&2
  exit 1
fi

exec bash "$ROOT/examples/eval/eval_libero.sh" \
  "+data.apply_chat_template_kwargs.reasoning_effort=$TEACHER_EFFORT" \
  actor_rollout_ref.rollout.custom.lmcache.enable=false \
  "$@"
