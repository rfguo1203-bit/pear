#!/usr/bin/env bash
# Run veRL SFT on captured PEAR trajectories, optionally mixed 50:50 with Fast-RUA VQA.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$ROOT"
WORK_DIR=${WORK_DIR:?Set WORK_DIR to the PEAR work directory}
RUN=${RUN:?Set RUN to the SFT checkpoint directory}
TRAIN_CAPTURE=${TRAIN_CAPTURE:?Set TRAIN_CAPTURE to the collection trajectories directory}
MODEL=${MODEL:-$WORK_DIR/models/Qwen3.5-2B}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear}
GPUS=${GPUS:-2}
BATCH_SIZE=${BATCH_SIZE:-$GPUS}
MAX_LENGTH=${MAX_LENGTH:-16384}
TARGET=${TARGET:-action}
TURNS_PER_SAMPLE=${TURNS_PER_SAMPLE:-0}
LR=${LR:-1e-5}
EPOCHS=${EPOCHS:-2}
VAL_CAPTURE=${VAL_CAPTURE:-}
GENERAL_DATA=${GENERAL_DATA:-}
GENERAL_TARGET=${GENERAL_TARGET:-27b}
case "$GENERAL_TARGET" in
  27b) ;;
  2b) GENERAL_DATA=${GENERAL_2B_DATA:?Set GENERAL_2B_DATA to the generated PEAR 2B bank} ;;
  *) echo "GENERAL_TARGET must be 27b or 2b" >&2; exit 1 ;;
esac
MIX_SEED=${MIX_SEED:-42}
PREFLIGHT_ONLY=${PREFLIGHT_ONLY:-0}

if (( GPUS < 1 || BATCH_SIZE < GPUS || BATCH_SIZE % GPUS != 0 )); then
  echo "BATCH_SIZE must be a positive multiple of GPUS" >&2
  exit 1
fi
if [[ -n $GENERAL_DATA ]] && (( BATCH_SIZE < 2 || BATCH_SIZE % 2 != 0 )); then
  echo "Mixed SFT requires an even BATCH_SIZE >= 2" >&2
  exit 1
fi
if [[ ! -f $MODEL/config.json ]]; then
  echo "Student checkpoint not found: $MODEL" >&2
  exit 1
fi
TRAIN_CAPTURE=$(readlink -f "$TRAIN_CAPTURE")
RUN=$(readlink -m "$RUN")
MODEL=$(readlink -f "$MODEL")

# shellcheck source=../../scripts/gpu_process_variables.sh
source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
VERL_SRC=$ROOT/3rdparty/verl/src
export PYTHONPATH=$ROOT:$VERL_SRC${PYTHONPATH:+:$PYTHONPATH}
bash "$ROOT/3rdparty/verl/scripts/checkout_verl.sh" --check

PREFLIGHT=(
  --model "$MODEL" --train "$TRAIN_CAPTURE" --target "$TARGET" --max-length "$MAX_LENGTH"
  --turns-per-sample "$TURNS_PER_SAMPLE" --batch-size "$BATCH_SIZE"
)
TRAINER=verl.trainer.sft_trainer
MIX_OPTIONS=()
if [[ -n $GENERAL_DATA ]]; then
  GENERAL_DATA=$(readlink -f "$GENERAL_DATA")
  PREFLIGHT+=(--general-target "$GENERAL_TARGET" --general-data "$GENERAL_DATA" --mix-seed "$MIX_SEED" --epochs "$EPOCHS")
  MIX_OPTIONS=("+data.pear_general_target='$GENERAL_TARGET'" "+data.pear_general_dir='$GENERAL_DATA'" "+data.pear_mix_seed=$MIX_SEED")
  TRAINER=pear.sft.mixed_trainer
fi
VALIDATION=()
if [[ -n $VAL_CAPTURE ]]; then
  VAL_CAPTURE=$(readlink -f "$VAL_CAPTURE")
  PREFLIGHT+=(--val "$VAL_CAPTURE")
  VALIDATION=("data.val_files='$VAL_CAPTURE'" trainer.test_freq=after_each_epoch)
fi

mkdir -p "$RUN"
python -m pear.sft.dataset "${PREFLIGHT[@]}" | tee "$RUN/preflight.jsonl"
if [[ $PREFLIGHT_ONLY == 1 ]]; then
  exit 0
fi
torchrun --standalone --local-addr=127.0.0.1 --nproc_per_node="$GPUS" -m "$TRAINER" \
  "model.path='$MODEL'" \
  model.enable_gradient_checkpointing=true \
  model.use_fused_kernels=true \
  model.fused_kernel_options.impl_backend=torch \
  engine.strategy=fsdp2 \
  optim.lr="$LR" \
  "data.train_files='$TRAIN_CAPTURE'" \
  "data.custom_cls.path=$ROOT/pear/sft/dataset.py" \
  data.custom_cls.name=PearSFTDataset \
  data.train_batch_size="$BATCH_SIZE" \
  data.max_length="$MAX_LENGTH" \
  data.max_token_len_per_gpu="$MAX_LENGTH" \
  data.num_workers=0 \
  "+data.pear_target=$TARGET" \
  "+data.pear_turns_per_sample=$TURNS_PER_SAMPLE" \
  trainer.n_gpus_per_node="$GPUS" \
  trainer.total_epochs="$EPOCHS" \
  "trainer.default_local_dir='$RUN/checkpoints'" \
  trainer.save_freq=after_each_epoch \
  'trainer.logger=[console]' \
  'checkpoint.save_contents=[model,optimizer,extra,hf_model]' \
  "hydra.run.dir='$RUN/hydra'" \
  "${VALIDATION[@]}" "${MIX_OPTIONS[@]}" "$@" 2>&1 | tee -a "$RUN/train.log"
