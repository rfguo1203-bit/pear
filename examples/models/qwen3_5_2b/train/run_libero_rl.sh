#!/usr/bin/env bash
# Full-parameter LIBERO GRPO from a merged Qwen3.5-2B checkpoint, on one 8-GPU H100 node.
set -euo pipefail

usage() {
  cat <<'EOF'
Run from the PEAR checkout with its patched veRL and LIBERO environments installed:

  WORK_DIR=/path/to/pear-work MODEL=/path/to/merged-step-N \
    EPISODES=/path/to/rl-train.json RUN=/path/to/rl-run \
    bash examples/models/qwen3_5_2b/train/run_libero_rl.sh [--dry-run] [Hydra overrides...]

The launcher starts one local Ray cluster and reserves 4 H100s for FSDP2 and
4 H100s for TP1 vLLM by default. ACTOR_GPUS can change the split of the 8 visible
GPUs. LIBERO uses CPU rendering, with LIBERO_SERVERS_PER_NODE=16 by default.

STEPS defaults to 2 for a smoke run. Set STEPS for a longer run. Use a fresh RUN
to initialize from MODEL. Reusing RUN resumes its own RL checkpoint.
Defaults: BATCH=8 episode groups, N=4 rollouts per group, MAX_PROMPT=4096,
MAX_RESPONSE=32768, SESSIONS_PER_REPLICA=4, ENABLE_THINKING=false.
Set ENABLE_THINKING to match the SFT evaluation. When enabling in-training
validation, supply VAL_EPISODES with a separate dev split. Keep the test split
for a paired evaluation after exporting an RL checkpoint.
Set LIBERO_SCENE_REUSE=1 to try the previous simulator's scene before replaying
the episode history. The default (0) replays on every call.

--dry-run prints the launch command without starting Ray or requiring weights on disk.
EOF
}

case ${1:-} in
  -h|--help) usage; exit 0 ;;
  --dry-run) DRY_RUN=1; shift ;;
  *) DRY_RUN=0 ;;
esac

ROOT=$(cd "$(dirname "$0")/../../../.." && pwd -P)
cd "$ROOT"

WORK_DIR=$(readlink -m "${WORK_DIR:?set WORK_DIR to the directory PEAR installed into}")
MODEL=$(readlink -m "${MODEL:?set MODEL to the merged Hugging Face checkpoint directory}")
RUN=$(readlink -m "${RUN:?set RUN to the RL output directory}")
EPISODES=$(readlink -m "${EPISODES:?set EPISODES to a LIBERO training episode JSON file}")
VAL_EPISODES=$(readlink -m "${VAL_EPISODES:-$EPISODES}")
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
VERL_SRC=$ROOT/3rdparty/verl/src
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear}

ACTOR_GPUS=${ACTOR_GPUS:-4}
BATCH=${BATCH:-8}
N=${N:-4}
STEPS=${STEPS:-2}
EPOCHS=${EPOCHS:-100}
MAX_PROMPT=${MAX_PROMPT:-4096}
MAX_RESPONSE=${MAX_RESPONSE:-32768}
LIBERO_SERVERS_PER_NODE=${LIBERO_SERVERS_PER_NODE:-16}
LIBERO_SCENE_REUSE=${LIBERO_SCENE_REUSE:-0}

for key in ACTOR_GPUS BATCH N STEPS EPOCHS MAX_PROMPT MAX_RESPONSE LIBERO_SERVERS_PER_NODE; do
  if [[ ! ${!key} =~ ^[1-9][0-9]*$ ]]; then
    echo "$key must be a positive integer" >&2
    exit 2
  fi
done
if (( ACTOR_GPUS >= 8 || N < 2 || (BATCH * N) % ACTOR_GPUS != 0 )); then
  echo 'Use 1–7 actor GPUs, N >= 2, and a BATCH * N divisible by ACTOR_GPUS.' >&2
  exit 2
fi
ROLLOUT_GPUS=$((8 - ACTOR_GPUS))
MAX_MODEL_LEN=$((MAX_PROMPT + MAX_RESPONSE))

# The same action parser, chat template and stock vLLM setup as the 2B evaluation.
TP=1
source "$ROOT/examples/models/qwen3_5_2b/qwen3_5_2b.sh"
LIMIT_IMAGES=$((MAX_MODEL_LEN / $(model_image_tokens 512 512)))

START_TIME=$(date -u +%Y%m%dT%H%M%SZ)
EXTERNAL_MODULES=pear.rollout.server,$MODEL_MODULES
WORKER_ENV=+ray_kwargs.ray_init.runtime_env.env_vars

ARGS=(
  "run_dir='$RUN'"
  "hydra.run.dir='$RUN/hydra/$START_TIME'"
  "trainer.default_local_dir='$RUN/ckpt'"
  "trainer.validation_data_dir='$RUN/val_dumps'"
  "trainer.experiment_name='$(basename "$RUN")'"
  'trainer.logger=[console,file,tensorboard]'
  trainer.nnodes=1
  trainer.n_gpus_per_node="$ACTOR_GPUS"
  trainer.total_training_steps="$STEPS"
  trainer.total_epochs="$EPOCHS"
  "data.train_files=['$EPISODES']"
  "data.val_files=['$VAL_EPISODES']"
  data.train_batch_size="$BATCH"
  data.max_prompt_length="$MAX_PROMPT"
  data.max_response_length="$MAX_RESPONSE"
  "${MODEL_ARGS[@]}"
  "${MODEL_ROLLOUT_ARGS[@]}"
  actor_rollout_ref.model.lora_rank=0
  actor_rollout_ref.model.mtp.enable_rollout=false
  actor_rollout_ref.model.use_fused_kernels=true
  actor_rollout_ref.model.fused_kernel_options.impl_backend=torch
  actor_rollout_ref.actor.fsdp_config.fsdp_size="$ACTOR_GPUS"
  actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=1
  actor_rollout_ref.actor.ppo_mini_batch_size="$BATCH"
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$MAX_MODEL_LEN"
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$MAX_MODEL_LEN"
  # The stock fused log-prob path does not return the top-K logits score centering needs.
  # Keep PEAR's GRPO advantage, DAPO filtering and bypass-mode REINFORCE.
  algorithm.rollout_correction.score_centering=false
  actor_rollout_ref.actor.policy_loss.rollout_correction.score_centering=false
  actor_rollout_ref.rollout.topk_log_probs=0
  actor_rollout_ref.rollout.nnodes=1
  actor_rollout_ref.rollout.n_gpus_per_node="$ROLLOUT_GPUS"
  actor_rollout_ref.rollout.n="$N"
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN"
  actor_rollout_ref.rollout.standalone_gpu_memory_utilization=0.85
  # Stock Qwen3.5 vLLM keeps Gated DeltaNet's A_log in FP32.
  'actor_rollout_ref.rollout.fp32_modules=[A_log]'
  +actor_rollout_ref.rollout.limit_images="$LIMIT_IMAGES"
  "actor_rollout_ref.rollout.multi_turn.tool_config_path='$ROOT/pear/envs/libero/configs/tool_config.yaml'"
  run_sizes.sessions_per_replica="$SESSIONS_PER_REPLICA"
  # Trainer and rollout placement groups reserve distinct GPUs on the same node.
  +ray_kwargs.ray_init.address=local
  +ray_kwargs.ray_init.include_dashboard=false
  +ray_kwargs.ray_init.num_gpus=8
  "+ray_kwargs.ray_init.resources={trainer:$ACTOR_GPUS,rollout:$ROLLOUT_GPUS,libero:$LIBERO_SERVERS_PER_NODE}"
  "$WORKER_ENV.VERL_USE_EXTERNAL_MODULES='$EXTERNAL_MODULES'"
  "$WORKER_ENV.PYTHONPATH='$ROOT/pear/utils/sitecustomize:$ROOT:$VERL_SRC'"
  "$WORKER_ENV.VERL_FILE_LOGGER_PATH='$RUN/metrics_$START_TIME.jsonl'"
  "$WORKER_ENV.LIBERO_CONFIG_PATH='$WORK_DIR/envs/libero/etc/libero'"
  "$WORKER_ENV.LIBERO_PYTHON='$WORK_DIR/envs/libero/bin/python'"
  "$WORKER_ENV.LIBERO_MESA_DIR='$WORK_DIR/envs/mesa'"
  "$WORKER_ENV.LIBERO_SCENE_REUSE='$LIBERO_SCENE_REUSE'"
)

COMMAND=("$VERL_ENV/bin/python" -m pear.trainer.main "${ARGS[@]}" "$@")
printf 'GPU allocation: %s actor + %s rollout (TP1); LIBERO: %s CPU slots\n' \
  "$ACTOR_GPUS" "$ROLLOUT_GPUS" "$LIBERO_SERVERS_PER_NODE"
if (( DRY_RUN )); then
  printf '%q ' "${COMMAND[@]}"
  printf '\n'
  exit 0
fi

if [[ ! -f $MODEL/config.json ]] || ! compgen -G "$MODEL/model*.safetensors" >/dev/null; then
  echo "Expected a merged Hugging Face model with config.json and safetensors at $MODEL" >&2
  exit 1
fi
for manifest in "$EPISODES" "$VAL_EPISODES"; do
  if [[ ! -f $manifest ]]; then
    echo "LIBERO episode file missing: $manifest" >&2
    exit 1
  fi
done
if [[ ! -x $VERL_ENV/bin/python || ! -x $WORK_DIR/envs/libero/bin/python || ! -d $WORK_DIR/envs/mesa ]]; then
  echo 'Missing PEAR veRL, LIBERO or Mesa environment. Check WORK_DIR and VERL_ENV.' >&2
  exit 1
fi

source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
export PYTHONPATH=$ROOT/pear/utils/sitecustomize:$ROOT:$VERL_SRC${PYTHONPATH:+:$PYTHONPATH}
export VERL_USE_EXTERNAL_MODULES=$EXTERNAL_MODULES
unset RAY_ADDRESS
if [[ $("$VERL_ENV/bin/python" -c 'import torch; print(torch.cuda.device_count())') != 8 ]]; then
  echo 'Expose exactly 8 CUDA GPUs to the launcher (including CUDA_VISIBLE_DEVICES).' >&2
  exit 1
fi

mkdir -p "$RUN"
bash "$ROOT/3rdparty/verl/scripts/checkout_verl.sh" --check 2>&1 | tee -a "$RUN/train.log"
"${COMMAND[@]}" 2>&1 | tee -a "$RUN/train.log"
