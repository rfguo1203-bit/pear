# shellcheck shell=bash disable=SC2034
# Qwen3.5-2B with stock vLLM kernels and the PEAR JSON action parser.
MODEL_REPO=Qwen/Qwen3.5-2B
MODEL_REVISION=15852e8c16360a2fea060d615a32b45270f8a8fc
MODEL_MODULES=pear.models.qwen3_5.tool_parser
GPUS_PER_NODE=${GPUS_PER_NODE:-4}
TP=${TP:-1}
SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-4}
ENABLE_THINKING=${ENABLE_THINKING:-false}

model_image_tokens() {
  echo $(( (($1 + 16) / 32) * (($2 + 16) / 32) ))
}

MODEL_ARGS=(
  actor_rollout_ref.model.path="$MODEL"
  +data.apply_chat_template_kwargs.enable_thinking="$ENABLE_THINKING"
)
MODEL_ROLLOUT_ARGS=(
  actor_rollout_ref.rollout.tensor_model_parallel_size="$TP"
  actor_rollout_ref.rollout.multi_turn.format=qwen3_5_pear
  "+actor_rollout_ref.rollout.custom.lmcache={enable: false}"
)
