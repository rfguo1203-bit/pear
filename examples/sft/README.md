# 用 PEAR 27B 轨迹训练 Qwen3.5-2B

这套命令在少量 LIBERO Spatial 和 Object 初始状态上采集、训练和做闭环评估。教师使用 BF16 的
`Qwen3.8-27B-PEAR-LIBERO_only`。默认学生使用 `Qwen3.5-2B` 后训练版，并学习助理输出的
JSON 动作和结束标记。假设一台 H100 节点有空闲 4 卡，先用于采集，随后用其中 2 卡做 SFT。
评估仍使用同一组 LIBERO 控制器、相机与成功判据。预先按初始状态划分数据。

## 准备

从 PEAR 仓库根目录执行。补丁基于 `b941485c0b95f70169598d36f546888e7e10f6be`，沿用该版本的
[安装流程](../../docs/getting_started/installation.md)。已经准备好 `libero_run` 环境时，可以从下载权重开始。

```bash
export WORK_DIR=/path/to/shared/pear
export GPU=h100
export ROLLOUT_NNODES=1 ROLLOUT_GPUS_PER_NODE=4
export RAY_ADDRESS=auto
export pilot=$WORK_DIR/runs/libero-sft-pilot
export student_recipe=$PWD/examples/models/qwen3_5_2b/qwen3_5_2b.sh
export student=$WORK_DIR/models/Qwen3.5-2B
pear_python=$WORK_DIR/envs/verl/bin/python

MODEL_FILE=$PWD/examples/sft/teacher_weights.sh bash scripts/download_model.sh
MODEL_FILE=$student_recipe bash scripts/download_model.sh
"$pear_python" -m pear.sft.pilot split --output "$pilot/episodes"
```

默认选两个 suite 的前两个任务，每个任务用 4 个初始状态采集、3 个留出状态评估，合计 **16 个采集状态、12 个评估状态**。
`--suites`、`--task-count`、`--train-trials` 和 `--eval-trials` 可调整规模。已有 Ray 集群时，设置
`RAY_ADDRESS` 指向对应的 rollout 集群。独立验证时，可以另开终端在参与节点启动 Ray，保持该进程运行。

```bash
WORK_DIR=/path/to/shared/pear bash scripts/start_ray_node.sh rollout
```

## 1. 采集教师轨迹

```bash
RUN=$pilot/teacher EPISODES=$pilot/episodes/collect.json N=1 \
  bash examples/sft/collect_libero.sh
```

默认使用 27B 的 H100 TP4 rollout、`xhigh` 推理和 96,000 response token 预算。可用
`SESSIONS_PER_REPLICA=1` 降低并发。若大量轨迹耗尽预算，可以用新 `RUN` 调高 `MAX_RESPONSE`，同时
保证 `MAX_PROMPT + MAX_RESPONSE` 在模型上下文内。这样的小规模采集不用于复现论文的 74.4%。

`$pilot/teacher/val_dumps/eval_0_summary.json` 记录所有尝试的成功率。每个成功 episode 在
`$pilot/teacher/trajectories/<uid>/` 下有一条 `trajectory.json` 和两路逐轮 PNG。JSON 保留 system prompt、
观测文本、图像引用、教师原始回答、实际执行的 JSON 动作、奖励和环境参数。目录在整条轨迹写完后才发布。
需要追加采集时，为新一轮指定新的 `RUN`。训练前可检查每个任务有多少成功轨迹。

## 2. SFT

```bash
RUN=$pilot/student-sft TRAIN_CAPTURE=$pilot/teacher/trajectories MODEL=$student \
  GPUS=2 BATCH_SIZE=2 EPOCHS=2 bash examples/sft/train_qwen3_5_2b.sh
```

脚本用本节点的 `torchrun`，默认 FSDP2、全参 SFT、学习率 `1e-5`。数据预检使用学生真实的 processor 和
tokenizer，验证图像 token、M-RoPE 位置和 assistant loss mask。若成功样本不足一批，可增加采集或用
`GPUS=1 BATCH_SIZE=1` 验证。预检在 `preflight.jsonl` 中报告样本数、最长序列和监督 token 数。训练日志在
`train.log`。也可以传入独立初始状态的 `VAL_CAPTURE` 来记录留出轨迹的监督 loss。

只验证能否完成更新和导出权重时，在训练命令末尾加 `trainer.total_training_steps=1`。正式对比使用另一个
`RUN` 重新启动，避免从这次单步验证的 checkpoint 续训。

默认每条轨迹保留完整历史，`MAX_LENGTH=16384`。超长样本会在预检时报出。可提高预算，或设置
`TURNS_PER_SAMPLE=4` 将轨迹切成连续片段，后续片段从当时观测和同一 system prompt 开始。每个动作参与一次监督。
对照实验可设 `TARGET=reasoning`，同时监督教师推理和动作，通常需要较短的片段或更高预算。
运行额外 Hydra override 时，数据模式、长度和批大小用脚本环境变量设置，使预检与训练保持一致。

## 3. 回载并比较闭环表现

```bash
sft_step=$(cat "$pilot/student-sft/checkpoints/latest_checkpointed_iteration.txt")
sft_model=$pilot/student-sft/checkpoints/global_step_$sft_step/huggingface
test -f "$sft_model/config.json"

export MODEL_FILE=$student_recipe EPISODES=$pilot/episodes/heldout.json N=1
export ENABLE_THINKING=false MAX_RESPONSE=16384
MODEL=$student RUN=$pilot/eval-base EVAL_STEP=0 \
  bash examples/eval/eval_libero.sh actor_rollout_ref.rollout.temperature=0
MODEL=$sft_model RUN=$pilot/eval-sft EVAL_STEP=$sft_step \
  bash examples/eval/eval_libero.sh actor_rollout_ref.rollout.temperature=0

"$pear_python" -m pear.sft.pilot compare \
  --baseline "$pilot/eval-base/val_dumps/eval_0.jsonl" \
  --trained "$pilot/eval-sft/val_dumps/eval_$sft_step.jsonl"
```

如果训练的是 `TARGET=reasoning`，把两次评估的 `ENABLE_THINKING` 都设为 `true`，并使用相同的 response
预算。比较脚本报告成功数、逐初始状态的成败变化、解析失败和预算耗尽次数。少量留出评估适合定位链路问题和判断初步训练
信号。要估计提升幅度，应增加状态数并重复评估。

## LoRA 训练和导出

`TRAIN_CAPTURE` 可以直接指向已经去重的成功轨迹目录。使用一个新的 `RUN`，先跑一次更新确认 checkpoint
生成。需要使用其他本地 2B 权重时，通过 `MODEL` 指定其目录。

```bash
export TRAIN_CAPTURE=/path/to/deduplicated/trajectories
lora_smoke=$WORK_DIR/runs/libero-lora-smoke
RUN=$lora_smoke bash examples/sft/train_qwen3_5_2b_lora.sh trainer.total_training_steps=1
```

默认使用 2 张 GPU、全局 batch 4、LoRA rank 16、alpha 32、学习率 `1e-4`。适配层位于语言模型的注意力、
Gated DeltaNet 和 MLP 投影。视觉编码器保持冻结。默认 `TARGET=action` 和完整轨迹。若预检报序列超长，
可以提高 `MAX_LENGTH`，或为训练设置 `TURNS_PER_SAMPLE=8` 并在 dev 上复测；分段会减少历史上下文。

```bash
lora_run=$WORK_DIR/runs/libero-lora
RUN=$lora_run EPOCHS=3 bash examples/sft/train_qwen3_5_2b_lora.sh

lora_step=$(cat "$lora_run/checkpoints/latest_checkpointed_iteration.txt")
lora_model=$lora_run/merged-step-$lora_step
bash examples/sft/export_qwen3_5_2b_lora.sh \
  "$lora_run/checkpoints/global_step_$lora_step" "$lora_model"
```

也可以将上面的训练目录和 step 换成单步验证目录，或换成 dev 成功率最高的 checkpoint。导出使用 CPU，
从训练分片重建基础权重和 adapter，用 FP32 合并，再保存 BF16 权重和 processor。输出目录应为新路径，
并在导出过程中为临时副本预留磁盘空间。输出下的 `lora_adapter/` 可以与训练时的基础模型配对复用。
闭环评估时用 `MODEL=$lora_model`，其余设置与原始 2B 评测一致。若训练 `TARGET=reasoning`，两端评测都开启推理。
