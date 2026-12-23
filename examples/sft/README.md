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

## 50:50 机器人轨迹 + Fast-RUA 通用 VQA 联合 SFT

数据使用 [Fast-RUA-SFT-VQA](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-VQA) 发布的
100,722 条 VQA teacher responses。它包含教师 Qwen3.8-27B 的 thinking-mode 回答。请在 H100
服务器下载一次并在本地解压图片（`answers.jsonl`、`answers.index`、`source.json` 和 `images/`
需要位于同一目录）。数据集约 31.6 GB，解压还需额外空间；使用前请确认各视觉数据来源的授权范围，
部分数据仅限非商业研究/教育用途。

```bash
export GENERAL_DATA="$WORK_DIR/datasets/Fast-RUA-SFT-VQA"
"$WORK_DIR/envs/verl/bin/hf" download Haodong082399/Fast-RUA-SFT-VQA \
  --repo-type dataset --local-dir "$GENERAL_DATA"
for f in "$GENERAL_DATA"/images_shards/images_*.tar; do
  tar -xf "$f" -C "$GENERAL_DATA"
done
```

设置 `GENERAL_DATA` 即开启混训，全参和 LoRA 使用同一个数据入口；不设置时继续走原来的纯轨迹 trainer。
以下示例假设已经完成 LIBERO 成功轨迹采集，并使用独立的混训 RUN：

```bash
export TRAIN_CAPTURE=/path/to/deduplicated/trajectories
export GPUS=8 BATCH_SIZE=16 MAX_LENGTH=65536 EPOCHS=1
export MIX_SEED=42
# 只做数据预检，不启动 torchrun
RUN="$WORK_DIR/runs/libero-lora-mix-preflight" PREFLIGHT_ONLY=1 \
  bash examples/sft/train_qwen3_5_2b_lora.sh

RUN="$WORK_DIR/runs/libero-lora-mix-smoke" \
  bash examples/sft/train_qwen3_5_2b_lora.sh trainer.total_training_steps=1

# 正式训练（新目录，避免从冒烟 checkpoint 续训）
RUN="$WORK_DIR/runs/libero-lora-mix" EPOCHS=10 \
  bash examples/sft/train_qwen3_5_2b_lora.sh
```

全参混训改用 `train_qwen3_5_2b.sh`（保留 `GENERAL_DATA`，使用新的 RUN）；关闭混训时
执行 `unset GENERAL_DATA`，再按原来的纯轨迹训练命令启动。H100 环境中可先运行单元测试：

```bash
"$WORK_DIR/envs/verl/bin/python" -m pytest tests/sft/test_general_mix_on_cpu.py -q
```

- 混合按 **训练样本数**：机器人侧每个完整轨迹（或每个 `TURNS_PER_SAMPLE` 窗口）算一个样本，
  VQA 侧每条 conversation 算一个样本，每个全局 optimizer batch 各占一半。全局 batch 必须为
  大于等于 2 的偶数，并能被 DP 并行度整除。
- 一轮覆盖全部机器人样本，只为最后一个 batch 补齐少量机器人样本；VQA 从固定 seed 的
  打乱排列中按 epoch 连续选取，只有用完一整个 bank 才重新打乱。无需将全部 100k VQA 样本混入每轮。
- 与 Fast-RUA 一致，loss 是两个数据源各自 supervised-token mean 的等权和：
  `0.5 * robot_loss + 0.5 * vqa_loss`。veRL FSDP 在动态 microbatch 拆分前完成跨数据并行 rank
  的全局监督 token 计数，通过数值 loss mask 加权；即使两类样本的回答长度不同，也不会因 token 数量
  差异而改变两个数据源的 loss 权重。
- 机器人侧保持原来的 `TARGET=action` / `TARGET=reasoning` 监督方式；VQA 使用 2B 自己的
  tokenizer、chat template 与 vision processor 重编码，保留 teacher 的最终思考与文本回答。
  历史问答、user prompt、图像 token 均不参与 VQA loss。不会把 27B 的 token IDs 或 prompt hash
  当作 2B 的输入/标签。
- `VAL_CAPTURE` 仍然只做机器人验证，不混入训练用的 VQA bank。通用能力需另外用留出的 VQA/通用 benchmark 验证。
- 预检会处理全部机器人训练/验证样本，并检查计划 epoch 每轮抽到的 VQA 样本的真实 2B token 长度、
  图像 token、M-RoPE 和 loss mask（跨轮重复的 VQA 只预检一次）；不会截断超长答案或静默丢掉缺失图片。
  在 `preflight.jsonl` 中查看 `train_mix` 记录，确认每轮 samples 相等，以及监督 token 数、
  最大长度和 optimizer steps。可加 `PREFLIGHT_ONLY=1` 仅执行数据预检，不启动训练。
  混训时请通过脚本的环境变量设置 batch、epoch、模型和数据参数，不要用 Hydra override 绕过预检。
- 保持 `MIX_SEED`、数据版本、batch、并行度和轨迹分段设置不变才能在相同 RUN 中续训；
  数据变更时使用新 RUN。

设计参考 [Fast-RUA SFT](https://github.com/roboterax/Fast-RUA/tree/main/sft)，继续复用现有
veRL FSDP2 / LoRA / checkpoint 与导出流程，不引入新的训练框架。

### 可选实验：用训练前的 Qwen3.5-2B 重新生成通用监督

在 H100 上从 PEAR 根目录运行，沿用准备阶段的 `WORK_DIR` 与 `TRAIN_CAPTURE`。
`GENERAL_DATA` 指向原始解压目录，`GENERAL_2B_DATA` 使用独立的新目录。
先用未进行机器人 SFT 的学生权重生成，确保与计划训练的初始化权重相同。

```bash
export GENERAL_DATA=/path/to/Fast-RUA-SFT-VQA
export GENERAL_2B_DATA="${GENERAL_DATA}-2B"
export MODEL="$WORK_DIR/models/Qwen3.5-2B"
py="$WORK_DIR/envs/verl/bin/python"
PYTHONPATH="$PWD:$PWD/3rdparty/verl/src:${PYTHONPATH:-}" "$py" -m pytest -q tests/sft/test_general_mix_on_cpu.py
CUDA_VISIBLE_DEVICES=0 "$py" -m pear.sft.generate_vqa_2b \
  --source "$GENERAL_DATA" --model "$MODEL" --output "$GENERAL_2B_DATA-smoke" --limit 32
cat "$GENERAL_2B_DATA-smoke/source.json"
# 检查 trainable、rejected 与抽样回答，再生成全量
CUDA_VISIBLE_DEVICES=0 "$py" -m pear.sft.generate_vqa_2b \
  --source "$GENERAL_DATA" --model "$MODEL" --output "$GENERAL_2B_DATA"
```

默认单卡离线 vLLM，批量 64，thinking 模式，采样温度 0.6、top_p 0.95、top_k 20，
上下文 65536，最多生成 8192 token。可用 `--help` 查看参数。遇到超长输入时增加
`--context` 并使用新输出目录。相同参数重跑会复用已完成的 chunks，请勿原地替换模型权重或图片。
输出复用原图软链接，必须保留原图路径。只替换最后一轮 assistant，保留历史对话。
截断和格式错误的回答列入 rejected.txt，不自动回填 27B。过滤后样本集可能变化，未验证答案正确性。
输出是 PEAR 专用格式，不含原教师 token IDs。只有生成结束写出 source.json 后才能用于训练。

```bash
export GPUS=8 BATCH_SIZE=16 MAX_LENGTH=65536 EPOCHS=1
GENERAL_TARGET=2b PREFLIGHT_ONLY=1 RUN="$WORK_DIR/runs/mix-2b-check" \
  bash examples/sft/train_qwen3_5_2b_lora.sh
GENERAL_TARGET=2b RUN="$WORK_DIR/runs/mix-2b-smoke" \
  bash examples/sft/train_qwen3_5_2b_lora.sh trainer.total_training_steps=1
GENERAL_TARGET=2b EPOCHS=10 RUN="$WORK_DIR/runs/mix-2b" \
  bash examples/sft/train_qwen3_5_2b_lora.sh
```

检查 preflight.jsonl 的 train_mix.general_target。选 `GENERAL_TARGET=27b`（默认）时使用
`GENERAL_DATA`，选 `2b` 时只使用 `GENERAL_2B_DATA`。切换时换新 RUN。全参脚本支持相同开关。
保持机器人 TARGET 和 50:50 权重不变。只跑纯轨迹时取消 GENERAL_TARGET 和 GENERAL_DATA。
