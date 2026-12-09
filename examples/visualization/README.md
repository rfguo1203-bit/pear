# Replay LIBERO evaluation videos

Replay a PEAR `val_dumps/eval_<step>.jsonl` in the installed LIBERO simulator. The script reads each episode's suite,
task and trial, restores the benchmark initial state with PEAR's reset and stabilization steps, then feeds the recorded
7-D native actions directly into LIBERO. It uses the same headless Mesa environment as evaluation and runs independently
of model inference and Ray.

From the PEAR root (`AgenticRobotics/src/pear`), use the existing work directory created by `scripts/install.sh libero`
or `libero_run`:

```bash
export WORK_DIR=/path/to/AgenticRobotics/pear_work
DUMP="$WORK_DIR/runs/libero-sft-full/eval-sft-dev-b65k-think-off-20261208T024807Z/val_dumps/eval_800.jsonl"
PYTHON="$WORK_DIR/envs/libero/bin/python"

# Check the sample record without opening the simulator.
"$PYTHON" -m examples.visualization.replay_libero "$DUMP" \
  --episode-uid fb3c8b3dd2954c29ab5d4f0bb22b72c8 --dry-run

# Render the sample, then drop --episode-uid to render the full dump.
"$PYTHON" -m examples.visualization.replay_libero "$DUMP" \
  --episode-uid fb3c8b3dd2954c29ab5d4f0bb22b72c8 --timeout-seconds 600
```

The default output is one H.264 MP4 per JSONL row under `val_dumps/eval_800_videos/`. The left view is `agentview` and
the right view is `wrist`, both in PEAR's evaluation orientation. Use `--camera agentview` or `--camera wrist` for a single
view, `--line 12` for a 1-based file line, `--limit 5` for a small batch, or `--output-dir /path/to/videos` for a different
destination. The filename ends in `_success.mp4` or `_failure.mp4` according to the original evaluation result. A completed
render atomically replaces an existing MP4 with the same name.

To render several episodes at once, set `--workers` (default 1). Each process owns its simulator and EGL context.
Frames within an episode follow the saved action order. Completed videos may appear in a different order from the dump.
Mesa renders on the CPU with four llvmpipe threads per simulator, so benchmark a small batch before increasing the
worker count. The timeout applies to the entire command, including all workers.

```bash
time "$PYTHON" -m examples.visualization.replay_libero "$DUMP" \
  --limit 16 --workers 4 --output-dir /path/to/videos
```

Each video contains the stabilized initial frame and one frame per action at 20 FPS, including the final step. For the
122-action sample, expect 123 frames. The log reports the first simulator success step and warns if it differs from the
recorded outcome. Use the same LIBERO checkout, assets and simulator dependencies as the original evaluation. The dump
identifies the initial state and records the actions, so the video is a simulation replay whose outcome can vary across
runtime versions.

New evaluation dumps store `extra_fields.episode.chunk_steps`, the number of native simulator steps actually executed
for each model action chunk. With this field present, replay logs the counts and labels the initial frame and each
action's turn. A zero-step chunk contributes no frames. Older dumps replay as plain video when the field is absent.

Run the focused checks with the LIBERO Python. They cover dump parsing, video writing with a stub scene, worker dispatch,
and timeout cleanup.

```bash
"$PYTHON" -m unittest examples.visualization.test_replay_libero
```
