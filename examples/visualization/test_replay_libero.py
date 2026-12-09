import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from imageio_ffmpeg import count_frames_and_secs

from examples.visualization import replay_libero as replay


def episode_dump() -> dict:
    return {
        "uid": "episode-1",
        "env": {"suite": "libero_object", "task_id": 9, "trial_id": 26},
        "actions": [[0.125, 0, 0, 0, 0, 0, 0], [-0.25, 0, 0, 0, 0, 0, -1]],
        "executed_steps": 2,
        "success": True,
    }


def write_worker_pid(_episode: replay.Episode, _cameras: tuple[str, ...], output: Path) -> None:
    output.write_text(str(os.getpid()), encoding="utf-8")


class ReplayTest(unittest.TestCase):
    def test_parallel_replay_dispatches_selected_episodes_to_child_processes(self) -> None:
        row = {"extra_fields": {"episode": episode_dump()}}
        failed_row = {"extra_fields": {"episode": dict(episode_dump(), success=False)}}
        with tempfile.TemporaryDirectory() as directory:
            dump = Path(directory) / "eval_800.jsonl"
            dump.write_text("\n".join(map(json.dumps, [row, failed_row, row, row])) + "\n", encoding="utf-8")
            output = Path(directory) / "videos"
            argv = [str(dump), "--output-dir", str(output), "--workers", "2", "--limit", "3"]
            with patch.object(replay, "render_and_report", write_worker_pid):
                self.assertEqual(replay.main(argv + ["--dry-run"]), 0)
                self.assertFalse(output.exists())
                self.assertEqual(replay.main(argv, in_simulator=True), 0)

            files = sorted(output.glob("*.mp4"))
            self.assertEqual(
                [path.name for path in files],
                [
                    "line_000001_libero_object_task_09_trial_26_both_success.mp4",
                    "line_000002_libero_object_task_09_trial_26_both_failure.mp4",
                    "line_000003_libero_object_task_09_trial_26_both_success.mp4",
                ],
            )
            for path in files:
                self.assertNotEqual(int(path.read_text(encoding="utf-8")), os.getpid())

    def test_mesa_timeout_kills_the_render_process_group(self) -> None:
        simulator = SimpleNamespace(
            command=["libero-python"],
            variables={"LIBERO_CONFIG_PATH": "/config", "__EGL_VENDOR_LIBRARY_FILENAMES": "/mesa.json"},
        )
        with (
            patch.dict(os.environ, LIBERO_PYTHON="libero-python", LIBERO_MESA_DIR="/mesa", LIBERO_CONFIG_PATH="/config"),
            patch.object(replay.LiberoEnv, "setup_env", return_value=([simulator], 1)),
            patch.object(Path, "is_file", return_value=True),
            patch.object(replay.subprocess, "Popen") as popen,
            patch.object(replay.os, "killpg") as kill_group,
        ):
            process = popen.return_value.__enter__.return_value
            process.pid = 42
            process.wait.side_effect = subprocess.TimeoutExpired(simulator.command, 2)
            with self.assertRaises(subprocess.TimeoutExpired):
                replay.run_with_mesa(["dump.jsonl", "--workers", "2"], timeout_seconds=2)
            self.assertTrue(popen.call_args.kwargs["start_new_session"])
            kill_group.assert_called_once_with(42, replay.signal.SIGKILL)

    def test_reads_nested_episode_and_rejects_an_incomplete_action_history(self) -> None:
        episode = episode_dump()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "eval_800.jsonl"
            row = {"uid": "row-1", "extra_fields": {"episode": episode}}
            path.write_text("\n" + json.dumps(row) + "\n", encoding="utf-8")
            [parsed] = list(replay.read_episodes(path, None, "episode-1"))
            self.assertEqual(parsed.line, 2)
            self.assertEqual((parsed.suite, parsed.task_id, parsed.trial_id), ("libero_object", 9, 26))
            self.assertEqual(parsed.actions.tolist(), episode["actions"])
            self.assertIsNone(parsed.chunk_steps)
            self.assertEqual(list(replay.read_episodes(path, None, "row-1")), [])

            episode["executed_steps"] = 3
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "eval_800.jsonl:1:.*executed_steps"):
                list(replay.read_episodes(path, 1, None))

    def test_rejects_inconsistent_turn_steps(self) -> None:
        for num_chunks, steps in ((2, [1, 0]), (3, [1, 1]), (2, [-1, 3])):
            with self.subTest(num_chunks=num_chunks, steps=steps):
                with self.assertRaisesRegex(ValueError, "chunk_steps"):
                    replay.Episode.from_dump(1, dict(episode_dump(), num_chunks=num_chunks, chunk_steps=steps))

    def test_writes_all_frames_and_labels_turns_only_when_recorded(self) -> None:
        observed_actions = []
        frame = np.arange(64 * 64 * 3).astype(np.uint8).reshape(64, 64, 3)
        observation = {"agentview_image": frame, "robot0_eye_in_hand_image": np.zeros_like(frame)}

        def step(action: np.ndarray) -> tuple:
            observed_actions.append(action.tolist())
            return observation, 1.0, True, {}  # an early replay success must preserve the remaining saved actions

        def open_scene(env: replay.LiberoEnv) -> dict[str, np.ndarray]:
            env.scene = SimpleNamespace(step=step, close=lambda: None)
            return observation

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(replay.LiberoEnv, "_bind_rendering"),
            patch.object(replay.LiberoEnv, "_benchmark", return_value=SimpleNamespace(n_tasks=10)),
            patch.object(replay.LiberoEnv, "_open_scene", open_scene),
            patch.object(replay, "annotate_frame", wraps=replay.annotate_frame) as annotate,
        ):
            output = Path(directory) / "replay.mp4"
            cases = [
                (dict(episode_dump(), num_chunks=3), []),
                (dict(episode_dump(), num_chunks=3, chunk_steps=[1, 0, 1]), ["Initial", "Turn 1", "Turn 3"]),
            ]
            for data, labels in cases:
                with self.subTest(chunk_steps=data.get("chunk_steps")):
                    annotate.reset_mock()
                    observed_actions.clear()
                    episode = replay.Episode.from_dump(1, data)
                    self.assertEqual(replay.render_episode(episode, ("agentview", "wrist"), output), 1)
                    self.assertEqual(count_frames_and_secs(str(output))[0], 3)
                    self.assertEqual(observed_actions, data["actions"])
                    self.assertEqual([call.args[1] for call in annotate.call_args_list], labels)

        combined = replay.camera_frame(observation, ("agentview", "wrist"))
        np.testing.assert_array_equal(combined[:, :64], frame[::-1, ::-1])
        np.testing.assert_array_equal(combined[:, 64:], observation["robot0_eye_in_hand_image"])
