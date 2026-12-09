import json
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


class ReplayTest(unittest.TestCase):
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
            self.assertEqual(list(replay.read_episodes(path, None, "row-1")), [])

            episode["executed_steps"] = 3
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "eval_800.jsonl:1:.*executed_steps"):
                list(replay.read_episodes(path, 1, None))

    def test_writes_initial_and_all_action_frames_to_video(self) -> None:
        episode = replay.Episode.from_dump(1, episode_dump())
        observed_actions = []
        frame = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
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
        ):
            output = Path(directory) / "replay.mp4"
            self.assertEqual(replay.render_episode(episode, ("agentview", "wrist"), output), 1)
            self.assertEqual(count_frames_and_secs(str(output))[0], 3)

        self.assertEqual(observed_actions, episode_dump()["actions"])
        combined = replay.camera_frame(observation, ("agentview", "wrist"))
        np.testing.assert_array_equal(combined[:, :16], frame[::-1, ::-1])
        np.testing.assert_array_equal(combined[:, 16:], observation["robot0_eye_in_hand_image"])
