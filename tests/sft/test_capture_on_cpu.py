import json
from pathlib import Path

import pytest
from PIL import Image

from pear.agent_loop.episode import Episode
from pear.sft.capture import TrajectoryCapture
from pear.sft.dataset import assistant_target
from pear.sft.pilot import main


def capture_episode(root: Path) -> Path:
    capture = TrajectoryCapture()
    capture.system_prompt = "Move the cube"
    episode = Episode({"suite": "libero_object", "task_id": 0, "trial_id": 0})
    action = {"arm": {"x": 0.25}}
    for index in range(2):
        content = [
            {"type": "text", "text": f"state {index} [agentview]"},
            {"type": "image", "image": Image.new("RGB", (256, 256), (index, 1, 0))},
            {"type": "text", "text": "[wrist]"},
            {"type": "image", "image": Image.new("RGB", (256, 256), (index, 2, 0))},
        ]
        answer = f"plan {index}</think>\n\n```json\n{json.dumps(action)}\n```<|im_end|>"
        capture.add_turn({"role": "user", "content": content}, {"role": "assistant", "content": answer}, action)
        episode.update({"actions": [[0.0] * 7], "rewards": [float(index)], "done": bool(index)})
    capture.save(root, episode)
    return root / episode.uid


def test_capture_keeps_the_executed_action_and_ordered_camera_frames(tmp_path):
    saved = capture_episode(tmp_path)
    record = json.loads((saved / "trajectory.json").read_text())
    assert record["success"] and record["num_chunks"] == 2 and record["executed_steps"] == 2
    assert len(list(tmp_path.iterdir())) == 1
    for index, turn in enumerate(record["turns"]):
        paths = [block["image"] for block in turn["observation"] if block["type"] == "image"]
        for camera, name in enumerate(paths, start=1):
            with Image.open(saved / name) as frame:
                assert frame.getpixel((0, 0)) == (index, camera, 0)
        action = "```json\n" + json.dumps(turn["action"]) + "\n```"
        assert assistant_target(turn, "action") == action
        assert assistant_target(turn, "reasoning") == f"plan {index}</think>\n\n{action}"


def test_capture_never_publishes_a_partial_trajectory(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("no space")

    monkeypatch.setattr(Image.Image, "save", fail)
    with pytest.raises(OSError, match="no space"):
        capture_episode(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_pilot_splits_initial_states_before_capture(tmp_path, monkeypatch):
    output = tmp_path / "pilot"
    monkeypatch.setattr("sys.argv", ["pilot", "split", "--output", str(output)])
    main()
    train = json.loads((output / "collect.json").read_text())["env"]
    heldout = json.loads((output / "heldout.json").read_text())["env"]
    assert train["suite"] == heldout["suite"]
    assert train["task_id"] == heldout["task_id"]
    assert set(train["trial_id"]).isdisjoint(heldout["trial_id"])
