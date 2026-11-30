from __future__ import annotations

import json
import shutil
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from pear.agent_loop.episode import Episode

TRAJECTORY_VERSION = 1


class TrajectoryCapture:
    """Write a complete successful episode and its original frames as one atomic directory."""

    def __init__(self) -> None:
        self.system_prompt = ""
        self.turns: list[dict[str, Any]] = []

    def add_turn(self, observation: dict, answer: dict, action: dict) -> None:
        if observation["role"] != "user" or answer["role"] != "assistant":
            raise ValueError("Expected a user observation followed by the assistant's executed action")
        self.turns.append({"observation": observation["content"], "answer": answer["content"], "action": action})

    def save(self, root: Path, episode: Episode) -> None:
        if not episode.success or not self.system_prompt or not self.turns or len(self.turns) != episode.num_chunks:
            raise ValueError(f"Cannot save incomplete successful episode {episode.uid}")

        root.mkdir(parents=True, exist_ok=True)
        staging = Path(mkdtemp(prefix=f".{episode.uid}-", dir=root))
        try:
            turns = []
            for turn_index, turn in enumerate(self.turns):
                observation = []
                for block_index, block in enumerate(turn["observation"]):
                    if block["type"] == "image":
                        name = f"{turn_index:04d}-{block_index:02d}.png"
                        block["image"].save(staging / name, format="PNG")
                        observation.append({"type": "image", "image": name})
                    else:
                        observation.append(block)
                turns.append({**turn, "observation": observation})

            record = {
                "version": TRAJECTORY_VERSION,
                **episode.record(),
                "system_prompt": self.system_prompt,
                "turns": turns,
            }
            (staging / "trajectory.json").write_text(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            staging.rename(root / episode.uid)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
