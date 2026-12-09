"""Replay the native LIBERO actions saved in a PEAR evaluation JSONL as MP4s."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
from bisect import bisect_left
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from functools import partial
from itertools import accumulate, islice
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pear.envs.libero.env import LiberoEnv
from pear.sim.schemas import ServerContext

logger = logging.getLogger(__name__)
FPS = 20  # the native LIBERO control frequency
LOG_FORMAT = "%(levelname)s %(message)s"


@dataclass(frozen=True)
class Episode:
    line: int
    uid: str
    suite: str
    task_id: int
    trial_id: int
    actions: np.ndarray  # (executed_steps, 7), native OSC actions
    success: bool
    chunk_steps: tuple[int, ...] | None = None

    @classmethod
    def from_dump(cls, line: int, data: dict[str, Any]) -> Episode:
        uid = data["uid"]
        suite, task_id, trial_id = (data["env"][key] for key in ("suite", "task_id", "trial_id"))
        if not isinstance(uid, str) or not uid:
            raise ValueError("expected a nonempty episode uid")
        if suite not in LiberoEnv.MAX_STEP_N_BY_SUITE:
            raise ValueError(f"unsupported LIBERO suite {suite!r}")
        if type(task_id) is not int or task_id < 0:
            raise ValueError(f"invalid task_id {task_id!r}")
        if type(trial_id) is not int or not 0 <= trial_id < LiberoEnv.TRIALS_PER_TASK:
            raise ValueError(f"invalid trial_id {trial_id!r}")

        actions = np.asarray(data["actions"])
        if actions.shape == (0,):
            actions = actions.reshape(0, LiberoEnv.ACTION_DIM)
        if actions.ndim != 2 or actions.shape[1] != LiberoEnv.ACTION_DIM or actions.dtype.kind not in "iuf":
            raise ValueError(f"expected a numeric actions array of shape (N, {LiberoEnv.ACTION_DIM})")
        actions = actions.astype(np.float64, copy=False)
        if not np.isfinite(actions).all() or (np.abs(actions) > 1.0).any():
            raise ValueError("native action values must be finite and in [-1, 1]")
        executed_steps = data["executed_steps"]
        if type(executed_steps) is not int or executed_steps != len(actions):
            raise ValueError(f"executed_steps={executed_steps!r} does not match {len(actions)} saved actions")
        if len(actions) > LiberoEnv.MAX_STEP_N_BY_SUITE[suite]:
            raise ValueError(f"{len(actions)} actions exceed the {suite} step budget")
        if type(data["success"]) is not bool:
            raise ValueError("expected a boolean episode success flag")

        chunk_steps = None
        if "chunk_steps" in data:
            steps = data["chunk_steps"]
            if not isinstance(steps, list) or any(type(n) is not int or n < 0 for n in steps):
                raise ValueError("chunk_steps must be a list of nonnegative integer step counts")
            num_chunks = data.get("num_chunks", len(steps))
            if type(num_chunks) is not int or len(steps) != num_chunks or sum(steps) != executed_steps:
                raise ValueError("chunk_steps do not match num_chunks or executed_steps")
            chunk_steps = tuple(steps)
        return cls(line, uid, suite, task_id, trial_id, actions, data["success"], chunk_steps)

    @property
    def name(self) -> str:
        return f"line_{self.line:06d}_{self.suite}_task_{self.task_id:02d}_trial_{self.trial_id:02d}"


def read_episodes(path: Path, line_number: int | None, episode_uid: str | None) -> Iterator[Episode]:
    with path.open(encoding="utf-8") as dump:
        for line, raw in enumerate(dump, start=1):
            if (line_number is not None and line != line_number) or not raw.strip():
                continue
            try:
                data = json.loads(raw)["extra_fields"]["episode"]
                if episode_uid is None or data["uid"] == episode_uid:
                    yield Episode.from_dump(line, data)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line}: invalid episode: {exc}") from exc
            if line_number is not None:
                break


def camera_frame(observation: dict[str, np.ndarray], cameras: tuple[str, ...]) -> np.ndarray:
    # Match PEAR's observation orientation. Joining on the width axis makes a side-by-side video.
    frames = [observation[LiberoEnv.OBSERVATION_KEY_BY_CAMERA[camera]][::-1, ::-1] for camera in cameras]
    return np.ascontiguousarray(np.concatenate(frames, axis=1) if len(frames) > 1 else frames[0], dtype=np.uint8)


def annotate_frame(frame: np.ndarray, text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image, "RGBA")
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
    margin, padding = 12, 8
    top, right = margin, image.width - margin
    left = right - (x1 - x0) - 2 * padding
    draw.rounded_rectangle((left, top, right, top + (y1 - y0) + 2 * padding), radius=6, fill=(0, 0, 0, 200))
    draw.text((left + padding - x0, top + padding - y0), text, fill="white", font=font)
    return np.asarray(image)


def render_episode(episode: Episode, cameras: tuple[str, ...], output: Path) -> int | None:
    """Write the stabilized initial frame and one frame per action. Return the first success step, if any."""
    env = LiberoEnv(episode.suite, episode.task_id, episode.trial_id)
    sizes = episode.chunk_steps
    # A zero-step turn contributes no frames. Each step belongs to the first turn that has executed that many steps.
    turn_ends = tuple(accumulate(sizes)) if sizes is not None else ()
    success_step = None
    try:
        if episode.task_id >= env._benchmark().n_tasks:
            raise ValueError(f"{episode.name}: task_id is outside the {episode.suite} task range")
        observation = env._open_scene()
        with TemporaryDirectory(dir=output.parent, prefix=".replay-") as temp_dir:
            staged = Path(temp_dir) / output.name
            with imageio.get_writer(staged, fps=FPS, codec="libx264", pixelformat="yuv420p") as writer:
                frame = camera_frame(observation, cameras)
                font = None
                if sizes is not None:
                    font = ImageFont.load_default(size=max(14, frame.shape[0] // 24))
                    frame = annotate_frame(frame, "Initial", font)
                writer.append_data(frame)
                for step, action in enumerate(episode.actions, start=1):
                    observation, _, done, _ = env.scene.step(action)
                    frame = camera_frame(observation, cameras)
                    if font is not None:
                        turn = bisect_left(turn_ends, step) + 1
                        frame = annotate_frame(frame, f"Turn {turn}", font)
                    writer.append_data(frame)
                    if done and success_step is None:
                        success_step = step
            if staged.stat().st_size == 0:
                raise RuntimeError(f"FFmpeg wrote an empty video for {episode.name}")
            staged.replace(output)
    finally:
        env._close_scene()
    return success_step


def render_and_report(episode: Episode, cameras: tuple[str, ...], output: Path) -> None:
    success_step = render_episode(episode, cameras, output)
    logger.info("Wrote %s, frames=%d, replay_success_step=%s", output, len(episode.actions) + 1, success_step)
    expected_step = len(episode.actions) if episode.success else None
    if success_step != expected_step:
        logger.warning(
            "%s: replay success step %s differs from the recorded %s", episode.name, success_step, expected_step
        )


def run_with_mesa(argv: list[str], timeout_seconds: int | None) -> int:
    """Restart under the same loader environment that PEAR uses for its simulator processes."""
    if work_dir := os.environ.get("WORK_DIR"):
        env_dir = Path(work_dir).expanduser().resolve() / "envs"
        os.environ.setdefault("LIBERO_PYTHON", str(env_dir / "libero/bin/python"))
        os.environ.setdefault("LIBERO_MESA_DIR", str(env_dir / "mesa"))
        os.environ.setdefault("LIBERO_CONFIG_PATH", str(env_dir / "libero/etc/libero"))
    required = {"LIBERO_PYTHON", "LIBERO_MESA_DIR", "LIBERO_CONFIG_PATH"}
    if missing := sorted(key for key in required if not os.environ.get(key)):
        raise ValueError(f"set WORK_DIR to the PEAR work directory or provide {', '.join(missing)}")
    [simulator], _ = LiberoEnv.setup_env(ServerContext({}, Path.cwd(), [], logger.info))
    if not (Path(simulator.variables["LIBERO_CONFIG_PATH"]) / "config.yaml").is_file():
        raise ValueError(f"LIBERO config.yaml not found in {simulator.variables['LIBERO_CONFIG_PATH']}")
    if not Path(simulator.variables["__EGL_VENDOR_LIBRARY_FILENAMES"]).is_file():
        raise ValueError(f"LIBERO Mesa EGL vendor file not found under {simulator.variables['LIBERO_MESA_DIR']}")

    worker = "from examples.visualization.replay_libero import main; raise SystemExit(main(in_simulator=True))"
    command = [simulator.command[0], "-u", "-c", worker, *argv]
    with subprocess.Popen(command, env=simulator.variables, start_new_session=True) as process:
        try:
            return process.wait(timeout=timeout_seconds)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            # Stop the entire batch, including the render workers and their FFmpeg children.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            raise


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(argv: list[str] | None = None, *, in_simulator: bool = False) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path, help="the PEAR eval dump")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--line", type=positive_int, help="render this 1-based JSONL line")
    select.add_argument("--episode-uid", help="select by extra_fields.episode.uid")
    parser.add_argument("--limit", type=positive_int, help="process at most this many selected episodes")
    parser.add_argument("--camera", choices=(*LiberoEnv.CAMERAS, "both"), default="both")
    parser.add_argument("--output-dir", type=Path, help="default: a <dump_stem>_videos directory beside the dump")
    parser.add_argument(
        "--workers", type=positive_int, default=1, help="concurrent episode render processes (default: 1)"
    )
    parser.add_argument("--dry-run", action="store_true", help="validate the selected records without opening LIBERO")
    parser.add_argument("--timeout-seconds", type=positive_int, help="wall-time limit for the entire replay run")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)

    if not args.jsonl.is_file():
        parser.error(f"eval dump not found: {args.jsonl}")
    if not args.dry_run and not in_simulator:
        try:
            return run_with_mesa(argv, args.timeout_seconds)
        except subprocess.TimeoutExpired:
            logger.error("Replay timed out after %s seconds", args.timeout_seconds)
            return 124
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    output_dir = args.output_dir or args.jsonl.with_name(f"{args.jsonl.stem}_videos")
    cameras = LiberoEnv.CAMERAS if args.camera == "both" else (args.camera,)
    use_pool = args.workers > 1 and not args.dry_run and args.line is None and args.limit != 1
    # Start with fresh processes so each worker owns its EGL context and simulator state.
    executor = (
        ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=get_context("spawn"),
            initializer=partial(logging.basicConfig, level=logging.INFO, format=LOG_FORMAT),
        )
        if use_pool
        else nullcontext()
    )
    count = 0
    pending: set[Future[None]] = set()
    with executor as pool:
        for episode in islice(read_episodes(args.jsonl, args.line, args.episode_uid), args.limit):
            count += 1
            logger.info(
                "%s uid=%s, actions=%d, recorded_success=%s",
                episode.name,
                episode.uid,
                len(episode.actions),
                episode.success,
            )
            if episode.chunk_steps is not None:
                logger.info("Native steps per turn: %s", list(episode.chunk_steps))
            if args.dry_run:
                continue
            output_dir.mkdir(parents=True, exist_ok=True)
            outcome = "success" if episode.success else "failure"
            output = output_dir / f"{episode.name}_{args.camera}_{outcome}.mp4"
            if pool is None:
                render_and_report(episode, cameras, output)
            else:
                pending.add(pool.submit(render_and_report, episode, cameras, output))
                if len(pending) == args.workers:
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        future.result()
        for future in pending:
            future.result()
    if not count:
        parser.error("no matching episodes found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
