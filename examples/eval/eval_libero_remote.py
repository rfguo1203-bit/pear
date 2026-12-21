"""Run from AgenticRobotics or src/pear. Uses WORK_DIR/envs/libero and Mesa.
python eval_libero_remote.py --base-url http://HOST:8000/v1 --run runs/probe
Default: one episode. Pass --all for the standard 2000. Use a fresh --run.
OPENAI_API_KEY is optional. No Ray, local model, or local vLLM server.
"""
import argparse
import base64
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import io
import itertools
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import urllib.request
import urllib.error


def setup(root):
    work = Path(os.environ["WORK_DIR"]).resolve()
    env = work / "envs/libero"
    mesa = work / "envs/mesa"
    python = env / "bin/python"
    if not python.exists() or not mesa.is_dir():
        raise SystemExit(f"Check WORK_DIR: expected {python} and {mesa}")
    xdg = Path(tempfile.gettempdir()) / f"xdg_{os.getuid()}"
    xdg.mkdir(mode=0o700, exist_ok=True)
    os.environ.update(
        LIBERO_CONFIG_PATH=str(env / "etc/libero"), LIBERO_MESA_DIR=str(mesa),
        LD_LIBRARY_PATH=os.pathsep.join(filter(None, [str(mesa/"lib"), os.getenv("LD_LIBRARY_PATH")])),
        __EGL_VENDOR_LIBRARY_FILENAMES=str(mesa/"share/glvnd/egl_vendor.d/50_mesa.json"),
        LIBGL_DRIVERS_PATH=str(mesa/"lib/dri"), GALLIUM_DRIVER="llvmpipe",
        LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="4", XDG_RUNTIME_DIR=str(xdg),
        CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONPATH=str(root))
    if os.getenv("_PEAR_REMOTE_BOOT") != str(os.getpid()):
        os.environ["_PEAR_REMOTE_BOOT"] = str(os.getpid())
        os.execv(str(python), [str(python), *sys.argv])
    sys.path.insert(0, str(root))


def api(args, path, body=None):
    headers = {"Content-Type": "application/json"}
    if os.getenv("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
    req = urllib.request.Request(args.base_url.rstrip("/") + path,
                                 None if body is None else json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} {path}: {exc.read(600).decode(errors='replace')}") from exc


def observation(env, result):
    from pear.agent_loop.protocol import JsonBlockProtocol
    reminder = "The current camera frames follow. End your response with one json block containing the next action."
    parts = [{"type": "text", "text": JsonBlockProtocol.turn_text(result["state"], reminder)}]
    for name, image in zip(env.CAMERAS, result["images"], strict=True):
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        parts.extend([{"type": "text", "text": f"[{name}]"},
                      {"type": "image_url", "image_url": {"url": url}}])
    return {"role": "user", "content": parts}


def evaluate(job):
    from pear.agent_loop.episode import Episode
    from pear.agent_loop.protocol import JsonBlockProtocol as Protocol
    from pear.envs.libero.env import LiberoEnv
    args, spec = job
    ep = Episode(spec)
    env = LiberoEnv(**spec)
    outputs = []
    reason = "turn_limit"
    try:
        uid = ep.uid if args.reuse else None
        result = env.rollout([], None, scene_uid=uid)
        template = (args.root / "pear/envs/system_prompt.md").read_text()
        prompt = Protocol.system_prompt(template, env.environment_prompt(result), result["instruction"])
        messages = [{"role": "system", "content": prompt}]
        for _ in range(args.max_turns):
            messages.append(observation(env, result))
            choice = api(args, "/chat/completions", dict(
                model=args.model, messages=messages, temperature=args.temperature,
                max_tokens=args.max_tokens, stream=False,
                chat_template_kwargs={"thinking": args.thinking}))["choices"][0]
            answer = choice["message"].get("content") or ""
            outputs.append(answer)
            if choice.get("finish_reason") == "length":
                reason = "length"
                break
            blocks = Protocol.JSON_BLOCK_PATTERN.findall(answer)
            try:
                if len(blocks) != 1:
                    raise ValueError("expected one fenced json action")
                action = json.loads(blocks[0])
                Protocol.check_action(action, env.SCHEMA)
            except ValueError as exc:
                reason = "parse"
                print(f"{spec}: {exc}", file=sys.stderr, flush=True)
                break
            messages.append({"role": "assistant", "content": answer})
            result = env.rollout(ep.actions, action, scene_uid=uid, require_cached_scene=args.reuse)
            ep.update(result)
            if ep.done:
                reason = "env"
                break
        return dict(step=args.step, uid=ep.uid, data_source=spec["suite"], score=int(ep.success),
                    num_turns=len(outputs), input=prompt, output=outputs, model=args.model,
                    extra_fields={"episode": ep.record(), "end_reason": reason})
    finally:
        env._close_scene()


def indices(value):
    if isinstance(value, list):
        return value
    lo, _, hi = str(value).partition("-")
    return range(int(lo), int(hi or lo)+1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    p.add_argument("--model", default=os.getenv("REMOTE_MODEL"))
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--step", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-turns", type=int, default=520)
    p.add_argument("--max-tokens", type=int, default=2048, help="per response")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--temperature", type=float, default=0)
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--reuse", action="store_true", help="keep the simulator scene between turns")
    p.add_argument("--episodes", type=Path, help="PEAR LIBERO suite/task_id/trial_id config")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--limit", type=int, default=1)
    group.add_argument("--all", action="store_true")
    a = p.parse_args()
    if not a.base_url or not os.getenv("WORK_DIR"):
        p.error("set WORK_DIR and --base-url http://HOST:PORT/v1")
    if min(a.limit, a.workers, a.max_turns, a.max_tokens, a.timeout) <= 0:
        p.error("limits, workers and timeout must be positive")
    roots = [Path.cwd()/"src/pear", Path.cwd(), *Path(__file__).resolve().parents]
    a.root = next((r for r in roots if (r/"pear/envs/libero/env.py").is_file()), None)
    if not a.root:
        p.error("run from AgenticRobotics or src/pear with submodules checked out")
    setup(a.root)
    if not a.model:
        ids = [row["id"] for row in api(a, "/models")["data"]]
        if len(ids) != 1:
            p.error(f"select --model from {ids}")
        a.model = ids[0]
    config = a.episodes or a.root/"pear/envs/libero/configs/libero_all.json"
    env = json.loads(config.read_text())["env"]
    suites = env["suite"] if isinstance(env["suite"], list) else [env["suite"]]
    specs = [dict(suite=s, task_id=t, trial_id=i) for s,t,i in itertools.product(
        suites, indices(env["task_id"]), indices(env["trial_id"]))]
    if not a.all:
        specs = specs[:a.limit]
    if not specs:
        p.error("empty episode selection")
    dest = a.run/"val_dumps"
    dest.mkdir(parents=True, exist_ok=True)
    summary = dest/f"eval_{a.step}_summary.json"
    if summary.exists():
        p.error("choose a fresh --run or --step")
    scores = defaultdict(list)
    reasons = defaultdict(int)
    print(f"Evaluating {a.model} on {len(specs)} episodes", flush=True)
    with (dest/f"eval_{a.step}.jsonl").open("x") as out, ProcessPoolExecutor(
            max_workers=a.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, row in enumerate(pool.map(evaluate, ((a,s) for s in specs)), 1):
            out.write(json.dumps(row, default=lambda x: x.tolist())+"\n")
            out.flush()
            scores[row["data_source"]].append(row["score"])
            reason = row["extra_fields"]["end_reason"]
            reasons[reason] += 1
            print(i, row["data_source"], reason, row["score"], flush=True)
    stats = dict(step=a.step, model=a.model, episodes=len(specs), end_reasons=reasons,
                 score=sum(map(sum, scores.values()))/len(specs),
                 by_data_source={k: dict(episodes=len(v), score=sum(v)/len(v)) for k,v in scores.items()})
    summary.write_text(json.dumps(stats, indent=2)+"\n")
    print(stats)


if __name__ == "__main__":
    main()
