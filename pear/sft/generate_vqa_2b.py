"""Generate a separate PEAR VQA bank from the original prompts using offline vLLM."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

from PIL import Image


def request(row: dict, root: Path, processor) -> dict:
    history = row["messages"][:-1]
    if not history or history[-1]["role"] != "user" or row["messages"][-1]["role"] != "assistant":
        raise ValueError(f"Invalid final turn: {row['id']}")
    paths = [b["image"] for m in history if isinstance(m["content"], list)
             for b in m["content"] if b["type"] == "image"]
    if len(paths) != 1 or paths != row["images"]:
        raise ValueError(f"Expected the released single-image VQA format: {row['id']}")
    path = (root / paths[0]).resolve()
    if not path.is_relative_to((root / "images").resolve()):
        raise ValueError("Image outside snapshot")
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    prompt = processor.apply_chat_template(history, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    if not prompt.endswith("<think>\n"):
        raise ValueError("Unexpected thinking prefix")
    return {"prompt": prompt, "multi_modal_data": {"image": rgb}}


def parse_reply(text: str, finish: str) -> dict | None:
    if finish != "stop":
        return None
    text = text.removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
    if text.count("</think>") != 1 or any(t in text for t in ("<think>", "<|im_", "<|endoftext|>", "<|image_pad|>")):
        return None
    reasoning, answer = text.split("</think>")
    if not answer.strip():
        return None
    return {"role": "assistant", "reasoning_content": reasoning, "content": answer.removeprefix("\n\n")}


def atomic(path: Path, value: object) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False))
    temp.replace(path)


def generate(args: argparse.Namespace, root: Path, out: Path) -> None:
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    model = Path(args.model).resolve()
    source = root / "answers.jsonl"
    offsets = [int(line.split()[0]) for line in (root / "answers.index").read_text().splitlines()]
    if not offsets or len(offsets) != json.loads((root / "source.json").read_text())["trainable"]:
        raise ValueError("Invalid source index")
    if args.limit:
        offsets = offsets[:args.limit]
    config = dict(model=str(model), source=str(root), count=len(offsets), batch=args.batch_size,
                  max_tokens=args.max_tokens, context=args.context, seed=args.seed,
                  index=hashlib.sha256((root / "answers.index").read_bytes()).hexdigest(),
                  source_mtime=source.stat().st_mtime_ns, version=1)
    manifest = out / "generation.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError("Generation settings changed. Choose a new output directory.")
    elif any(p.name != ".lock" for p in out.iterdir()):
        raise ValueError("Use a new output directory")
    else:
        atomic(manifest, config)
    if (out / "source.json").exists():
        print("Already complete", out)
        return
    chunks = out / "chunks"
    chunks.mkdir(exist_ok=True)
    processor = AutoProcessor.from_pretrained(str(model))
    engine = None
    starts = range(0, len(offsets), args.batch_size)
    with source.open("rb") as stream:
        for start in starts:
            chunk = chunks / f"{start:08d}.json"
            if chunk.exists():
                continue
            if engine is None:
                engine = LLM(model=str(model), max_model_len=args.context, tensor_parallel_size=args.tp,
                             limit_mm_per_prompt={"image": 1, "video": 0}, seed=args.seed)
            batch = []
            for offset in offsets[start:start + args.batch_size]:
                stream.seek(offset)
                batch.append(request(json.loads(stream.readline()), root, processor))
            params = [SamplingParams(max_tokens=args.max_tokens, temperature=0.6, top_p=0.95, top_k=20,
                                     seed=args.seed + start + i, skip_special_tokens=False)
                      for i in range(len(batch))]
            results = engine.generate(batch, params, use_tqdm=False)
            records = []
            for item, result in zip(batch, results, strict=True):
                output = result.outputs[0]
                records.append([parse_reply(output.text, output.finish_reason), len(output.token_ids)])
            atomic(chunk, records)
            print(f"Processed {start + len(batch)}/{len(offsets)}", flush=True)
    publish(root, out, offsets, args.batch_size, config)


def publish(root: Path, out: Path, offsets: list[int], batch_size: int, config: dict) -> None:
    """Publish a training snapshot only after all chunks have completed."""
    accepted = 0
    with (root / "answers.jsonl").open("rb") as src, (out / "answers.jsonl.tmp").open("wb") as data, \
            (out / "answers.index.tmp").open("w") as index, (out / "rejected.txt").open("w") as rejected:
        for start in range(0, len(offsets), batch_size):
            records = json.loads((out / "chunks" / f"{start:08d}.json").read_text())
            for offset, (reply, length) in zip(offsets[start:start + batch_size], records, strict=True):
                src.seek(offset)
                row = json.loads(src.readline())
                if reply is None:
                    print(row["id"], file=rejected)
                    continue
                row["messages"][-1] = reply
                sample = {k: row[k] for k in ("id", "messages", "images")}
                sample["topic"] = row.get("topic", "vqa")
                print(data.tell(), length, sample["topic"], file=index)
                data.write((json.dumps(sample, ensure_ascii=False) + "\n").encode())
                accepted += 1
    if not accepted:
        raise ValueError("No valid answers. Check model, thinking template and token budget.")
    for name in ("answers.index", "answers.jsonl"):
        (out / (name + ".tmp")).replace(out / name)
    images = out / "images"
    if not images.is_symlink():
        images.symlink_to((root / "images").resolve(), target_is_directory=True)
    if images.resolve() != (root / "images").resolve():
        raise ValueError("Mismatched image link")
    meta = dict(format="pear-2b-vqa-v1", teacher_supervision="full-thinking-v1", trainable=accepted,
                rejected=len(offsets) - accepted, generation=config)
    atomic(out / "source.json", meta)
    print(f"Published {accepted} valid answers, rejected {meta['rejected']} in {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "output", "model"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--limit", type=int, default=0, help="First N samples, 0 for all")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--context", type=int, default=65536)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tp", type=int, default=1)
    args = parser.parse_args()
    root, out = args.source.resolve(), args.output.resolve()
    if out.is_relative_to(root) or args.limit < 0 or min(args.tp, args.batch_size, args.max_tokens) < 1:
        parser.error("Use a separate output outside the source and valid generation parameters")
    if args.context <= args.max_tokens or not (args.model / "config.json").is_file():
        parser.error("Check model directory and context budget")
    if json.loads((root / "source.json").read_text())["format"] != "qwen-native-last-answer-v1":
        parser.error("Expected original Fast-RUA VQA snapshot")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generate(args, root, out)


if __name__ == "__main__":
    main()
