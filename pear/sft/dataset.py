from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from pear.agent_loop.protocol import JsonBlockProtocol
from pear.sft.capture import TRAJECTORY_VERSION
from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder

TURN_END = "<|im_end|>"
THINK_END = "</think>"


def assistant_target(turn: dict, target: str) -> str:
    """Recover the exact fenced JSON action consumed by PEAR and optionally its preceding reasoning."""
    reasoning, boundary, answer = turn["answer"].rpartition(THINK_END)
    blocks = list(JsonBlockProtocol.JSON_BLOCK_PATTERN.finditer(answer))
    if not blocks or json.loads(blocks[-1][1]) != turn["action"]:
        raise ValueError("The assistant's last JSON block does not match the executed action")
    action = blocks[-1][0]
    if target == "reasoning":
        if not boundary:
            raise ValueError("The teacher answer has no </think> boundary")
        reasoning = reasoning.removeprefix("<think>").lstrip("\n")
        return reasoning + boundary + answer[: blocks[-1].end()]
    return action


class PearSFTDataset(Dataset):
    """Turn PEAR capture directories into veRL SFT samples with rollout-equivalent chat boundaries."""

    def __init__(self, parquet_files, tokenizer, config, processor=None, max_samples=-1):
        # veRL's custom dataset factory names this argument parquet_files even for non-Parquet datasets.
        if isinstance(parquet_files, str):
            parquet_files = [parquet_files]
        if processor is None or not hasattr(processor, "get_rope_index") or processor.config.model_type != "qwen3_5":
            raise ValueError("PEAR SFT requires a dense Qwen3.5 model with its multimodal processor")
        if config.get("pad_mode", "no_padding") != "no_padding":
            raise ValueError("PEAR SFT uses veRL's no_padding collation")

        self.tokenizer = tokenizer
        self.processor = processor
        self.target = config.get("pear_target", "action")
        if self.target not in {"action", "reasoning"}:
            raise ValueError(f"Unsupported PEAR target: {self.target}")
        self.max_length = int(config["max_length"])
        turns_per_sample = int(config.get("pear_turns_per_sample", 0))
        if self.max_length <= 0 or turns_per_sample < 0:
            raise ValueError("max_length must be positive and pear_turns_per_sample cannot be negative")

        self.builder = create_continuous_token_builder(
            tokenizer,
            hf_model_type=processor.config.model_type,
            chat_template_kwargs={"enable_thinking": self.target == "reasoning"},
            processor=processor,
        )
        self.image_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.turn_end_id = tokenizer.convert_tokens_to_ids(TURN_END)
        self.records = []
        self.samples = []
        uids = set()
        for capture_dir in parquet_files:
            for path in sorted(Path(capture_dir).glob("*/trajectory.json")):
                if path.parent.name.startswith("."):
                    continue  # an interrupted capture may leave its unpublished staging directory
                record = json.loads(path.read_text())
                if (
                    record["version"] != TRAJECTORY_VERSION
                    or not record["success"]
                    or record["uid"] != path.parent.name
                    or not record["turns"]
                    or len(record["turns"]) != record["num_chunks"]
                    or record["uid"] in uids
                ):
                    raise ValueError(f"Invalid or duplicate PEAR trajectory: {path}")
                uids.add(record["uid"])
                self.records.append(record)
                turns = record["turns"]
                window = turns_per_sample or len(turns)
                for start in range(0, len(turns), window):
                    self.samples.append((path.parent, record["system_prompt"], turns[start : start + window]))
        if max_samples >= 0:
            self.samples = self.samples[:max_samples]
        if not self.samples:
            raise ValueError(f"No successful PEAR capture samples in {list(parquet_files)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        directory, system_prompt, turns = self.samples[index]
        messages = [{"role": "system", "content": system_prompt}]
        images = []
        input_ids, mask = [], []
        for turn in turns:
            content = []
            turn_images = []
            for block in turn["observation"]:
                if block["type"] == "image":
                    with Image.open(directory / block["image"]) as image:
                        frame = image.convert("RGB")
                    turn_images.append(frame)
                    content.append({"type": "image", "image": frame})
                else:
                    content.append(block)
            if not turn_images:
                raise ValueError(f"{directory}: observation contains no frames")
            images.extend(turn_images)
            observation = {"role": "user", "content": content}
            if input_ids:
                merged = self.builder.merge_context_tokens(messages, [*messages, observation], input_ids)
                input_ids = merged.token_ids
                mask, _ = self.builder.align_response_metadata(merged, mask, None)
            else:
                input_ids = self.builder.build_initial_tokens([*messages, observation], images=turn_images)
                mask = [0] * len(input_ids)
            reply = assistant_target(turn, self.target)
            target_ids = self.tokenizer.encode(reply, add_special_tokens=False) + [self.turn_end_id]
            merged = self.builder.merge_assistant_tokens(input_ids, target_ids)
            input_ids = merged.token_ids
            mask, _ = self.builder.align_response_metadata(merged, mask, None)
            messages.extend([observation, {"role": "assistant", "content": reply}])

        if len(input_ids) > self.max_length:
            raise ValueError(
                f"{directory}: {len(input_ids)} tokens exceed MAX_LENGTH={self.max_length}. "
                "Increase MAX_LENGTH or use fewer TURNS_PER_SAMPLE."
            )
        return pack_sft_sample(
            input_ids, mask, images, self.processor, self.image_token_id, self.turn_end_id, len(turns), str(directory)
        )


def pack_sft_sample(
    input_ids: list[int],
    mask: list[int],
    images: list[Image.Image],
    processor,
    image_token_id: int,
    turn_end_id: int,
    assistant_turns: int,
    sample_id: str,
    vision=None,
) -> dict:
    """Pack a no-padding Qwen3.5 sample and validate its supervised and visual token spans."""
    ids = torch.tensor(input_ids, dtype=torch.long)
    loss_mask = torch.tensor(mask, dtype=torch.long)
    if ids.shape != loss_mask.shape or not len(ids) or loss_mask[0] or not loss_mask.any():
        raise ValueError(f"{sample_id}: invalid assistant loss mask")
    if vision is None:
        vision = processor.image_processor(images=images, return_tensors="pt")
    grid = vision["image_grid_thw"]
    image_mask = ids == image_token_id
    patch_counts = grid.prod(dim=-1)
    image_token_counts = patch_counts // processor.image_processor.merge_size**2
    image_start = torch.where(image_mask & ~torch.nn.functional.pad(image_mask[:-1], (1, 0)))[0]
    image_end = torch.where(image_mask & ~torch.nn.functional.pad(image_mask[1:], (0, 1)))[0]
    if not torch.equal(image_end - image_start + 1, image_token_counts) or loss_mask[image_mask].any():
        raise ValueError(f"{sample_id}: vision placeholder spans do not match the unsupervised image features")
    if int(((ids == turn_end_id) & loss_mask.bool()).sum()) != assistant_turns:
        raise ValueError(f"{sample_id}: each assistant target must supervise exactly one end-of-turn token")

    attention_mask = torch.ones_like(ids).unsqueeze(0)
    vision_positions, _ = processor.get_rope_index(
        input_ids=ids.unsqueeze(0),
        attention_mask=attention_mask,
        image_grid_thw=grid,
        mm_token_type_ids=image_mask.long().unsqueeze(0),
    )
    position_ids = torch.cat((torch.arange(len(ids)).unsqueeze(0), vision_positions[:, 0]), dim=0)
    return {
        "input_ids": ids,
        "position_ids": position_ids,
        "loss_mask": loss_mask,
        "multi_modal_inputs": {
            "pixel_values": vision["pixel_values"].to(torch.bfloat16),
            "image_grid_thw": grid,
            "images_seqlens": torch.repeat_interleave(grid[:, 1] * grid[:, 2], grid[:, 0]),
        },
    }


def preflight(args: argparse.Namespace) -> None:
    """Exercise the actual student processor and training samples before allocating the trainer."""
    from verl.utils.tokenizer import hf_processor, hf_tokenizer

    tokenizer = hf_tokenizer(args.model)
    processor = hf_processor(args.model)
    config = {
        "max_length": args.max_length,
        "pear_target": args.target,
        "pear_turns_per_sample": args.turns_per_sample,
    }
    names = {"train": args.train, "val": args.val}
    seen_states = set()
    if args.general_data and (args.batch_size < 2 or args.batch_size % 2 or args.epochs < 1):
        raise ValueError("Mixed SFT requires an even global batch size >= 2 and positive epochs")
    for name, directory in names.items():
        if directory is None:
            continue
        dataset = PearSFTDataset(directory, tokenizer, config, processor)
        states = {json.dumps(record["env"], sort_keys=True) for record in dataset.records}
        if states & seen_states:
            raise ValueError("Training and validation captures include the same environment initial states")
        seen_states.update(states)
        mixed_train = name == "train" and args.general_data
        if len(dataset) < args.batch_size and not mixed_train:
            raise ValueError(f"{name}: {len(dataset)} samples for BATCH_SIZE={args.batch_size} would yield no batches")
        lengths, labels = [], []
        for sample in dataset:
            lengths.append(len(sample["input_ids"]))
            labels.append(int(sample["loss_mask"].sum()))
        print(
            json.dumps(
                {
                    "split": name,
                    "target": args.target,
                    "episodes": len(dataset.records),
                    "initial_states": len(states),
                    "suites": dict(Counter(record["env"]["suite"] for record in dataset.records)),
                    "samples": len(lengths),
                    "tokens_min": min(lengths),
                    "tokens_max": max(lengths),
                    "supervised_tokens": sum(labels),
                }
            ),
            flush=True,
        )
        if mixed_train:
            from pear.sft.general import FastRUAVQADataset
            from pear.sft.mix import BalancedMixSampler

            general = FastRUAVQADataset(
                args.general_data, tokenizer, processor, args.max_length, args.general_target
            )
            sampler = BalancedMixSampler(len(dataset), len(general), args.batch_size, 1, 0, args.mix_seed)
            checked = {}
            for epoch in range(args.epochs):
                sampler.set_epoch(epoch)
                order = list(sampler)
                robot_indices = [index for index in order if index < len(dataset)]
                indices = [index - len(dataset) for index in order if index >= len(dataset)]
                for index in indices:
                    if index not in checked:
                        sample = general[index]
                        checked[index] = (len(sample["input_ids"]), int(sample["loss_mask"].sum()))
                print(
                    json.dumps(
                        {
                            "split": "train_mix",
                            "general_target": args.general_target,
                            "epoch": epoch + 1,
                            "robot_samples": len(robot_indices),
                            "robot_padded_samples": len(robot_indices) - len(dataset),
                            "robot_supervised_tokens": sum(labels[i] for i in robot_indices),
                            "vqa_samples": len(indices),
                            "vqa_bank_size": len(general),
                            "vqa_unique_checked": len(checked),
                            "vqa_tokens_min": min(checked[i][0] for i in indices),
                            "vqa_tokens_max": max(checked[i][0] for i in indices),
                            "vqa_supervised_tokens": sum(checked[i][1] for i in indices),
                            "steps_per_epoch": sampler.samples_per_source * 2 // args.batch_size,
                            "sample_ratio": [0.5, 0.5],
                            "loss_weights": [0.5, 0.5],
                        }
                    ),
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=preflight.__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--val")
    parser.add_argument("--target", choices=("action", "reasoning"), default="action")
    parser.add_argument("--max-length", type=int, default=16384)
    parser.add_argument("--turns-per-sample", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--general-target", choices=["27b", "2b"], default="27b")
    parser.add_argument("--general-data", help="Extracted Fast-RUA-SFT-VQA snapshot (train only)")
    parser.add_argument("--mix-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1, help="Preflight VQA draws for each planned mixed epoch")
    preflight(parser.parse_args())


if __name__ == "__main__":
    main()
