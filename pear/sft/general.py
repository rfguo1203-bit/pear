"""Read Fast-RUA's published native VQA snapshot with the student's Qwen3.5 processor."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from pear.sft.dataset import THINK_END, TURN_END, pack_sft_sample


def final_teacher_reply(messages: list[dict], sample_id: str) -> str:
    """Convert the published final assistant text to a thinking-mode continuation."""
    if len(messages) < 2 or messages[-2]["role"] != "user" or messages[-1]["role"] != "assistant":
        raise ValueError(f"{sample_id}: expected a final user/assistant pair")
    answer = messages[-1].get("content")
    reasoning = messages[-1].get("reasoning_content")
    if not isinstance(answer, str) or not answer.strip() or not isinstance(reasoning, str):
        raise ValueError(f"{sample_id}: missing final teacher answer or reasoning")
    if any(marker in reasoning or marker in answer for marker in ("<think>", THINK_END, TURN_END, "<|im_start|>")):
        raise ValueError(f"{sample_id}: unexpected chat boundary inside teacher text")
    return reasoning + THINK_END + "\n\n" + answer


class FastRUAVQADataset(Dataset):
    """One published VQA conversation per sample; supervise only its final teacher reply.

    The 27B token IDs, prompt hash and indexed token lengths are not valid checks
    for a different student processor. Use the index solely for byte offsets.
    """

    def __init__(self, root: str | Path, tokenizer, processor, max_length: int,
                 answer_source: str = "27b") -> None:
        self.root = Path(root)
        self.path = self.root / "answers.jsonl"
        self.tokenizer = tokenizer
        self.processor = processor
        self.max_length = max_length
        self.image_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.turn_end_id = tokenizer.convert_tokens_to_ids(TURN_END)
        if max_length <= 0:
            raise ValueError("max_length must be positive")
        meta = json.loads((self.root / "source.json").read_text())
        formats = {"27b": "qwen-native-last-answer-v1", "2b": "pear-2b-vqa-v1"}
        if (
            answer_source not in formats or meta.get("format") != formats[answer_source]
            or meta.get("teacher_supervision") != "full-thinking-v1"
        ):
            raise ValueError(f"{self.root}: expected {answer_source} full-thinking VQA snapshot")
        if not (self.root / "images").is_dir():
            raise ValueError(f"{self.root}: extract images_shards/*.tar before training")
        size = self.path.stat().st_size
        self.offsets: list[int] = []
        with (self.root / "answers.index").open() as stream:
            for line in stream:
                offset, length, _topic = line.split()
                offset = int(offset)
                if not 0 <= offset < size or int(length) <= 0 or (
                    self.offsets and offset <= self.offsets[-1]
                ):
                    raise ValueError(f"{self.root}: invalid answers.index offset/length: {line.strip()}")
                self.offsets.append(offset)
        if not self.offsets or len(self.offsets) != meta.get("trainable"):
            raise ValueError(f"{self.root}: incomplete VQA index")

    def __len__(self) -> int:
        return len(self.offsets)

    def row(self, index: int) -> dict:
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            return json.loads(stream.readline())

    def __getitem__(self, index: int) -> dict:
        row = self.row(index)
        sample_id = f"Fast-RUA VQA {row['id']}"
        messages = row["messages"]
        reply = final_teacher_reply(messages, sample_id)
        history = messages[:-1]
        paths = [
            block["image"]
            for message in history
            if isinstance(message["content"], list)
            for block in message["content"]
            if block["type"] == "image"
        ]
        if not paths or paths != row["images"]:
            raise ValueError(f"{sample_id}: image manifest does not match prompt image order")
        images = []
        for path in paths:
            with Image.open(self.root / path) as image:
                images.append(image.convert("RGB"))

        prompt = self.processor.apply_chat_template(
            history, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        if not prompt.endswith("<think>\n"):
            raise ValueError(f"{sample_id}: unexpected Qwen3.5 thinking generation prefix")
        encoded = self.processor(text=[prompt], images=images, return_tensors="pt", padding=False)
        prompt_ids = encoded["input_ids"][0].tolist()
        target_ids = self.tokenizer.encode(reply, add_special_tokens=False) + [self.turn_end_id]
        input_ids = prompt_ids + target_ids
        if len(input_ids) > self.max_length:
            raise ValueError(
                f"{sample_id}: {len(input_ids)} student tokens exceed MAX_LENGTH={self.max_length}. "
                "Increase MAX_LENGTH; VQA targets are never silently truncated."
            )
        mask = [0] * len(prompt_ids) + [1] * len(target_ids)
        return pack_sft_sample(
            input_ids, mask, images, self.processor, self.image_token_id, self.turn_end_id, 1, sample_id,
            vision=encoded,
        )
