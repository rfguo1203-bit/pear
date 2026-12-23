import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from pear.sft.general import FastRUAVQADataset, final_teacher_reply
from pear.sft.mix import BalancedMixSampler, MixedSFTDataset, source_token_counts, weighted_loss_masks


@pytest.mark.parametrize(
    "robot_size,general_size,batch_size,replicas", [(13, 100, 8, 4), (1, 2, 4, 4), (17, 100, 6, 3)]
)
def test_every_global_batch_is_balanced(robot_size, general_size, batch_size, replicas):
    samplers = [
        BalancedMixSampler(robot_size, general_size, batch_size, replicas, rank, 42)
        for rank in range(replicas)
    ]
    local_size = batch_size // replicas
    for epoch in range(2):
        for sampler in samplers:
            sampler.set_epoch(epoch)
        orders = [list(sampler) for sampler in samplers]
        assert all(len(order) == len(samplers[0]) for order in orders)
        assert list(samplers[0]) == orders[0]
        visited = []
        for offset in range(0, len(orders[0]), local_size):
            batch = [i for order in orders for i in order[offset : offset + local_size]]
            assert len(batch) == batch_size
            assert sum(i < robot_size for i in batch) == batch_size // 2
            assert all(0 <= i < robot_size + general_size for i in batch)
            visited.extend(i for i in batch if i < robot_size)
        assert set(visited) == set(range(robot_size))
        assert len(visited) == samplers[0].samples_per_source


def test_general_rotation_and_validation():
    sampler = BalancedMixSampler(5, 30, 4, 1, 0, 42)
    first = sampler.general_indices()
    sampler.set_epoch(1)
    assert set(first).isdisjoint(sampler.general_indices())
    assert sampler.general_indices() == sampler.general_indices()
    with pytest.raises(ValueError, match="even global batch"):
        BalancedMixSampler(5, 30, 3, 1, 0, 42)
    with pytest.raises(ValueError, match="nonempty"):
        BalancedMixSampler(5, 0, 4, 1, 0, 42)


def test_source_weighted_token_mean_across_microbatches():
    # Robot/VQA supervised lengths are different, and even span different DP ranks.
    robot = torch.tensor([0, 1, 1, 1, 1])
    general = torch.tensor([0, 1])
    robot_counts = source_token_counts([robot], [0])
    general_counts = source_token_counts([general], [1])
    global_counts = robot_counts + general_counts
    assert global_counts.tolist() == [4, 1]
    robot_weights = weighted_loss_masks([robot], [0], global_counts)[0]
    general_weights = weighted_loss_masks([general], [1], global_counts)[0]
    assert robot_weights[0] == general_weights[0] == 0
    assert robot_weights.sum() == general_weights.sum() == 2.5
    assert robot_weights.sum() + general_weights.sum() == global_counts.sum()
    # Compare with the pinned veRL loss's left-shift and global normalization.
    from verl.utils.torch_functional import masked_sum

    robot_nll = torch.tensor([2.0, 4.0, 6.0, 8.0, 0.0])
    general_nll = torch.tensor([11.0, 0.0])
    mixed = (
        masked_sum(robot_nll, robot_weights.roll(-1)) + masked_sum(general_nll, general_weights.roll(-1))
    ) / global_counts.sum()
    assert mixed.item() == pytest.approx(0.5 * 5.0 + 0.5 * 11.0)
    with pytest.raises(ValueError, match="Both sources"):
        weighted_loss_masks([robot], [0], torch.tensor([4, 0]))


class DummyTokenizer:
    def convert_tokens_to_ids(self, token):
        return {"<|image_pad|>": 99, "<|im_end|>": 98}[token]

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        assert text == "Look carefully.</think>\n\nBlue."
        return [5, 6, 7]


class DummyProcessor:
    class image_processor:
        merge_size = 2

    def apply_chat_template(self, messages, **kwargs):
        assert messages[-1]["role"] == "user"
        assert len(messages) == 3  # The historical assistant reply is context only.
        assert kwargs["enable_thinking"] and kwargs["add_generation_prompt"] and not kwargs["tokenize"]
        return "prompt<think>\n"

    def __call__(self, text, images, **kwargs):
        assert text == ["prompt<think>\n"]
        assert len(images) == 1 and images[0].mode == "RGB"
        return {
            "input_ids": torch.tensor([[1, 99, 2, 3]]),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "pixel_values": torch.ones(4, 3),
        }

    def get_rope_index(self, input_ids, attention_mask, image_grid_thw, mm_token_type_ids):
        assert mm_token_type_ids.tolist() == [[0, 1, 0, 0, 0, 0, 0, 0]]
        return torch.zeros(3, 1, input_ids.shape[-1], dtype=torch.long), None


def vqa_fixture(root: Path) -> Path:
    (root / "images").mkdir()
    Image.new("RGB", (32, 32)).save(root / "images/example.img", format="PNG")
    row = {
        "id": "chartqa/test",
        "messages": [
            {"role": "user", "content": [{"type": "image", "image": "images/example.img"}]},
            {"role": "assistant", "content": "An earlier answer"},
            {"role": "user", "content": "What color is it?"},
            {"role": "assistant", "reasoning_content": "Look carefully.", "content": "Blue."},
        ],
        "images": ["images/example.img"],
        "teacher_ids": [123456, 123457],
        "prompt_sha256": "a different processor's hash",
    }
    (root / "answers.jsonl").write_text(json.dumps(row) + "\n")
    (root / "answers.index").write_text("0 100000 chartqa\n")  # Teacher length is NOT student length.
    (root / "source.json").write_text(json.dumps({
        "format": "qwen-native-last-answer-v1", "teacher_supervision": "full-thinking-v1", "trainable": 1
    }))
    return root


def test_vqa_reencodes_student_final_reply_and_preserves_mask(tmp_path):
    root = vqa_fixture(tmp_path)
    dataset = FastRUAVQADataset(root, DummyTokenizer(), DummyProcessor(), 8)
    sample = dataset[0]
    assert sample["input_ids"].tolist() == [1, 99, 2, 3, 5, 6, 7, 98]
    assert sample["loss_mask"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert sample["position_ids"].shape == (4, 8)
    assert sample["multi_modal_inputs"]["pixel_values"].dtype == torch.bfloat16
    assert sample["multi_modal_inputs"]["images_seqlens"].tolist() == [4]
    mixed = MixedSFTDataset([sample], dataset)
    assert mixed[0]["loss_source"] == 0
    assert mixed[1]["loss_source"] == 1
    assert "loss_source" not in sample
    with pytest.raises(ValueError, match="student tokens exceed"):
        FastRUAVQADataset(root, DummyTokenizer(), DummyProcessor(), 7)[0]


def test_missing_image_or_invalid_target_fails(tmp_path):
    root = vqa_fixture(tmp_path)
    (root / "images/example.img").unlink()
    with pytest.raises(FileNotFoundError):
        FastRUAVQADataset(root, DummyTokenizer(), DummyProcessor(), 8)[0]
    with pytest.raises(ValueError, match="missing final teacher answer"):
        final_teacher_reply([
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": ""},
        ], "test")


def test_generate_and_select_2b(tmp_path):
    from pear.sft.generate_vqa_2b import atomic, parse_reply, publish, request

    root = vqa_fixture(tmp_path)
    original = (root / "answers.jsonl").read_bytes()
    prompt = request(json.loads(original), root, DummyProcessor())
    assert "Blue." not in prompt["prompt"]
    out = tmp_path / "student"
    (out / "chunks").mkdir(parents=True)
    reply = parse_reply("Check.</think>\n\nGreen.<|im_end|>", "stop")
    atomic(out / "chunks/00000000.json", [[reply, 10], [None, 12]])
    publish(root, out, [0, 0], 2, {})
    assert (root / "answers.jsonl").read_bytes() == original
    assert (out / "rejected.txt").read_text().strip() == "chartqa/test"
    with pytest.raises(ValueError, match="expected 27b"):
        FastRUAVQADataset(out, DummyTokenizer(), DummyProcessor(), 8)
    with pytest.raises(ValueError, match="expected 2b"):
        FastRUAVQADataset(root, DummyTokenizer(), DummyProcessor(), 8, "2b")

    class StudentTokenizer(DummyTokenizer):
        def encode(self, text, add_special_tokens=False):
            assert text == "Check.</think>\n\nGreen."
            return [11, 12, 13]

    ds = FastRUAVQADataset(out, StudentTokenizer(), DummyProcessor(), 8, "2b")
    assert len(ds) == 1
    assert "teacher_ids" not in ds.row(0)
    assert ds[0]["input_ids"].tolist()[-4:] == [11, 12, 13, 98]
    assert ds[0]["loss_mask"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]


@pytest.mark.parametrize("text,finish", [
    ("thinking</think>answer", "length"), ("missing boundary", "stop"),
    ("thinking</think>  ", "stop"), ("a</think>b</think>c", "stop"),
])
def test_invalid_generation_is_rejected(text, finish):
    from pear.sft.generate_vqa_2b import parse_reply

    assert parse_reply(text, finish) is None
