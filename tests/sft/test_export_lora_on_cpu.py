import json

import pytest
import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Qwen2VLImageProcessor,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
    TokenizersBackend,
)

from pear.sft.export_lora import export_checkpoint


def test_merge_recovers_exact_lora_scope_and_preserves_processor(tmp_path):
    config = Qwen3_5Config(
        text_config={
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "layer_types": ["full_attention", "full_attention"],
        },
        vision_config={"depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2, "out_hidden_size": 16},
    )
    checkpoint = tmp_path / "global_step_1"
    base = checkpoint / "huggingface"
    model = Qwen3_5ForConditionalGeneration(config)
    model.config.architectures = ["Qwen3_5ForConditionalGeneration"]
    model.config.save_pretrained(base)
    tokenizer = TokenizersBackend(tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")))
    Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(),
        tokenizer=tokenizer,
        video_processor=Qwen3VLVideoProcessor(),
        chat_template="{{ messages[0].content }}",
    ).save_pretrained(base)

    target = "model.language_model.layers.0.self_attn.q_proj"
    untouched = "model.language_model.layers.1.self_attn.q_proj"
    lora = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=[target]))
    with torch.no_grad():
        for name, parameter in lora.named_parameters():
            if ".lora_" in name:
                parameter.fill_(0.125)
    (checkpoint / "fsdp_config.json").write_text(json.dumps({"fsdp_version": 2, "world_size": 1}))
    (checkpoint / "lora_train_meta.json").write_text(json.dumps({"r": 2, "lora_alpha": 4, "task_type": "CAUSAL_LM"}))
    # The veRL merger reconstructs BF16 shards before PEFT merges them in FP32.
    lora.to(torch.bfloat16)
    torch.save(lora.state_dict(), checkpoint / "model_world_size_1_rank_0.pt")
    expected = lora.float().merge_and_unload(safe_merge=True).to(torch.bfloat16)

    output = tmp_path / "output"
    export_checkpoint(checkpoint, output)
    actual = AutoModelForImageTextToText.from_pretrained(output, dtype=torch.bfloat16)
    for name in (target, untouched):
        torch.testing.assert_close(actual.get_submodule(name).weight, expected.get_submodule(name).weight)
    assert AutoProcessor.from_pretrained(output).chat_template == "{{ messages[0].content }}"
    exported_config = json.loads((output / "lora_adapter/adapter_config.json").read_text())
    assert exported_config["target_modules"] == [target]


def test_export_rejects_full_sft_checkpoint_and_existing_output(tmp_path):
    checkpoint = tmp_path / "global_step_1"
    checkpoint.mkdir()
    with pytest.raises(ValueError, match="Missing LoRA metadata"):
        export_checkpoint(checkpoint, tmp_path / "new-output")
    with pytest.raises(FileExistsError):
        export_checkpoint(checkpoint, checkpoint)
