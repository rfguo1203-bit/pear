"""Export a PEAR SFT LoRA checkpoint as a standalone Hugging Face model."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import PeftConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoProcessor


def merge_adapter(base: Path, adapter: Path, output: Path) -> None:
    """Merge the exact adapter tensors into a CPU model and save it with its processor."""
    config = PeftConfig.from_pretrained(adapter)
    state = load_file(adapter / "adapter_model.safetensors")
    prefix = "base_model.model."
    a_suffix, b_suffix = ".lora_A.weight", ".lora_B.weight"
    modules = {key.removeprefix(prefix).removesuffix(a_suffix) for key in state if key.endswith(a_suffix)}
    expected = {prefix + name + suffix for name in modules for suffix in (a_suffix, b_suffix)}
    if not modules or state.keys() != expected:
        raise ValueError("Expected paired LoRA A/B tensors for every adapted module")
    # veRL reconstructs suffix-based targets. Keep the full names to recover the original scope.
    config.target_modules = modules
    model, loading = AutoModelForImageTextToText.from_pretrained(
        base, dtype=torch.float32, local_files_only=True, output_loading_info=True
    )
    problems = {key: loading[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys") if loading.get(key)}
    if problems:
        raise ValueError(f"Incomplete base model reconstructed from the checkpoint: {problems}")

    peft_model = get_peft_model(model, config)
    result = set_peft_model_state_dict(peft_model, state)
    missing = [key for key in result.missing_keys if ".lora_" in key]
    if missing or result.unexpected_keys:
        raise ValueError(f"Adapter does not match the reconstructed model: {missing=}, {result.unexpected_keys=}")

    merged = peft_model.merge_and_unload(safe_merge=True).to(torch.bfloat16)
    merged.save_pretrained(output)
    AutoProcessor.from_pretrained(base, local_files_only=True).save_pretrained(output)
    config.base_model_name_or_path = None  # the original training base is supplied explicitly when reusing the adapter
    config.save_pretrained(output / "lora_adapter")
    shutil.copyfile(adapter / "adapter_model.safetensors", output / "lora_adapter/adapter_model.safetensors")


def export_checkpoint(checkpoint: Path, output: Path) -> None:
    checkpoint = checkpoint.resolve(strict=True)
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    metadata = checkpoint / "lora_train_meta.json"
    if not metadata.is_file():
        raise ValueError(f"Missing LoRA metadata in {checkpoint}; select a LoRA global_step_* directory")
    config = json.loads(metadata.read_text())
    if int(config["r"]) <= 0 or int(config["lora_alpha"]) <= 0:
        raise ValueError(f"Invalid LoRA rank or alpha in {metadata}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp)
        base = staged / "reconstructed"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "verl.model_merger",
                "merge",
                "--backend",
                "fsdp",
                "--local_dir",
                str(checkpoint),
                "--target_dir",
                str(base),
            ],
            check=True,
        )
        merged = staged / "merged"
        merge_adapter(base, base / "lora_adapter", merged)
        merged.rename(output)
    print(f"Exported merged model and processor to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Local trusted veRL global_step_* checkpoint")
    parser.add_argument("output", type=Path, help="New directory for the merged model")
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
