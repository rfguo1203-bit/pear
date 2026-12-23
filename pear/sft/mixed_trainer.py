"""A narrow extension of the pinned veRL trainer for mixed PEAR/VQA SFT."""

from __future__ import annotations

import hydra
import torch
from omegaconf import DictConfig
from tensordict import TensorDict
from torchdata.stateful_dataloader import StatefulDataLoader

from pear.sft.general import FastRUAVQADataset
from pear.sft.mix import BalancedMixSampler, MixedSFTDataset, source_token_counts, weighted_loss_masks
from verl.trainer.sft_trainer import SFTTrainer
from verl.utils.device import auto_set_device, get_device_name
from verl.utils.distributed import destroy_global_process_group, initialize_global_process_group


class MixedCollator:
    def __init__(self, base_collator) -> None:
        self.base_collator = base_collator

    def __call__(self, examples: list[dict]) -> dict:
        sources = torch.tensor([example["loss_source"] for example in examples], dtype=torch.long)
        batch = self.base_collator(
            [{key: value for key, value in example.items() if key != "loss_source"} for example in examples]
        )
        batch["loss_source"] = sources
        return batch


class MixedSFTTrainer(SFTTrainer):
    def _build_dataloader(self) -> None:
        # Reuse base trainer's robot-only validation loader and standard collator.
        super()._build_dataloader()
        config = self.config.data
        if self.config.engine.strategy not in ("fsdp", "fsdp2") or config.pad_mode != "no_padding":
            raise ValueError("Mixed SFT requires the veRL FSDP no-padding engine")
        general = FastRUAVQADataset(
            config.pear_general_dir, self.model_config.tokenizer, self.model_config.processor, config.max_length,
            config.get("pear_general_target", "27b"),
        )
        self.train_dataset = MixedSFTDataset(self.train_dataset, general)
        self.train_sampler = BalancedMixSampler(
            len(self.train_dataset.robot),
            len(general),
            self.global_batch_size,
            self.engine.get_data_parallel_size(),
            self.engine.get_data_parallel_rank(),
            config.pear_mix_seed,
        )
        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.train_batch_size_per_dp,
            sampler=self.train_sampler,
            collate_fn=MixedCollator(self.collate_fn),
            num_workers=config.num_workers,
            pin_memory=False,
            drop_last=True,
            pin_memory_device=get_device_name(),
        )
        if self.rank == 0:
            print(
                f"Mixed SFT: {self.train_sampler.samples_per_source} robot + "
                f"{self.train_sampler.samples_per_source} VQA samples per epoch; "
                f"{len(general)} VQA rows available; "
                f"{len(self.train_dataloader)} optimizer steps per epoch; loss=0.5*robot+0.5*VQA",
                flush=True,
            )

    def _get_batch_seqlens(self, data: TensorDict) -> list[int]:
        """Apply source-balanced token weights before veRL splits the global batch into microbatches."""
        sources = data.pop("loss_source").tolist()
        masks = list(data["loss_mask"].unbind(0))
        counts = source_token_counts(masks, sources).to(self.device_name)
        if self.engine.get_data_parallel_size() > 1:
            torch.distributed.all_reduce(counts, group=self.engine.get_data_parallel_group())
        weighted = weighted_loss_masks(masks, sources, counts.cpu())
        data["loss_mask"] = torch.nested.as_nested_tensor(weighted, layout=torch.jagged)
        return super()._get_batch_seqlens(data)


@hydra.main(config_path="pkg://verl.trainer.config", config_name="sft_trainer_engine", version_base=None)
def main(config: DictConfig) -> None:
    auto_set_device(config)
    initialize_global_process_group()
    try:
        MixedSFTTrainer(config=config).fit()
    finally:
        destroy_global_process_group()


if __name__ == "__main__":
    main()
