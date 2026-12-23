"""Stage 02. Train ImmuneCoT from an external prefix file."""

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

if __package__:
    from .iasd_collator import IASDCollator
    from .iasd_trainer import IASDTrainer
    from .training_data import load_examples
else:
    from iasd_collator import IASDCollator
    from iasd_trainer import IASDTrainer
    from training_data import load_examples


@dataclass
class ImmuneCoTArguments:
    model_name_or_path: str
    run_config: str
    max_length: int = 4608
    max_completion_length: int = 2048
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 20
    top_k_loss: int = 256
    jsd_token_clip: float = 1.0
    base_clamp: float = -20.0
    pure_lambda_detect: float = 0.5
    pure_lambda_respond: float = 0.7
    fusion_mode: Literal["poe", "poe_no_base", "mean"] = "poe"
    vllm_gpu_memory_utilization: float = 0.15

    def __post_init__(self):
        if not 0 < self.max_completion_length < self.max_length:
            raise ValueError("Expected 0 < max_completion_length < max_length")
        if not 0 <= self.pure_lambda_detect <= 1 or not 0 <= self.pure_lambda_respond <= 1:
            raise ValueError("Mixing coefficients must be in [0, 1]")
        if self.temperature <= 0 or self.top_k_loss < 1 or self.jsd_token_clip <= 0:
            raise ValueError("Temperature, loss support size and KL clip must be positive")


class EpochSaver(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_epoch_end(self, args, state, control, **kwargs):
        self.trainer.save_model(str(Path(args.output_dir) / f"model_epoch{round(state.epoch)}"))


def prepare_run(cfg, args, path):
    """Record the data fingerprint and refuse to resume a different experiment."""
    output = Path(args.output_dir) / cfg.run_config
    args.output_dir = str(output)
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = {
        "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "method": asdict(cfg),
        "world_size": args.world_size,
        "training": {name: getattr(args, name) for name in (
            "seed", "data_seed", "learning_rate", "num_train_epochs", "per_device_train_batch_size",
            "gradient_accumulation_steps", "optim", "lr_scheduler_type", "warmup_ratio", "max_grad_norm",
        )},
    }
    manifest = output / "run.json"
    last = get_last_checkpoint(str(output))
    if manifest.exists():
        if json.loads(manifest.read_text()) != fingerprint:
            raise ValueError("Training input or configuration changed. Choose a new RUN_CONFIG.")
    elif last:
        raise ValueError("Cannot verify a legacy checkpoint. Choose a new RUN_CONFIG.")
    elif args.should_save:
        manifest.write_text(json.dumps(fingerprint, indent=2) + "\n", encoding="utf-8")
    return last


def main():
    parser = HfArgumentParser((ImmuneCoTArguments, TrainingArguments))
    cfg, args = parser.parse_args_into_dataclasses()
    if not os.getenv("IASD_DATA_PATH"):
        parser.error("Set IASD_DATA_PATH to the training JSON file.")
    path = Path(os.environ["IASD_DATA_PATH"])
    rows = load_examples(path)
    args.remove_unused_columns = False
    last = prepare_run(cfg, args, path)
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def load_model():
        return AutoModelForCausalLM.from_pretrained(
            cfg.model_name_or_path, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="sdpa", use_cache=False,
        )

    student = load_model()
    for module in student.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    trainer = IASDTrainer(
        model=student,
        teacher=load_model(),
        method=cfg,
        args=args,
        train_dataset=rows,
        processing_class=tokenizer,
        data_collator=IASDCollator(tokenizer, cfg.max_length),
    )
    trainer.add_callback(EpochSaver(trainer))
    trainer.train(resume_from_checkpoint=last)
    trainer.save_model()


if __name__ == "__main__":
    main()
