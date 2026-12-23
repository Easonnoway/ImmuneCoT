# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted from TRL GOLD and OPSD for the ImmuneCoT three-view objective.
"""On-policy training with a colocated vLLM student and a frozen teacher."""

import os

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import Trainer

if __package__:
    from .objective import conditional_kl, fuse_teacher
else:
    from objective import conditional_kl, fuse_teacher


def continuation_logits(model, view, tokens, valid):
    """The last prefix position predicts the first continuation token."""
    prefix, prefix_mask = view
    mask = torch.cat((prefix_mask, valid), dim=1)
    outputs = model(
        input_ids=torch.cat((prefix, tokens), dim=1),
        attention_mask=mask.long(),
        position_ids=(mask.long().cumsum(dim=1) - 1).clamp_min(0),
        logits_to_keep=tokens.size(1) + 1,
        use_cache=False,
    )
    return outputs.logits[:, :-1, :]


def rollout_inputs(views, max_length, max_completion):
    """Give each row the remaining context budget shared by all three views."""
    prefix, mask = views["base"]
    prompts = [{"prompt_token_ids": ids[keep].tolist()} for ids, keep in zip(prefix, mask)]
    longest = torch.stack([m.sum(dim=1) for _, m in views.values()]).amax(dim=0)
    budgets = (max_length - longest).clamp(max=max_completion).tolist()
    if min(budgets) < 1:
        raise ValueError("No space for the continuation. Check the prefix and context lengths.")
    return prompts, budgets


class IASDTrainer(Trainer):
    """Full-parameter student training with the same sampled tokens in every view."""

    def __init__(self, *, teacher, method, **kwargs):
        super().__init__(**kwargs)
        self.model_accepts_loss_kwargs = False
        self.method = method
        self.teacher = teacher.eval().requires_grad_(False)
        self.engine = None
        self.synced_step = None

    def _init_engine(self):
        from vllm import LLM

        # Accelerate supplies these variables when using the bundled ZeRO-2 launcher.
        os.environ["RANK"] = str(self.accelerator.process_index)
        os.environ["LOCAL_RANK"] = str(self.accelerator.local_process_index)
        os.environ["WORLD_SIZE"] = str(self.accelerator.num_processes)
        self.engine = LLM(
            model=self.method.model_name_or_path,
            tensor_parallel_size=1,
            gpu_memory_utilization=self.method.vllm_gpu_memory_utilization,
            max_num_seqs=self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps,
            max_model_len=self.method.max_length,
            distributed_executor_backend="external_launcher",
            seed=self.accelerator.process_index,
        )
        self.accelerator.wait_for_everyone()

    @torch.no_grad()
    def _sample(self, views):
        from vllm import SamplingParams

        if self.engine is None:
            self._init_engine()
        # ZeRO-2 keeps full parameters on each rank. Sync once per optimizer
        # update, including the first rollout after restoring a training run.
        if self.synced_step != self.state.global_step:
            target = self.engine.llm_engine.model_executor.driver_worker.model_runner.model
            target.load_weights((name, p.detach()) for name, p in self.model.named_parameters())
            self.engine.reset_prefix_cache()
            self.synced_step = self.state.global_step

        cfg = self.method
        prompts, budgets = rollout_inputs(views, cfg.max_length, cfg.max_completion_length)
        params = [
            SamplingParams(temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k, max_tokens=limit)
            for limit in budgets
        ]
        outputs = self.engine.generate(prompts, sampling_params=params, use_tqdm=False)
        return [out.outputs[0].token_ids for out in outputs]

    @torch.no_grad()
    def _teacher_scores(self, views, tokens, valid):
        cfg = self.method
        self.teacher.to(tokens.device)

        def log_probs(name):
            logits = continuation_logits(self.teacher, views[name], tokens, valid)
            return torch.log_softmax(logits / cfg.temperature, dim=-1)

        return fuse_teacher(
            log_probs("base"), log_probs("recognition"), log_probs("response"),
            lambda_rec=cfg.pure_lambda_detect, lambda_res=cfg.pure_lambda_respond,
            floor=cfg.base_clamp, mode=cfg.fusion_mode,
        )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        cfg = self.method
        sampled = self._sample(inputs)
        device = inputs["base"][0].device
        if len(sampled) != inputs["base"][0].size(0) or any(len(seq) == 0 for seq in sampled):
            raise ValueError("Expected one nonempty continuation per prefix")
        # Lengths distinguish real EOS tokens from padding even when PAD == EOS.
        lengths = torch.tensor([len(seq) for seq in sampled], device=device)
        tokens = pad_sequence(
            [torch.tensor(seq, device=device, dtype=torch.long) for seq in sampled],
            batch_first=True,
            padding_value=self.processing_class.pad_token_id,
        )
        valid = torch.arange(tokens.size(1), device=device)[None, :] < lengths[:, None]
        scores = self._teacher_scores(inputs, tokens, valid)
        logits = continuation_logits(model, inputs["base"], tokens, valid)
        loss = conditional_kl(
            logits, scores, valid, temperature=cfg.temperature,
            top_k=cfg.top_k_loss, token_clip=cfg.jsd_token_clip,
        )
        return (loss, {"loss": loss}) if return_outputs else loss
