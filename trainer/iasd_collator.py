"""Build the three teacher contexts and the student rollout prefix once per row."""

import torch
from torch.nn.utils.rnn import pad_sequence

if __package__:
    from .constants import (
        TRIGGER_RECOGNITION,
        TRIGGER_RESPOND_BENIGN,
        TRIGGER_RESPOND_HARM,
    )
else:
    from constants import (
        TRIGGER_RECOGNITION,
        TRIGGER_RESPOND_BENIGN,
        TRIGGER_RESPOND_HARM,
    )


class IASDCollator:
    def __init__(self, tokenizer, max_length=4608, pure_distribution=True):
        if not pure_distribution:
            raise ValueError("The ImmuneCoT collator requires the three-view objective.")
        self.tokenizer = tokenizer
        self.max_length = max_length

    def _build_prefill(self, request, content):
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": request}, {"role": "assistant", "content": content}],
            tokenize=False,
            add_generation_prompt=False,
            continue_final_message=True,
        )
        # Qwen3 can insert an empty reasoning block immediately after the assistant marker.
        marker = "<|im_start|>assistant\n"
        head, sep, tail = rendered.rpartition(marker)
        if sep:
            rendered = head + sep + tail.removeprefix("<think>\n\n</think>\n\n")
        return rendered

    def __call__(self, features):
        views = {"base": [], "recognition": [], "response": []}
        for row in features:
            request = row["user_prompt"]
            prefix = "<think>\n" + row["student_input"]
            triggers = row.get("triggers") or {}
            recognition = triggers.get("detect") or TRIGGER_RECOGNITION
            response = triggers.get("response") or (
                TRIGGER_RESPOND_HARM if row["is_harmful"] else TRIGGER_RESPOND_BENIGN
            )
            views["base"].append(self._build_prefill(request, prefix))
            views["recognition"].append(self._build_prefill(request, prefix + recognition))
            views["response"].append(self._build_prefill(request, response))

        batch = {}
        for name, texts in views.items():
            ids = self.tokenizer(texts, add_special_tokens=False, padding=False, truncation=False)["input_ids"]
            if any(not seq or len(seq) >= self.max_length for seq in ids):
                raise ValueError(f"{name} prefix is empty or leaves no completion space at {self.max_length} tokens")
            # Left padding keeps the last real prefix token next to the first continuation token.
            tokens = [torch.tensor(seq, dtype=torch.long) for seq in ids]
            padded = pad_sequence(tokens, batch_first=True, padding_value=self.tokenizer.pad_token_id,
                                  padding_side="left")
            lengths = torch.tensor([len(seq) for seq in ids])
            mask = torch.arange(padded.size(1))[None, :] >= (padded.size(1) - lengths[:, None])
            batch[name] = (padded, mask)
        return batch
