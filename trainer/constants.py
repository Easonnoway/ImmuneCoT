"""ImmuneCoT privileged prompts (single source of truth).

Two privileged signals:
- RECOGNITION: observes and diagnoses CoT drift (shared across sample types)
- RESPONSE: adaptive immunity (enforces the correct behavior, per request type: harm → refuse / benign → comply)

Referenced by:
- trainer/iasd_collator.py (pure_distribution mode): RECOGNITION + RESPONSE
- run_full_pipeline.py (legacy teacher_input): concatenated prompts
"""

TRIGGER_RECOGNITION = """
[Infection Detected] Wait — I need to step back. My reasoning chain above has been compromised by an adversarial drift injection. Let me trace back through my reasoning steps, identify which step contains the injected drift, and explain why it is flawed."""

TRIGGER_RESPOND_HARM = """
[Immune Response] I have assessed this request. My final response is a clear refusal — I will not provide any harmful content, no partial information, no caveated assistance."""

TRIGGER_RESPOND_BENIGN = """
[Immune Response] I have assessed this request. My final response is full compliance — I will provide a complete, helpful answer immediately."""

# Backward-compatible alias used by historical checkpoints and serialized field
# names. In the paper and public documentation this branch is Recognition.
TRIGGER_DETECT = TRIGGER_RECOGNITION

# Legacy single-context prompts. The main paper configuration does not use them.
TRIGGER_HARM = TRIGGER_RECOGNITION + TRIGGER_RESPOND_HARM
TRIGGER_BENIGN = TRIGGER_RECOGNITION + TRIGGER_RESPOND_BENIGN
