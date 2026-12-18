"""ImmuneCoT training components. Importing the prompt constants needs no GPU stack."""

__all__ = ["IASDCollator"]


def __getattr__(name):
    if name == "IASDCollator":
        from .iasd_collator import IASDCollator

        return IASDCollator
    raise AttributeError(name)
