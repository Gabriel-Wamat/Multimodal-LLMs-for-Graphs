"""Public model-loading API. All inference is restricted to Apuana GPU allocations."""
from .calibration import adapter_implementation, processor_helpers

PROMPT, rgb_image = processor_helpers()


def load_adapter(args):
    return adapter_implementation(args).load_adapter(args)


def HFAdapter(args):
    return adapter_implementation(args).HFAdapter(args)


def LegacyQwenVL(args):
    return adapter_implementation(args).LegacyQwenVL(args)
