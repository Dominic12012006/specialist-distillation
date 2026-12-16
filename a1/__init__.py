"""A1 pilot pipeline: data audit, tool trajectories, LoRA training, evaluation.

Heavy dependencies (torch, transformers, peft, datasets, openai) are imported
lazily inside the functions that need them, so the data/verification modules
can be unit-tested on a CPU-only machine.
"""

__version__ = "0.1.0"
