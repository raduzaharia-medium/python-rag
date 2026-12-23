"""Loads the local language model, downloading it on first use."""

from pathlib import Path
from typing import TYPE_CHECKING

from huggingface_hub import snapshot_download
from mlx_lm import load

if TYPE_CHECKING:
    from mlx_lm import Model, Tokenizer

MODEL_NAME = "Phi-4-mini-instruct-4bit"


def load_model() -> "tuple[Model, Tokenizer]":
    model_dir = Path(__file__).parent.parent / "models" / MODEL_NAME
    needed = ["config.json", "tokenizer.json", "model.safetensors"]

    if not all((model_dir / f).exists() for f in needed):
        print(f"Downloading {MODEL_NAME} (about 2.2 GB)...")
        snapshot_download(f"mlx-community/{MODEL_NAME}", local_dir=model_dir)

    model, tokenizer = load(str(model_dir))
    tokenizer.add_eos_token("<|end|>")  # without this the model never stops

    return model, tokenizer
