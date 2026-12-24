"""Downloads the models on first use and loads them from the models folder."""

import os
from pathlib import Path
from typing import TYPE_CHECKING

from huggingface_hub import snapshot_download
from mlx_lm import load
from sentence_transformers import CrossEncoder, SentenceTransformer

if TYPE_CHECKING:
    from mlx_lm import Model, Tokenizer

MODELS_DIR = Path(__file__).parent.parent / "models"
# set LLM_REPO to try another model without editing this file
LLM_REPO = os.environ.get("LLM_REPO", "mlx-community/Phi-4-mini-instruct-4bit")
EMBEDDER_REPO = "google/embeddinggemma-2"
RERANKER_REPO = "cross-encoder/ms-marco-MiniLM-L6-v2"


def download(repo_id: str) -> Path:
    """Return the model's local folder, downloading the model if it's missing."""
    name = repo_id.split("/")[-1]
    model_dir = MODELS_DIR / name
    needed = ["config.json", "tokenizer.json", "model.safetensors"]
    if not all((model_dir / f).exists() for f in needed):
        print(f"Downloading {name}...")
        snapshot_download(
            repo_id,
            local_dir=model_dir,
            # skips copies of the weights in formats we don't use
            allow_patterns=["*.json", "*.jinja", "*.txt", "model.safetensors"],
        )
    return model_dir


def load_llm() -> "tuple[Model, Tokenizer]":
    model, tokenizer = load(str(download(LLM_REPO)))
    if "Phi-4" in LLM_REPO:
        tokenizer.add_eos_token("<|end|>")  # without this the model never stops
    return model, tokenizer


def load_embedder() -> SentenceTransformer:
    return SentenceTransformer(str(download(EMBEDDER_REPO)))


def load_reranker() -> CrossEncoder:
    return CrossEncoder(str(download(RERANKER_REPO)))
