"""Asks Strands Decider whether the retrieved chunks are any use for a question.

It is a decision model: it writes no text, and gives the probability that the
answer to a yes/no question is yes.
"""

import json
from functools import cache
from pathlib import Path

from huggingface_hub import snapshot_download
from strands_decider.infer import SystemOneEngine, load_engine
from strands_decider.schema import NoulAnswer, NoulQuestion, SystemOneRequest

from modules.loading import MODELS_DIR

# A community copy of StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 with the
# adapter already merged into its base model, in MLX format (3.8 GB). It isn't
# published by the Strands team, so the version is fixed.
DECIDER_REPO = "pkcpkc/strands-decider-2B-qwen3.5-v1-2610-mlx"
DECIDER_REVISION = "1fa002e188d6d23ba4718bfed843262e322cc2f2"

# Turn the question away below this probability. 0.5 is a starting point.
MIN_PROBABILITY = 0.5


def download_decider() -> Path:
    """Return the decider's local folder, downloading the model if it's missing."""
    model_dir = MODELS_DIR / DECIDER_REPO.split("/")[-1]
    needed = ["strands_decider_config.json", "head.safetensors", "model.safetensors"]
    if not all((model_dir / f).exists() for f in needed):
        print(f"Downloading {model_dir.name}...")
        snapshot_download(DECIDER_REPO, revision=DECIDER_REVISION, local_dir=model_dir)

    # The config names the model on Hugging Face, which would download the
    # weights a second time, into ~/.cache. Point it at this folder instead.
    config_file = model_dir / "strands_decider_config.json"
    config = json.loads(config_file.read_text())
    if config["base_model"] != str(model_dir.resolve()):
        config["base_model"] = str(model_dir.resolve())
        config_file.write_text(json.dumps(config, indent=2))
    return model_dir


@cache  # loaded on first use, so unrelated questions cost nothing
def load_decider() -> SystemOneEngine:
    return load_engine(str(download_decider()), device="mlx")


def coverage_probability(question: str, chunks: list[str]) -> float:
    """How likely it is that the chunks help answer the question."""
    request = SystemOneRequest(
        state={"context": "\n\n".join(chunks), "question": question},
        questions={
            "covered": NoulQuestion(
                instructions="Does the context have information that helps answer "
                "the question, even if worded differently?"
            )
        },
    )
    answer = load_decider().evaluate(request).answers["covered"]
    assert isinstance(answer, NoulAnswer)
    return answer.noul


def context_helps(question: str, chunks: list[str]) -> bool:
    return coverage_probability(question, chunks) >= MIN_PROBABILITY
