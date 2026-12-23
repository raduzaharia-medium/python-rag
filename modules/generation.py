"""Turns a question and its retrieved chunks into an answer."""

from typing import TYPE_CHECKING

from mlx_lm import generate

from modules.prompts import build_prompt

if TYPE_CHECKING:
    from mlx_lm import Model, Tokenizer


def complete(
    model: "Model", tokenizer: "Tokenizer", prompt: str, max_tokens: int = 1024
) -> str:
    """Send one user message to the model and return its reply."""
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
    )
    return generate(model, tokenizer, prompt=chat, max_tokens=max_tokens).strip()


def generate_answer(
    model: "Model", tokenizer: "Tokenizer", question: str, chunks: list[str]
) -> str:
    prompt = build_prompt("\n\n".join(chunks), question)
    return complete(model, tokenizer, prompt)
