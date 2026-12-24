"""Turns a question and its retrieved chunks into an answer."""

from typing import TYPE_CHECKING

from mlx_lm import generate

from modules.prompts import build_coverage_prompt, build_prompt, build_split_messages

if TYPE_CHECKING:
    from mlx_lm import Model, Tokenizer


def complete(
    model: "Model", tokenizer: "Tokenizer", prompt: str, max_tokens: int = 1024
) -> str:
    """Send one user message to the model and return its reply."""
    return reply(model, tokenizer, [{"role": "user", "content": prompt}], max_tokens)


def reply(
    model: "Model",
    tokenizer: "Tokenizer",
    messages: list[dict[str, str]],
    max_tokens: int,
) -> str:
    """Return the model's next turn in a chat."""
    # enable_thinking: Gemma 4 reasons at length unless told not to, others ignore it
    chat = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False
    )
    return generate(model, tokenizer, prompt=chat, max_tokens=max_tokens).strip()


def generate_answer(
    model: "Model", tokenizer: "Tokenizer", question: str, chunks: list[str]
) -> str:
    prompt = build_prompt("\n\n".join(chunks), question)
    return complete(model, tokenizer, prompt)


def split_question(
    model: "Model", tokenizer: "Tokenizer", question: str
) -> list[str]:
    """The separate questions inside a compound one, or nothing if it isn't one."""
    text = reply(model, tokenizer, build_split_messages(question), max_tokens=80)
    # keep only questions, in case the model starts answering
    parts = [line.strip() for line in text.split("\n") if line.strip().endswith("?")]
    return parts[:3] if len(parts) > 1 else []


def context_helps(
    model: "Model", tokenizer: "Tokenizer", question: str, chunks: list[str]
) -> bool:
    """Ask the model whether the chunks are any use before it answers from them."""
    prompt = build_coverage_prompt("\n\n".join(chunks), question)
    verdict = complete(model, tokenizer, prompt, max_tokens=5)
    return not verdict.lower().startswith("no")
