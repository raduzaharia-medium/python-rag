import unittest

from modules.chunking import load_chunks
from modules.generation import generate_answer
from tests.helpers import model_and_tokenizer


def ask(question: str, topic: str) -> str:
    """Answer using only the chunks that mention the topic."""
    chunks = [c for c in load_chunks("./docs")[0] if topic in c]
    model, tokenizer = model_and_tokenizer()
    return generate_answer(model, tokenizer, question, chunks)


class GenerationTests(unittest.TestCase):
    def test_uses_the_context(self) -> None:
        answer = ask("What happens if a provider goes down?", "Model gateways")
        self.assertRegex(answer.lower(), r"fail|switch|another|route")

    def test_admits_when_context_has_no_answer(self) -> None:
        answer = ask("What is the capital of France?", "Model gateways")
        self.assertRegex(answer.lower(), r"not|no information|cannot")

    def test_stops_cleanly(self) -> None:
        answer = ask("What are guardrails?", "Guardrails")
        for marker in ("<|end|>", "<|assistant|>", "<think>"):
            self.assertNotIn(marker, answer)
