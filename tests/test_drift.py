"""Compares today's outputs with a saved baseline.

To accept new outputs as the baseline:  UPDATE_BASELINE=1 python -m unittest
"""

import json
import os
import unittest
from pathlib import Path
from typing import cast

from modules.chunking import load_chunks
from modules.generation import generate_answer
from modules.store import embedder
from tests.helpers import cosine, model_and_tokenizer

BASELINE = Path(__file__).parent / "baseline.json"
UPDATE = os.environ.get("UPDATE_BASELINE") == "1"

# question -> the topic whose chunks are used as context
QUESTIONS = {
    "What are guardrails?": "Guardrails",
    "What is Retrieval Augmented Generation?": "Retrieval Augmented Generation",
    "What is the difference between online and offline evaluation?": "Online evaluation",
}


def current_answers() -> dict[str, str]:
    model, tokenizer = model_and_tokenizer()
    chunks = load_chunks("./docs")[0]
    return {
        question: generate_answer(
            model, tokenizer, question, [c for c in chunks if topic in c]
        )
        for question, topic in QUESTIONS.items()
    }


class DriftTests(unittest.TestCase):
    def test_answers_and_embeddings_match_baseline(self) -> None:
        answers = current_answers()
        probe = embedder.encode("Guardrails constrain model outputs.").tolist()
        if UPDATE:
            data = {"embedding": probe, "answers": answers}
            BASELINE.write_text(json.dumps(data, indent=2) + "\n")
            self.skipTest("baseline updated")

        saved = json.loads(BASELINE.read_text())
        old_probe = cast("list[float]", saved["embedding"])
        old_answers = cast("dict[str, str]", saved["answers"])

        self.assertGreater(cosine(probe, old_probe), 0.999, "embedding model drifted")
        for question, answer in answers.items():
            with self.subTest(question=question):
                similarity = cosine(
                    embedder.encode(answer).tolist(),
                    embedder.encode(old_answers[question]).tolist(),
                )
                self.assertGreater(similarity, 0.85, answer)
