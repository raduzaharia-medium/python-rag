# Type hints for the parts of sentence_transformers this project uses (read by Pylance only)

from typing import overload

class Embedding:
    def tolist(self) -> list[float]: ...

class Embeddings:
    def tolist(self) -> list[list[float]]: ...

class SentenceTransformer:
    def __init__(self, model_name_or_path: str) -> None: ...
    @overload
    def encode(
        self, sentences: str, prompt_name: str | None = None
    ) -> Embedding: ...
    @overload
    def encode(
        self, sentences: list[str], prompt_name: str | None = None
    ) -> Embeddings: ...

class Scores:
    def tolist(self) -> list[float]: ...

class CrossEncoder:
    def __init__(self, model_name_or_path: str) -> None: ...
    def predict(self, inputs: list[tuple[str, str]]) -> Scores: ...
