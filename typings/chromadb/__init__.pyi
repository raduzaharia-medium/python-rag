# Type hints for the parts of chromadb this project uses (read by Pylance only)

from typing import TypedDict

Metadata = dict[str, str | int]

# documents and metadatas are returned by default by query()
class QueryResult(TypedDict):
    documents: list[list[str]]
    distances: list[list[float]]
    metadatas: list[list[Metadata]]

class GetResult(TypedDict):
    ids: list[str]

class Collection:
    def get(self) -> GetResult: ...
    def delete(self, ids: list[str]) -> None: ...
    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[Metadata],
    ) -> None: ...
    def query(
        self, query_embeddings: list[list[float]], n_results: int
    ) -> QueryResult: ...

class ClientAPI:
    def get_or_create_collection(self, name: str) -> Collection: ...

def PersistentClient(path: str) -> ClientAPI: ...
def EphemeralClient() -> ClientAPI: ...
