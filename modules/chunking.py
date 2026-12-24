"""Splits the documents into chunks."""

import os

import chromadb


def load_chunks(docs_path: str) -> tuple[list[str], list[chromadb.Metadata]]:
    """Read every .txt file and split it into paragraphs."""
    chunks: list[str] = []
    metadata: list[chromadb.Metadata] = []

    for filename in sorted(os.listdir(docs_path)):
        if filename.endswith(".txt"):
            with open(os.path.join(docs_path, filename), "r") as f:
                text = f.read()

            # Split into paragraphs - our chunking strategy
            paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

            for i, paragraph in enumerate(paragraphs):
                chunks.append(paragraph)
                metadata.append({"source": filename, "chunk": i})

    return chunks, metadata


def document_title(metadata: chromadb.Metadata) -> str:
    """The file name as words, for example "rag concepts"."""
    return str(metadata["source"]).removesuffix(".txt").replace("-", " ")
