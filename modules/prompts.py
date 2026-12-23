"""Prompt templates."""


def build_prompt(context: str, question: str) -> str:
    return f"""Answer the question based on the context below.
If the answer is not in the context, say so.

Context:
{context}

Question: {question}
Answer:"""
