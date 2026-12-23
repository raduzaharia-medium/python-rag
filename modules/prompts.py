"""Prompt templates."""


def build_prompt(context: str, question: str) -> str:
    return f"""Answer the question based on the context below.
If the answer is not in the context, say so.

Context:
{context}

Question: {question}
Answer:"""


def build_faithfulness_prompt(context: str, claim: str) -> str:
    return f"""Context:
{context}

Statement: {claim}

Is the statement supported by the context? Reply with only Yes or No."""


def build_relevancy_prompt(question: str, answer: str) -> str:
    return f"""Question: {question}

Answer: {answer}

Does the answer address the question that was asked? Reply with only Yes or No."""
