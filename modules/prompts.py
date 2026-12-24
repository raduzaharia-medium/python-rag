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


SPLIT_INSTRUCTION = (
    "Split the quoted question into the separate questions it asks, one per line. "
    "If it asks only one thing, repeat it. Never answer it."
)

# Shown to the model as earlier turns of the chat. Without them it tends to
# answer the question instead of splitting it.
SPLIT_EXAMPLES = [
    (
        "What does a cache store and when is it cleared?",
        "What does a cache store?\nWhen is a cache cleared?",
    ),
    ("Why is the sky blue?", "Why is the sky blue?"),
    (
        "How are passwords protected while stored and while being sent?",
        "How are passwords protected while stored?\n"
        "How are passwords protected while being sent?",
    ),
    ("How do I stop my sink from leaking?", "How do I stop my sink from leaking?"),
    (
        "How is bread made and how should it be kept?",
        "How is bread made?\nHow should bread be kept?",
    ),
    ("Where can I park near the station?", "Where can I park near the station?"),
    (
        "How does a tram differ from a bus, and which is cheaper?",
        "How does a tram differ from a bus?\nWhich is cheaper, a tram or a bus?",
    ),
]


def build_split_messages(question: str) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for example, parts in SPLIT_EXAMPLES:
        messages.append({"role": "user", "content": f'"{example}"'})
        messages.append({"role": "assistant", "content": parts})
    messages.append({"role": "user", "content": f'"{question}"'})
    messages[0]["content"] = f"{SPLIT_INSTRUCTION}\n\n{messages[0]['content']}"
    return messages


# Deliberately lenient. Stricter wordings caught more unanswerable questions,
# but also turned away many that the documents do answer.
def build_coverage_prompt(context: str, question: str) -> str:
    return f"""Context:
{context}

Question: {question}

Does the context have information that helps answer the question, even if worded differently? Reply with only Yes or No."""
