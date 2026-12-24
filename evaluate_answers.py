"""Scores answers against the facts each one should contain.

Run it with:  python evaluate_answers.py

It goes through the same steps as query.py, so it measures a change of model or
prompt. Facts are matched by wording, so read the answers it marks down.
"""

import re

import chromadb

from modules.chunking import load_chunks
from modules.loading import LLM_REPO, load_llm
from modules.pipeline import UNKNOWN, answer_question
from modules.store import embed_documents

# question -> one pattern per fact, listing the ways it can be worded
CASES: dict[str, list[str]] = {
    "What keeps my app running when a vendor has an outage?": [
        r"gateway",
        r"fails? ?over|switch|another provider|other provider|rout",
    ],
    "How is quality checked both before release and after it?": [
        r"offline",
        r"online",
        r"benchmark|fixed|dataset",
        r"real[- ]time|during production|in production",
    ],
    "How can guardrails be implemented?": [
        r"input filter|filters? that block",
        r"output validator|validat",
        r"classifier",
    ],
    "I already use Postgres. Where can I keep my vectors?": [r"pgvector", r"extension"],
    "What should be watched when running language models in production?": [
        r"quality",
        r"cost",
        r"drift",
        r"relevance|latency|prompt performance",
    ],
    "What does LoRA train, and what does it leave alone?": [
        r"small|additional",
        r"original weights|frozen",
    ],
    "What does quantization save, and what does it cost?": [
        r"memory",
        r"quality",
    ],
    "How does a canary release limit the damage of a bad version?": [
        r"small (share|percentage|portion|subset|fraction)",
        r"roll(ed|s|ing)? ?(it |the change )?back|revert",
    ],
    "Where should API keys be kept?": [
        r"secrets? manager",
        r"environment variables?",
    ],
}

# Harder: facts spread over several paragraphs, a tempting wrong paragraph nearby,
# a false premise, or only half of the answer in the documents
HARD: dict[str, list[str]] = {
    # combine paragraphs
    "A new model version might make answers worse. How would I catch that before "
    "and after release?": [
        r"regression test|offline",
        r"online|monitor|observab|continuous|in production",
    ],
    "Which techniques give me a model that needs less memory to run?": [
        r"quanti[sz]",
        r"distill",
    ],
    "How can I keep one client or one provider from running up my costs?": [
        r"rate limit",
        r"gateway",
    ],
    "How can I find exact error codes and also match synonyms?": [
        r"hybrid",
        r"keyword|BM25",
        r"vector|semantic|embedding|meaning",
    ],
    # easy to confuse with a neighbouring topic
    "What is the difference between a model gateway and an API gateway?": [
        r"provider",
        r"authentication|rate limit|web services",
    ],
    "Is data drift the same as the model changing?": [
        r"\bno\b|not the same|has not changed|not changed|unchanged",
        r"input|data",
    ],
    "Why can a fast and cheap answer still be a problem that uptime monitoring "
    "misses?": [r"wrong|incorrect|quality", r"evaluation|LLM-specific|observab"],
    # false premise
    "Why is fine-tuning the best way to keep facts up to date?": [
        r"poor|not (the|a) (best|good)|isn't|is not",
        r"train",
    ],
    "Since Pinecone runs locally, how do I set it up on my laptop?": [
        r"managed|cloud",
        r"not (run )?local|does ?n[o']t run|cloud service|chroma",
    ],
    # half of the answer is there
    "What does a reranker do, and which reranker model should I download?": [
        r"reorder|re-?rank|second model",
        r"not (mention|specif|provid|includ|state|recommend|name)"
        r"|does ?n[o']t|no (specific|information|mention)",
    ],
    "How does LoRA save memory, and exactly how many gigabytes will it save?": [
        r"small|additional|frozen",
        r"not (mention|specif|provid|includ|state|give)"
        r"|does ?n[o']t|no (specific|exact|information|figure)|cannot|can't",
    ],
    "Which vector database is managed in the cloud, and what does it cost?": [
        r"pinecone",
        r"not (mention|specif|provid|includ|state|give)"
        r"|does ?n[o']t|no (specific|information|mention)",
    ],
}

# question -> claims a good answer must not make. Having the right facts isn't
# enough if wrong ones come with them.
WRONG: dict[str, list[str]] = {
    "A new model version might make answers worse. How would I catch that before "
    "and after release?": [r"fine[- ]tuning"],
    "Which techniques give me a model that needs less memory to run?": [
        r"HNSW|nearest neighbor",
        r"Locally Rectified",
    ],
    "How can I keep one client or one provider from running up my costs?": [
        r"guardrail"
    ],
    "How can I find exact error codes and also match synonyms?": [
        r"HNSW|nearest neighbor"
    ],
    "Since Pinecone runs locally, how do I set it up on my laptop?": [
        r"local (instance|version)"
    ],
    "What does a reranker do, and which reranker model should I download?": [
        r"sentence-transformers|text-embedding"
    ],
}

# the documents mention these topics but don't hold the answer
UNANSWERABLE = [
    "How much does Pinecone cost per month?",
    "What are the two constants in BM25 called?",
    "What port does ChromaDB listen on?",
]

# ways of admitting the answer is missing, when the model words it itself
REFUSAL = (
    r"i don't know|not (mentioned|provided|specified|stated|included|given)"
    r"|does ?n[o']t (include|contain|mention|provide|specify|state)"
    r"|no (information|mention|details)"
)


def main() -> None:
    chunks, metadata = load_chunks("./docs")
    collection = chromadb.EphemeralClient().get_or_create_collection(name="evaluate")
    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        embeddings=embed_documents(chunks, metadata),
        documents=chunks,
        metadatas=metadata,
    )
    model, tokenizer = load_llm()

    def score(question: str, facts: list[str]) -> float:
        answer = answer_question(model, tokenizer, collection, question).answer
        missing = [f for f in facts if not re.search(f, answer, re.IGNORECASE)]
        if answer == UNKNOWN:
            missing = facts
        wrong = [
            w for w in WRONG.get(question, []) if re.search(w, answer, re.IGNORECASE)
        ]
        checks = len(facts) + len(WRONG.get(question, []))
        # an unwanted "I don't know" scores nothing, even with no wrong claims
        passed = 0 if answer == UNKNOWN else checks - len(missing) - len(wrong)
        result = passed / checks
        print(f"\n{result:.2f}  {question}\n{answer}")
        if missing:
            print(f"  missing: {missing}")
        if wrong:
            print(f"  should not say: {wrong}")
        return result

    easy = [score(question, facts) for question, facts in CASES.items()]
    hard = [score(question, facts) for question, facts in HARD.items()]

    unanswerable: list[float] = []
    for question in UNANSWERABLE:
        answer = answer_question(model, tokenizer, collection, question).answer
        admitted = re.search(REFUSAL, answer, re.IGNORECASE)
        unanswerable.append(1.0 if admitted else 0.0)
        print(f"\n{unanswerable[-1]:.2f}  {question}\n{answer}")

    scores = easy + hard + unanswerable
    print(f"\n{LLM_REPO}")
    print(f"  facts found, easy:     {sum(easy) / len(easy):.2f}")
    print(f"  facts found, hard:     {sum(hard) / len(hard):.2f}")
    print(f"  unanswerable admitted: {int(sum(unanswerable))} of {len(unanswerable)}")
    print(f"  overall:               {sum(scores) / len(scores):.2f}")


if __name__ == "__main__":
    main()
