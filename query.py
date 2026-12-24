from modules.loading import load_llm
from modules.pipeline import answer_question
from modules.store import collection

# Load the local LLM
model, tokenizer = load_llm()

def ask(question: str) -> None:
    result = answer_question(model, tokenizer, collection, question)

    print(f"\nQuestion: {question}")
    if result.parts:
        print("\nAlso searched for:")
        for part in result.parts:
            print(f"  {part}")
    if result.sources:
        print("\nSources:")
        for metadata in result.sources:
            # chunk numbers start at 0, paragraphs are counted from 1
            print(f"  {metadata['source']}, paragraph {int(metadata['chunk']) + 1}")
    print(f"\nAnswer: {result.answer}")
    print("\n" + "="*50)

# Try it out
# ask("What is RAG and why is it useful?")
# ask("What is the difference between ChromaDB and Pinecone?")
# ask("How should I choose my chunk size?")
ask("How do guardrails and retrieval work together to ensure safe responses in healthcare?")
# ask("How are you today?")