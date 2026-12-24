from modules.generation import generate_answer
from modules.loading import load_llm
from modules.retrieval import retrieve
from modules.store import collection

# Load the local LLM
model, tokenizer = load_llm()

def ask(question: str) -> None:
    # Find the 3 best chunks
    found = retrieve(collection, question)
    retrieved_chunks = [chunk for chunk, _ in found]

    # Generate with the local model
    answer = generate_answer(model, tokenizer, question, retrieved_chunks)
    
    print(f"\nQuestion: {question}")
    print("\nSources:")
    for _, metadata in found:
        # chunk numbers start at 0, paragraphs are counted from 1
        print(f"  {metadata['source']}, paragraph {int(metadata['chunk']) + 1}")
    print(f"\nAnswer: {answer}")
    print("\n" + "="*50)

# Try it out
# ask("What is RAG and why is it useful?")
# ask("What is the difference between ChromaDB and Pinecone?")
# ask("How should I choose my chunk size?")
ask("How do guardrails and retrieval work together to ensure safe responses in healthcare?")
# ask("How are you today?")