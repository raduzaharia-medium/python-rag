from modules.generation import context_helps, generate_answer, split_question
from modules.loading import load_llm
from modules.retrieval import retrieve
from modules.store import collection

# Load the local LLM
model, tokenizer = load_llm()

def ask(question: str) -> None:
    # A question asking two things is also searched one thing at a time
    parts = split_question(model, tokenizer, question)

    # Find the 3 best chunks, and the best one for each part
    found = retrieve(collection, question, parts)
    retrieved_chunks = [chunk for chunk, _ in found]

    # Without useful context the model would only be answering from memory
    if not found or not context_helps(model, tokenizer, question, retrieved_chunks):
        print(f"\nQuestion: {question}")
        print("\nAnswer: I don't know. Nothing in the documents matches.")
        print("\n" + "="*50)
        return

    # Generate with the local model
    answer = generate_answer(model, tokenizer, question, retrieved_chunks)
    
    print(f"\nQuestion: {question}")
    if parts:
        print("\nAlso searched for:")
        for part in parts:
            print(f"  {part}")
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