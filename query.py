from modules.generation import generate_answer
from modules.llm import load_model
from modules.store import collection, embedder

# Load the local LLM
model, tokenizer = load_model()

def ask(question: str) -> None:
    # Embed the question
    question_embedding = embedder.encode(question).tolist()
    
    # Find the 3 most similar chunks
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=3
    )
    
    # Pull out the text chunks
    retrieved_chunks = results['documents'][0]
    sources = [m['source'] for m in results['metadatas'][0]]
    
    # Generate with the local model
    answer = generate_answer(model, tokenizer, question, retrieved_chunks)
    
    print(f"\nQuestion: {question}")
    print(f"\nRetrieved from: {set(sources)}")
    print(f"\nAnswer: {answer}")
    print("\n" + "="*50)

# Try it out
# ask("What is RAG and why is it useful?")
# ask("What is the difference between ChromaDB and Pinecone?")
# ask("How should I choose my chunk size?")
ask("How do guardrails and retrieval work together to ensure safe responses in healthcare?")
# ask("How are you today?")