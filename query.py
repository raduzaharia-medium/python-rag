from mlx_lm import generate
from modules.llm import load_model
from modules.prompts import build_prompt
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
    
    # Build the prompt
    context = "\n\n".join(retrieved_chunks)
    prompt = build_prompt(context, question)

    # Generate with the local model
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
    )
    output = generate(model, tokenizer, prompt=chat, max_tokens=1024)
    answer = output.strip()
    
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