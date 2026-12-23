from sentence_transformers import SentenceTransformer
import chromadb
from mlx_lm import load, generate
from huggingface_hub import snapshot_download
from pathlib import Path

# Load the same embedding model
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# Connect to our existing ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="documents")

# Load the local LLM from the models folder, downloading it on first run
model_name = "Phi-4-mini-instruct-4bit"
model_dir = Path(__file__).parent / "models" / model_name
needed = ["config.json", "tokenizer.json", "model.safetensors"]
if not all((model_dir / f).exists() for f in needed):
    print(f"Downloading {model_name} (about 2.2 GB)...")
    snapshot_download(f"mlx-community/{model_name}", local_dir=model_dir)
model, tokenizer = load(str(model_dir))
tokenizer.add_eos_token("<|end|>")  # without this the model never stops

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
    prompt = f"""Answer the question based on the context below.
If the answer is not in the context, say so.

Context:
{context}

Question: {question}
Answer:"""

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