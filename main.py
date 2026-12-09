import ollama
language_model = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF" 
embedding_model = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"

dataset = []
with open("army-facts.txt", "r") as f:
    f.reconfigure(encoding="utf-8", errors="replace")
    dataset = f.readlines()

VECTOR_DB=[]
def add_chunk_to_vector_db(chunk):
    embedding = ollama.embed(embedding_model, input=chunk)['embeddings'][0]
    VECTOR_DB.append((chunk, embedding))

for i, chunk in enumerate(dataset):
    add_chunk_to_vector_db(chunk)

def cosine_similarity(vec1, vec2):
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = sum(a * a for a in vec1) ** 0.5
    norm2 = sum(b * b for b in vec2) ** 0.5
    if norm1 == 0 or norm2 == 0:
        return 0
    return dot_product / (norm1 * norm2)

def retriever(query, top_k=3):
    query_embedding = ollama.embed(embedding_model, input=query)['embeddings'][0]
    similarities = []
    for chunk, embedding in VECTOR_DB:
        similarity = cosine_similarity(query_embedding, embedding)
        similarities.append((chunk, similarity))
    similarities.sort(key=lambda x: x[1], reverse=True)
    return [chunk for chunk, _ in similarities[:top_k]]

query = input("Enter the query:")

results = retriever(query)

results = retriever(query)
print(f"Top {len(results)} results for query '{query}':")
for i, result in enumerate(results):
    print(f"{i+1}. {result.strip()}")

context = "\n".join(results)

final_prompt = f"""
You are an Indian Army knowledge assistant.

Answer the question using ONLY the information in the context.

If the answer is unavailable, say:
"I don't know based on the available information."

Context:
{context}

Question:
{query}

Answer:
"""

response = ollama.chat(
    model=language_model,
    messages=[
        {
            "role": "user",
            "content": final_prompt
        }
    ],
    options={
        "temperature": 0,
        "num_predict": 150
    }
)

print(response['message']['content'])