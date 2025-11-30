import chromadb
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer
import torch


client = PersistentClient(path="chroma_store")
collection = client.get_collection(name="rag_medical_docs")


device = "cuda" if torch.cuda.is_available() else "cpu"
#print(torch.cuda.get_device_name(0))
model = SentenceTransformer("BAAI/bge-base-en-v1.5", device=device)


query = "lipids"

# converting query into embedding for search
query_embedding = model.encode(query, convert_to_numpy=True)

## Perform semantic search in ChromaDB
# results = collection.query(
#     query_embeddings=[query_embedding],
#     n_results=50  # top-k results
# )
#
#
# for i, (doc, meta) in enumerate(zip(results["documents"][0], results["metadatas"][0])):
#     print(f"Match {i+1}:")
#     print(f"Title: {meta['title']}")
#     print(f"Source: {meta['source']}")
#     print(f"Chunk: {doc}")

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5,
    include=["distances", "documents", "metadatas"]
)

## Chatgpt enhancement to understand accuracy
for i, (doc, meta, distance) in enumerate(zip(results["documents"][0], results["metadatas"][0], results["distances"][0])):
    similarity = 1 - distance  # since Chroma returns distance
    print(f"Match {i+1} - Similarity: {similarity:.4f}")
    print(f"Title: {meta['title']}")
    print(f"Chunk: {doc[:300]}...")