import chromadb
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer
import torch
import numpy as np
import os

# DB init
script_dir = os.path.dirname(os.path.abspath(__file__))
chroma_dir = os.path.join(script_dir, "..", "chroma_store")
client = PersistentClient(path=os.path.abspath(chroma_dir))
collection = client.get_collection(name="rag_medical_docs")

# Embedder
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)
embedder = SentenceTransformer("BAAI/bge-base-en-v1.5", device=device)

def precision_at_k(retrieved_ids, relevant_ids, k):
    if k <= 0:
        return 0.0
    rel_set = set(relevant_ids)
    topk = retrieved_ids[:k]
    retrieved_relevant = sum(1 for rid in topk if rid in rel_set)
    # denominator is k (standard definition). If fewer than k retrieved, use len(topk).
    denom = min(k, len(topk)) if len(retrieved_ids) < k else k
    return (retrieved_relevant / denom) if denom > 0 else 0.0

def evaluate_precision_k(collection, embedder, queries, ground_truth_ids, k=10):
    scores = []
    for query, rel_ids in zip(queries, ground_truth_ids):
        q_emb = embedder.encode(query, convert_to_numpy=True)
        res = collection.query(
            query_embeddings=[q_emb],
            n_results=k,
            # include=["documents"]  # or just omit 'include' entirely
        )
        retrieved = res["ids"][0]
        p = precision_at_k(retrieved, rel_ids, k)
        scores.append(p)

        print(f"\nQuery: {query}")
        print("Retrieved IDs:", retrieved)
        print("Relevant IDs :", set(rel_ids))
        print(f"Precision@{k}: {p:.3f}")

    avg_p = float(np.mean(scores)) if scores else 0.0
    print(f"\nAverage Precision@{k}: {avg_p:.3f}")
    return avg_p

if __name__ == "__main__":
    queries = [
        "What is anxiety?",
    ]
    ground_truth_ids = [
        [
            "Anxiety Fear Panic_chunk_512",
            "What is (are) Anxiety Disorders ?_chunk_4778",
            "What are the symptoms of Anxiety Disorders ?_chunk_4779",
            "How to diagnose Anxiety Disorders ?_chunk_4780",
            "what research (or clinical trials) is being done for Anxiety Disorders ?_chunk_4781",
            "How many people are affected by Anxiety Disorders ?_chunk_4782",
            "What is (are) Anxiety Disorders ?_chunk_4783",
            "What is (are) Anxiety Disorders ?_chunk_4784",
            "What is (are) Anxiety Disorders ?_chunk_4785",
            "What is (are) Anxiety Disorders ?_chunk_4786",
            "Who is at risk for Anxiety Disorders? ?_chunk_4787",
            "What are the treatments for Anxiety Disorders ?_chunk_4788",
            "What is (are) Anxiety Disorders ?_chunk_4789",
            "What are the treatments for Anxiety Disorders ?_chunk_4790",
            "What is (are) Anxiety ?_chunk_5986",
        ]
    ]
    evaluate_precision_k(collection, embedder, queries, ground_truth_ids, k=10)
