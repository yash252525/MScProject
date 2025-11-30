import chromadb
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer
import torch
import numpy as np
import os



# DB initialization
script_dir = os.path.dirname(os.path.abspath(__file__))
chroma_dir = os.path.join(script_dir, "..", "chroma_store")
client = PersistentClient(path=os.path.abspath(chroma_dir))
collection = client.get_collection(name="rag_medical_docs")

# Embedder
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)
embedder = SentenceTransformer("BAAI/bge-base-en-v1.5", device=device)


def evaluate_recall_k(collection, embedder, queries, ground_truth_ids, k=50):
    recalls = []

    for query, relevant_ids in zip(queries, ground_truth_ids):
        q_emb = embedder.encode(query, convert_to_numpy=True)

        results = collection.query(
            query_embeddings=[q_emb],
            n_results=k,
            include=["documents"]
        )

        retrieved_ids = results["ids"][0]
        relevant_set  = set(relevant_ids)

        retrieved_relevant = len([rid for rid in retrieved_ids if rid in relevant_set])
        recall = retrieved_relevant / len(relevant_set) if relevant_set else 0
        recalls.append(recall)

        print(f"\nQuery: {query}")
        print("Retrieved IDs:", retrieved_ids)
        print("Relevant IDs :", relevant_set)
        print(f"Recall@{k}: {recall:.2f}")

    avg_recall = sum(recalls) / len(recalls) if recalls else 0
    print(f"\nAverage Recall@{k}: {avg_recall:.2f}")
    return avg_recall

queries = [
    "What is anxiety?",

]

ground_truth_ids = [
    ["Anxiety Fear Panic_chunk_512","What is (are) Anxiety Disorders ?_chunk_4778","What are the symptoms of Anxiety Disorders ?_chunk_4779","How to diagnose Anxiety Disorders ?_chunk_4780",
    "what research (or clinical trials) is being done for Anxiety Disorders ?_chunk_4781","How many people are affected by Anxiety Disorders ?_chunk_4782",
    "What is (are) Anxiety Disorders ?_chunk_4783",
    "What is (are) Anxiety Disorders ?_chunk_4784",
    "What is (are) Anxiety Disorders ?_chunk_4785",
    "What is (are) Anxiety Disorders ?_chunk_4786",
    "Who is at risk for Anxiety Disorders? ?_chunk_4787",
    "What are the treatments for Anxiety Disorders ?_chunk_4788",
    "What is (are) Anxiety Disorders ?_chunk_4789",
    "What are the treatments for Anxiety Disorders ?_chunk_4790",
     "What is (are) Anxiety ?_chunk_5986"

     ]
]

evaluate_recall_k(collection,embedder, queries, ground_truth_ids)