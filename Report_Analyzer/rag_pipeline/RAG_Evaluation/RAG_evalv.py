# ranking_metrics.py
import os, numpy as np, torch
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer

# --- Metrics ---
def precision_at_k(retrieved, relevant, k):
    rel = set(relevant)
    topk = retrieved[:k]
    denom = min(k, len(topk)) if len(retrieved) < k else k
    return (sum(1 for r in topk if r in rel) / denom) if denom else 0.0

def recall_at_k(retrieved, relevant, k):
    rel = set(relevant)
    return (sum(1 for r in retrieved[:k] if r in rel) / max(1, len(rel))) if rel else 0.0

def f1_at_k(retrieved, relevant, k):
    p = precision_at_k(retrieved, relevant, k)
    r = recall_at_k(retrieved, relevant, k)
    return (2*p*r / (p+r)) if (p+r) else 0.0

def average_precision(retrieved, relevant, k=None):
    """AP: mean of precision@i at each i where item i is relevant."""
    rel = set(relevant)
    if not rel: return 0.0
    if k is None: k = len(retrieved)
    hits, sum_prec = 0, 0.0
    for i, rid in enumerate(retrieved[:k], start=1):
        if rid in rel:
            hits += 1
            sum_prec += hits / i
    return sum_prec / len(rel)

def mean_average_precision(list_of_retrieved, list_of_relevant, k=None):
    aps = [average_precision(r, rel, k) for r, rel in zip(list_of_retrieved, list_of_relevant)]
    return float(np.mean(aps)) if aps else 0.0

# --- Eval driver ---
def eval_ranking(queries, ground_truth_ids, k=10,
                 chroma_dir="../chroma_store", coll="rag_medical_docs",
                 embed_model="BAAI/bge-base-en-v1.5"):
    client = PersistentClient(path=os.path.abspath(chroma_dir))
    collection = client.get_collection(name=coll)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SentenceTransformer(embed_model, device=device)

    P, R, F1, AP = [], [], [], []
    all_retrieved = []

    for q, rel_ids in zip(queries, ground_truth_ids):
        q_emb = embedder.encode(q, convert_to_numpy=True)
        res = collection.query(query_embeddings=[q_emb], n_results=k)  # ids always returned
        retrieved = res["ids"][0]
        all_retrieved.append(retrieved)

        p = precision_at_k(retrieved, rel_ids, k)
        r = recall_at_k(retrieved, rel_ids, k)
        f1 = f1_at_k(retrieved, rel_ids, k)
        ap = average_precision(retrieved, rel_ids, k)

        P.append(p); R.append(r); F1.append(f1); AP.append(ap)
        print(f"\nQ: {q}\nP@{k}:{p:.3f} R@{k}:{r:.3f} F1@{k}:{f1:.3f} AP@{k}:{ap:.3f}")

    print(f"\nMacro P@{k}:{np.mean(P):.3f} R@{k}:{np.mean(R):.3f} F1@{k}:{np.mean(F1):.3f} MAP@{k}:{np.mean(AP):.3f}")
    return {
        "precision": float(np.mean(P)),
        "recall": float(np.mean(R)),
        "f1": float(np.mean(F1)),
        "map": float(np.mean(AP)),
        "per_query": {"P": P, "R": R, "F1": F1, "AP": AP},
        "retrieved": all_retrieved
    }

if __name__ == "__main__":
    queries = ["What is anxiety?"]
    ground_truth_ids = [[
        "Anxiety Fear Panic_chunk_512","What is (are) Anxiety Disorders ?_chunk_4778",
        "What are the symptoms of Anxiety Disorders ?_chunk_4779","How to diagnose Anxiety Disorders ?_chunk_4780",
        "what research (or clinical trials) is being done for Anxiety Disorders ?_chunk_4781",
        "How many people are affected by Anxiety Disorders ?_chunk_4782","What is (are) Anxiety Disorders ?_chunk_4783",
        "What is (are) Anxiety Disorders ?_chunk_4784","What is (are) Anxiety Disorders ?_chunk_4785",
        "What is (are) Anxiety Disorders ?_chunk_4786","Who is at risk for Anxiety Disorders? ?_chunk_4787",
        "What are the treatments for Anxiety Disorders ?_chunk_4788","What is (are) Anxiety Disorders ?_chunk_4789",
        "What are the treatments for Anxiety Disorders ?_chunk_4790","What is (are) Anxiety ?_chunk_5986"
    ]]
    eval_ranking(queries, ground_truth_ids, k=20)
