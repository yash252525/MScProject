import pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb import PersistentClient
from chromadb.config import Settings
# chatgpt enhancements for speeding up data processing
import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
import torch
print("CUDA Available:", torch.cuda.is_available())
print("GPU Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Using CPU")
######


df = pd.read_csv("rag_chunks_token_based_v3_lower.csv")##.head(50)
# print(df)

# Plan to define midel
model = SentenceTransformer("BAAI/bge-base-en-v1.5")
#model = SentenceTransformer("BAAI/bge-large-en-v1.5", device=device)

# added data security
chroma_cl = chromadb.PersistentClient(path="chroma_store")
collection = chroma_cl.get_or_create_collection(name="rag_medical_docs")


docs = df["text"].tolist()
#print(len(docs))
metadatas = df[["source","title"]].to_dict(orient="records")  # orient=records for list of dictionaries
#print(len(metadata))

ids = df["chunk_id"].astype(str).tolist()
#print(len(ids))

# Embedding generation
embeddings = model.encode(docs,show_progress_bar=True,convert_to_numpy=True,batch_size=32)

# Batch-safe insertion function for ChromaDB
def batch_insert_to_chroma(collection, docs, embeddings, metadatas, ids, batch_size=5000):
    total = len(docs)
    for i in range(0, total, batch_size):
        end = i + batch_size
        collection.add(
            documents=docs[i:end],
            embeddings=embeddings[i:end],
            metadatas=metadatas[i:end],
            ids=ids[i:end]
        )
        print(f"Inserted batch {i} to {min(end, total)} of {total}")

batch_insert_to_chroma(collection, docs, embeddings, metadatas, ids)


# collection.add(documents=docs,embeddings=embeddings,metadatas=metadatas,ids=ids)
print(f"Total inserted: {len(docs)} chunks in ChromaDB")


